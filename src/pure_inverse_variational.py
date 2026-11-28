import torch
from torch import nn
from . import pure_inverse_core as core
from .geometry import DomainQuadrature, virtual_work
from .pure_inverse_initialization import SeededElasticityNet


class PureInverseModel(nn.Module):
    def __init__(self, field, raw):
        super().__init__()
        self.field = field
        self.raw = raw


class PureVariationalProblem:
    def __init__(self, problem, base, phi, outer, obs_xy, obs_u, scales, settings):
        self.problem, self.base, self.phi, self.outer = problem, base, phi, outer
        self.coords, self.obs_u, self.scales = obs_xy, obs_u, scales
        self.quadrature = DomainQuadrature(settings["quadrature_order"], obs_xy.device)
        self.weak_weight = settings["weak_weight"]
        self.consistency_weight = settings["consistency_weight"]
        self.data_weight = 1.
        self.work = obs_xy.new_tensor([problem.P0_train, 0., 0., 0.]*3)
        bounds = obs_xy.new_tensor(core.theta_bounds())
        self.low, self.span = bounds[:, 0], bounds[:, 1]-bounds[:, 0]
        self.lam, self.mu = core.plane_strain_lame(problem.E, problem.nu)

    def interior(self, theta):
        angle = 2*torch.pi*self.base[:, :1]
        dx, dy = angle.cos(), angle.sin()
        xc, yc, a, b, rotation = theta[0], theta[1], theta[2], theta[3], theta[4]
        c, s = rotation.cos(), rotation.sin()
        inner = ((c*dx+s*dy).square()/a.square()+(-s*dx+c*dy).square()/b.square()+1.e-18).rsqrt()+1.e-4
        tx = torch.where(dx > 0, (.5-xc)/dx.clamp_min(1.e-12), (-.5-xc)/dx.clamp_max(-1.e-12))
        ty = torch.where(dy > 0, (.5-yc)/dy.clamp_min(1.e-12), (-.5-yc)/dy.clamp_max(-1.e-12))
        outer = torch.minimum(tx, ty)
        radius = (inner.square()+self.base[:, 1:2]*(outer.square()-inner.square()).clamp_min(1.e-10)).sqrt()
        return theta[:2]+radius*torch.cat([dx, dy], dim=-1)

    def fields(self, field, points, count):
        n = len(points)
        dx, dy = torch.zeros_like(points[:count]), torch.zeros_like(points[:count])
        dx[:, 0], dy[:, 1] = 1., 1.
        state = torch.cat([points, dx, dy])
        for index in range(0, len(field.net)-1, 2):
            layer = field.net[index]
            z = layer(state)
            h = torch.tanh(z[:n])
            derivative = (z[n:]-layer.bias)*torch.cat([1-h[:count].square(), 1-h[:count].square()])
            state = torch.cat([h, derivative])
        output = field.net[-1](state)
        raw, derivative = output[:n], output[n:]-field.net[-1].bias
        jac = torch.stack([derivative[:count], derivative[count:]], dim=-1)
        u, du = field.u_scale*raw[:, :2], field.u_scale*jac[:, :2]
        if isinstance(field, SeededElasticityNet):
            factor = points[:, :1]+.5
            du = du*factor[:count, :, None]+torch.stack([u[:count], torch.zeros_like(u[:count])], dim=-1)
            u = u*factor
        stress, ds = field.stress_scale*raw[:, 2:], field.stress_scale*jac[:, 2:]
        ex, ey, shear = du[:, 0, 0], du[:, 1, 1], du[:, 0, 1]+du[:, 1, 0]
        constitutive = torch.stack([self.lam*(ex+ey)+2*self.mu*ex,
                                    self.lam*(ex+ey)+2*self.mu*ey, self.mu*shear], dim=-1)
        return u, stress, ds, constitutive

    def loss(self, model):
        theta = self.low+self.span*model.raw.sigmoid()
        a, b, angle = theta[2], theta[3], theta[4]
        c, s = angle.cos(), angle.sin()
        matrix = torch.stack([torch.stack([a*c*c+b*s*s, (a-b)*c*s]),
                              torch.stack([(a-b)*c*s, a*s*s+b*c*c])])
        if self.weak_weight:
            points, weights = self.quadrature(theta[:2], matrix)
        else:
            points, weights = self.coords[:0], self.coords[:0, 0]
        pde = self.interior(theta)
        cp, sp = self.phi[:, 0].cos(), self.phi[:, 0].sin()
        hole = theta[:2]+torch.stack([c*a*cp-s*b*sp, s*a*cp+c*b*sp], dim=-1)
        normal = torch.stack([c*cp/a-s*sp/b, s*cp/a+c*sp/b], dim=-1)
        normal = -normal/normal.square().sum(dim=-1, keepdim=True).sqrt()
        n, m, h, q = len(pde), len(self.outer["right"]), len(hole), len(points)
        all_points = torch.cat([pde, self.outer["right"], self.outer["top"], self.outer["bottom"], hole, points, self.outer["left"], self.coords])
        count = n+3*m+h+q
        u, stress, ds, constitutive = self.fields(model.field, all_points, count)
        mse = lambda x: x.square().sum(dim=-1).mean()
        scale = self.scales["stress"]
        equilibrium = ((ds[:n, 0, 0]+ds[:n, 2, 1]).square()+(ds[:n, 2, 0]+ds[:n, 1, 1]).square()).mean()/scale**2
        material = mse((stress[:n]-constitutive[:n])/scale)
        left = mse(u[count:count+m])/self.scales["u"]**2
        right = ((stress[n:n+m, 0]-self.problem.P0_train).square()+stress[n:n+m, 2].square()).mean()/scale**2
        free = (mse(stress[n+m:n+2*m, 1:])+mse(stress[n+2*m:n+3*m, 1:]))/scale**2
        sh = stress[n+3*m:n+3*m+h]
        tx = sh[:, 0]*normal[:, 0]+sh[:, 2]*normal[:, 1]
        ty = sh[:, 2]*normal[:, 0]+sh[:, 1]*normal[:, 1]
        traction = (tx.square()+ty.square()).mean()/scale**2
        data = mse(u[count+m:]-self.obs_u)/self.scales["u"]**2
        common = equilibrium+material+left+right+free+traction+data
        weak = common.new_zeros(())
        consistency = common.new_zeros(())
        if self.weak_weight:
            vx, vy = virtual_work(constitutive[n+3*m+h:count], points, weights)
            weak = ((vx-self.work)/self.scales["stress"]).square().mean()+(vy/self.scales["stress"]).square().mean()
        if self.consistency_weight:
            consistency = mse((stress[n:n+3*m+h]-constitutive[n:n+3*m+h])/scale)
        loss = common+(self.data_weight-1)*data+self.weak_weight*weak+self.consistency_weight*consistency
        return loss, dict(common=common, weak=weak, boundary_constitutive=consistency)
