import numpy as np
import torch
from torch import nn
from .geometry import geometry_from_raw, raw_from_theta, domain_points, hole_points, outer_points, admissibility, DomainQuadrature, virtual_work
from .networks import FieldNetwork


class InverseModel(nn.Module):
    def __init__(self, config, theta, field=None):
        super().__init__()
        self.field = FieldNetwork("plain", [[0.]], config["hidden_dim"], config["num_layers"], 5) if field is None else field
        self.raw = nn.Parameter(torch.as_tensor(raw_from_theta(theta), dtype=torch.float64))


class InverseProblem:
    def __init__(self, config, obs_x, obs_u, device):
        self.config, self.p = config, config["physics"]
        self.coords = torch.as_tensor(obs_x, dtype=torch.float64, device=device)
        self.target = torch.as_tensor(obs_u, dtype=torch.float64, device=device)
        self.denominator = self.target.square().sum(dim=-1).mean().clamp_min(1.e-20)
        settings = config["refinement"]
        self.n, self.m, self.h = settings["pde_points"], settings["edge_points"], settings["hole_points"]
        self.base = torch.quasirandom.SobolEngine(2, scramble=True, seed=config["seed"]+100).draw(self.n).to(device=device, dtype=torch.float64)
        order = settings.get("quadrature_order", 0)
        self.quadrature = DomainQuadrature(order, device) if order else None
        if order and self.n != 4*order*order:
            raise ValueError("Quadrature point count does not match pde_points")
        self.outer = torch.as_tensor(outer_points(self.m)[self.m:], dtype=torch.float64, device=device)
        self.phi = torch.arange(self.h, dtype=torch.float64, device=device)*2*torch.pi/self.h
        self.data_weight = settings.get("data_weight", 10.)
        self.weak_weight = settings.get("weak_weight", 0.)
        self.boundary_consistency = settings.get("boundary_consistency", False)
        self.work = self.coords.new_tensor([self.p["traction"], 0., 0., 0.]*3)
        E, nu = self.p["E"], self.p["nu"]
        self.lam, self.mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
        self.u_scale, self.s_scale = .01, self.p["traction"]

    def loss(self, model):
        n, m, h = self.n, self.m, self.h
        center, matrix = geometry_from_raw(model.raw)
        if self.quadrature is None:
            pde, weights = domain_points(center, matrix, self.base)
            weights = weights/self.n
        else:
            pde, weights = self.quadrature(center, matrix)
        hole, normal = hole_points(center, matrix, self.phi)
        points = torch.cat([pde, self.outer, hole, self.coords])
        count = n+3*m+h if self.boundary_consistency else n
        raw, jac = model.field.forward_with_jacobian(points[None]+.5, derivative_count=count)
        raw, jac = raw[0], jac[0]
        x = points[:, 0]+.5
        u = self.u_scale*x[:, None]*raw[:, :2]
        stress = self.s_scale*raw[:, 2:]
        exx = self.u_scale*(raw[:count, 0]+x[:count]*jac[:, 0, 0])
        eyy = self.u_scale*x[:count]*jac[:, 1, 1]
        shear = self.u_scale*(x[:count]*jac[:, 0, 1]+raw[:count, 1]+x[:count]*jac[:, 1, 0])
        sigma = torch.stack([self.lam*(exx+eyy)+2*self.mu*exx, self.lam*(exx+eyy)+2*self.mu*eyy, self.mu*shear], dim=-1)
        eq_density = (jac[:n, 2, 0]+jac[:n, 4, 1]).square()+(jac[:n, 4, 0]+jac[:n, 3, 1]).square()
        const_density = ((stress[:n]-sigma[:n])/self.s_scale).square().sum(dim=-1)
        if self.quadrature is None:
            equilibrium, constitutive = eq_density.mean(), const_density.mean()
        else:
            equilibrium = (weights*eq_density).sum()/weights.sum()
            constitutive = (weights*const_density).sum()/weights.sum()
        if self.boundary_consistency:
            constitutive = constitutive+((stress[n:count]-sigma[n:count])/self.s_scale).square().sum(dim=-1).mean()
        right = stress[n:n+m]
        boundary = ((right[:, 0]-self.p["traction"]).square()+right[:, 2].square()).mean()/self.s_scale**2
        free = stress[n+m:n+3*m]
        boundary = boundary+(free[:, 1].square()+free[:, 2].square()).mean()/self.s_scale**2
        sh = stress[n+3*m:n+3*m+h]
        nx, ny = normal[:, 0], normal[:, 1]
        hole_loss = ((sh[:, 0]*nx+sh[:, 2]*ny).square()+(sh[:, 2]*nx+sh[:, 1]*ny).square()).mean()/self.s_scale**2
        data = (u[n+3*m+h:]-self.target).square().sum(dim=-1).mean()/self.denominator
        penalty = admissibility(center, matrix, margin=.001)
        weak = torch.zeros_like(equilibrium)
        if self.weak_weight:
            vx, vy = virtual_work(sigma[:n], pde, weights)
            weak = ((vx-self.work)/self.s_scale).square().mean()+(vy/self.s_scale).square().mean()
        physics = equilibrium+constitutive+boundary+hole_loss+self.weak_weight*weak
        total = physics+self.data_weight*data+100*penalty
        return total, dict(equilibrium=equilibrium, constitutive=constitutive, boundary=boundary, hole=hole_loss,
                           observation=data, admissibility=penalty, weak_equilibrium=weak, physics=physics)

    @torch.no_grad()
    def predict(self, model, points, batch=4096):
        rows = []
        for start in range(0, len(points), batch):
            coords = torch.as_tensor(points[start:start+batch], dtype=self.coords.dtype, device=self.coords.device)
            raw = model.field(coords[None]+.5)[0]
            rows.append((self.u_scale*(coords[:, :1]+.5)*raw[:, :2]).cpu().numpy())
        return np.vstack(rows)
