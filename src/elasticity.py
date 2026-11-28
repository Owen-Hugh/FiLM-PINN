import json
from pathlib import Path
import numpy as np
import torch
from skfem import Basis, FacetBasis, MeshTri, BilinearForm, LinearForm, asm, condense, solve
from skfem.element import ElementTriP1, ElementVector
from skfem.helpers import sym_grad, ddot, trace
from .networks import FieldNetwork
from .metrics import relative_l2
from .fem_utils import sample_tri_p1


def region_ids(x, y, physics):
    return (x >= physics["interface_x"]).astype(int)+2*(y >= physics["interface_y"]).astype(int)


def von_mises(stress, nu):
    xx, yy, xy = stress[..., 0], stress[..., 1], stress[..., 2]
    zz = nu*(xx+yy)
    return np.sqrt(.5*((xx-yy)**2+(yy-zz)**2+(zz-xx)**2)+3*xy**2)


def make_reference(config, output):
    p, r = config["physics"], config["reference"]
    def axis(n, split):
        left = round(n*split)
        return np.r_[np.linspace(0, split, left+1), np.linspace(split, 1, n-left+1)[1:]]
    mesh = MeshTri.init_tensor(axis(r["nx"], p["interface_x"]), axis(r["ny"], p["interface_y"]))
    basis = Basis(mesh, ElementVector(ElementTriP1()), intorder=2)
    nu = p["nu"]

    @BilinearForm
    def stiffness(u, v, w):
        E = np.array(p["E"])[region_ids(w.x[0], w.x[1], p)]
        lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
        eu, ev = sym_grad(u), sym_grad(v)
        return 2*mu*ddot(eu, ev)+lam*trace(eu)*trace(ev)

    @LinearForm
    def loading(v, w):
        return p["traction_amplitude"]*w.x[1]*v[0]

    edge = FacetBasis(mesh, basis.elem, facets=mesh.facets_satisfying(lambda x: np.isclose(x[0], 1)))
    K, f = asm(stiffness, basis), asm(loading, edge)
    fixed = basis.get_dofs(lambda x: np.isclose(x[0], 0)).all()
    u = solve(*condense(K, f, D=fixed))
    free = np.setdiff1d(np.arange(basis.N), fixed)
    derivative = basis.interpolate(u).grad.mean(axis=-1)
    centroid = mesh.p[:, mesh.t].mean(axis=1)
    E = np.array(p["E"])[region_ids(*centroid, p)]
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
    exx, eyy, gxy = derivative[0, 0], derivative[1, 1], derivative[0, 1]+derivative[1, 0]
    stress = np.column_stack([lam*(exx+eyy)+2*mu*exx, lam*(exx+eyy)+2*mu*eyy, mu*gxy])
    x, y = np.meshgrid(np.linspace(0, 1, r["eval_n"]), np.linspace(0, 1, r["eval_n"]))
    coords = np.vstack([x.ravel(), y.ravel()])
    displacement, elements = sample_tri_p1(mesh, u[basis.nodal_dofs].T, coords)
    sigma = stress[elements]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"reference.npz", x=x, y=y, u=displacement, sigma=sigma,
                        von_mises=von_mises(sigma, nu), region_id=region_ids(*coords, p),
                        nodes=mesh.p.T, elements=mesh.t.T, nodal_u=u[basis.nodal_dofs].T)
    residual = K@u-f
    checks = dict(free_residual_max=float(np.max(np.abs(residual[free]))),
                  fixed_displacement_max=float(np.max(np.abs(u[fixed]))),
                  applied_force_x=float(f[basis.nodal_dofs[0]].sum()),
                  reaction_force_x=float(residual[np.intersect1d(fixed, basis.nodal_dofs[0])].sum()),
                  nodes=int(mesh.nvertices), elements=int(mesh.nelements))
    (output/"checks.json").write_text(json.dumps(checks, indent=2))
    return checks


def make_model(config, model):
    p = config["physics"]
    conditions = np.column_stack([np.log(np.array(p["E"])/np.median(p["E"])), np.full(4, p["nu"])])
    return FieldNetwork(model, conditions, config["hidden_dim"], config["num_layers"], outputs=5)


class ElasticProblem:
    def __init__(self, config, device):
        self.config, self.p = config, config["physics"]
        p = self.p
        n, m = config["pde_points_per_region"], config["edge_points"]
        order = config.get("quadrature_order", 0)
        if order:
            nodes, weights = np.polynomial.legendre.leggauss(order)
            gx, gy = np.meshgrid((nodes+1)/2, (nodes+1)/2)
            sample = torch.as_tensor(np.column_stack([gx.ravel(), gy.ravel()]), device=device, dtype=torch.float64)
            integration_weights = np.outer(weights, weights).ravel()/4
            n = order**2
        else:
            sample = torch.quasirandom.SobolEngine(2, scramble=True, seed=config["seed"]).draw(n).to(device=device, dtype=torch.float64)
            integration_weights = np.ones(n)/n
        q = torch.linspace(.0001, .9999, m, device=device, dtype=torch.float64)
        self.n, self.m = n, m
        self.bounds = [(0, p["interface_x"], 0, p["interface_y"]), (p["interface_x"], 1, 0, p["interface_y"]),
                       (0, p["interface_x"], p["interface_y"], 1), (p["interface_x"], 1, p["interface_y"], 1)]
        all_points = []
        for a, b, c, d in self.bounds:
            interior = sample*sample.new_tensor([b-a, d-c])+sample.new_tensor([a, c])
            left = torch.stack([torch.full_like(q, a), c+(d-c)*q], dim=-1)
            right = torch.stack([torch.full_like(q, b), c+(d-c)*q], dim=-1)
            bottom = torch.stack([a+(b-a)*q, torch.full_like(q, c)], dim=-1)
            top = torch.stack([a+(b-a)*q, torch.full_like(q, d)], dim=-1)
            all_points.append(torch.cat([interior, left, right, bottom, top]))
        self.coords = torch.stack(all_points)
        E = torch.tensor(p["E"], dtype=torch.float64, device=device)[:, None]
        nu = p["nu"]
        self.lam, self.mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
        self.u_scale, self.s_scale = .01, p["traction_amplitude"]
        self.const_scale = (self.lam+2*self.mu)*self.u_scale if config.get("constitutive_scaling") == "compliance" else self.s_scale
        self.weak_weight = config.get("weak_weight", 0.)
        if self.weak_weight:
            xy = self.coords[:, :n].cpu().numpy()
            areas = np.array([(b-a)*(d-c) for a,b,c,d in self.bounds])
            test_dx, test_dy, work = [], [], []
            for i in range(3):
                for j in range(4):
                    px, py = np.polynomial.Legendre.basis(i), np.polynomial.Legendre.basis(j)
                    x, y = xy[..., 0], xy[..., 1]
                    test_dx.append((px(2*x-1)+2*x*px.deriv()(2*x-1))*py(2*y-1))
                    test_dy.append(2*x*px(2*x-1)*py.deriv()(2*y-1))
                    work.append(p["traction_amplitude"]*(.5 if j == 0 else 1/6 if j == 1 else 0.))
            weight = areas[:, None, None]*integration_weights[None, :, None]
            self.test_dx = torch.as_tensor(np.stack(test_dx, axis=-1)*weight, dtype=torch.float64, device=device)
            self.test_dy = torch.as_tensor(np.stack(test_dy, axis=-1)*weight, dtype=torch.float64, device=device)
            self.work = torch.as_tensor(work, dtype=torch.float64, device=device)

    def loss(self, model):
        raw, jac = model.forward_with_jacobian(self.coords)
        x = self.coords[:, :, :1]
        u = self.u_scale*x*raw[:, :, :2]
        ux_x = self.u_scale*(raw[:, :, 0]+x[:, :, 0]*jac[:, :, 0, 0])
        uy_y = self.u_scale*x[:, :, 0]*jac[:, :, 1, 1]
        shear = self.u_scale*(x[:, :, 0]*jac[:, :, 0, 1]+raw[:, :, 1]+x[:, :, 0]*jac[:, :, 1, 0])
        s = raw[:, :, 2:]*self.s_scale
        ds = jac[:, :, 2:, :]*self.s_scale
        sc = torch.stack([self.lam*(ux_x+uy_y)+2*self.mu*ux_x, self.lam*(ux_x+uy_y)+2*self.mu*uy_y, self.mu*shear], dim=-1)
        mse = lambda value: value.square().mean()
        n, m = self.n, self.m
        equilibrium = mse((ds[:, :n, 0, 0]+ds[:, :n, 2, 1])/self.s_scale)+mse((ds[:, :n, 2, 0]+ds[:, :n, 1, 1])/self.s_scale)
        constitutive = mse((s[:, :n]-sc[:, :n])/(self.const_scale[:, :, None] if torch.is_tensor(self.const_scale) else self.const_scale))
        boundaries = torch.zeros((), dtype=x.dtype, device=x.device)
        for region in [1, 3]:
            sl = slice(n+m, n+2*m)
            boundaries = boundaries+mse((s[region, sl, 0]-self.p["traction_amplitude"]*self.coords[region, sl, 1])/self.s_scale)+mse(s[region, sl, 2]/self.s_scale)
        for region, edge in [(0, 2), (1, 2), (2, 3), (3, 3)]:
            sl = slice(n+edge*m, n+(edge+1)*m)
            boundaries = boundaries+mse(s[region, sl, 1:]/self.s_scale)
        interface = torch.zeros_like(boundaries)
        for left, right, le, re, components in [(0, 1, 1, 0, slice(0, 3, 2)), (2, 3, 1, 0, slice(0, 3, 2)), (0, 2, 3, 2, slice(1, 3)), (1, 3, 3, 2, slice(1, 3))]:
            ls, rs = slice(n+le*m, n+(le+1)*m), slice(n+re*m, n+(re+1)*m)
            interface = interface+mse((u[left, ls]-u[right, rs])/self.u_scale)
            interface = interface+mse((s[left, ls][:, components]-s[right, rs][:, components])/self.s_scale)
        total = equilibrium+5*constitutive+boundaries+10*interface
        terms = dict(equilibrium=equilibrium, constitutive=constitutive, boundary=boundaries, interface=interface)
        if self.weak_weight:
            vx = (sc[:, :n, 0, None]*self.test_dx+sc[:, :n, 2, None]*self.test_dy).sum(dim=(0, 1))
            vy = (sc[:, :n, 2, None]*self.test_dx+sc[:, :n, 1, None]*self.test_dy).sum(dim=(0, 1))
            weak = mse((vx-self.work)/self.s_scale)+mse(vy/self.s_scale)
            total = total+self.weak_weight*weak
            terms["weak_equilibrium"] = weak
        return total, terms

    @torch.no_grad()
    def predict(self, model, points, batch=4096):
        predictions = []
        for start in range(0, len(points), batch):
            z = points[start:start+batch]
            coords = torch.as_tensor(z, dtype=self.coords.dtype, device=self.coords.device)
            raw = model(coords[None].expand(4, -1, -1))
            rid = torch.as_tensor(region_ids(z[:, 0], z[:, 1], self.p), device=coords.device, dtype=torch.long)
            row = torch.arange(len(z), device=coords.device)
            chosen = raw[rid, row]
            values = torch.cat([self.u_scale*coords[:, :1]*chosen[:, :2], self.s_scale*chosen[:, 2:]], dim=-1)
            predictions.append(values.cpu().numpy())
        return np.vstack(predictions)


def evaluate(problem, model, reference, output):
    with np.load(reference) as z:
        x, y = z["x"], z["y"]
        truth = np.column_stack([z["u"], z["sigma"], z["von_mises"]])
    pred = problem.predict(model, np.column_stack([x.ravel(), y.ravel()]))
    pred = np.column_stack([pred, von_mises(pred[:, 2:5], problem.p["nu"])])
    metrics = {key:relative_l2(pred[:, i], truth[:, i]) for i, key in enumerate(["ux", "uy", "sigma_xx", "sigma_yy", "sigma_xy", "von_mises"])}
    metrics["u"] = relative_l2(pred[:, :2], truth[:, :2])
    np.savez_compressed(Path(output)/"fields.npz", x=x, y=y, reference=truth, prediction=pred)
    return metrics
