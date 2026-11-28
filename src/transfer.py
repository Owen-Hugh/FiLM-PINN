import json
from pathlib import Path
import numpy as np
import torch
from skfem import Basis, FacetBasis, MeshTri, BilinearForm, LinearForm, asm, condense, solve
from skfem.element import ElementTriP1, ElementVector
from skfem.helpers import sym_grad, ddot, trace
from .metrics import relative_l2
from .networks import FieldNetwork
from .fem_utils import sample_tri_p1


def tractions(y, case, p):
    if case == "A":
        right = p["T0"]*np.sin(np.pi*y/p["H"])
    elif case == "B":
        right = p["T0"]*((y >= p["patch_low"]*p["H"]) & (y <= p["patch_high"]*p["H"]))
    else:
        right = np.full_like(y, p["T0"]*(1 if case == "source" else .5))
    top = -p["T0"]/16 if case == "source" else -1.5*p["T0"]/16 if case == "C" else 0.
    return right, top


def von_mises(stress):
    a, b, c = stress[..., 0], stress[..., 1], stress[..., 2]
    return np.sqrt(np.maximum(a*a-a*b+b*b+3*c*c, 0))


def make_reference(config, output):
    p, r = config["physics"], config["reference"]
    case = config["target"]
    ys = np.unique(np.round(np.r_[np.linspace(0, p["H"], r["ny"]+1), p["H"]*np.array([p["patch_low"], p["patch_high"]])], 12))
    mesh = MeshTri.init_tensor(np.linspace(0, p["L"], r["nx"]+1), ys)
    basis = Basis(mesh, ElementVector(ElementTriP1()), intorder=2)
    E, nu = p["E"], p["nu"]
    lam, mu = E*nu/(1-nu**2), E/(2*(1+nu))

    @BilinearForm
    def stiffness(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return 2*mu*ddot(eu, ev)+lam*trace(eu)*trace(ev)

    @LinearForm
    def right_load(v, w):
        return tractions(w.x[1], case, p)[0]*v[0]

    @LinearForm
    def top_load(v, w):
        return tractions(w.x[1], case, p)[1]*v[1]

    right = FacetBasis(mesh, basis.elem, facets=mesh.facets_satisfying(lambda x: np.isclose(x[0], p["L"])))
    top = FacetBasis(mesh, basis.elem, facets=mesh.facets_satisfying(lambda x: np.isclose(x[1], p["H"])))
    K = asm(stiffness, basis)
    f = asm(right_load, right)+asm(top_load, top)
    fixed = basis.get_dofs(lambda x: np.isclose(x[0], 0) | np.isclose(x[1], 0)).all()
    prescribed = np.zeros(basis.N)
    if case == "D":
        prescribed[basis.nodal_dofs[0]] = .5*p["U0"]*mesh.p[0]/p["L"]
        prescribed[basis.nodal_dofs[1]] = .5*p["U0"]*mesh.p[1]/p["H"]
    u = solve(*condense(K, f, D=fixed, x=prescribed.copy()))
    grad = basis.interpolate(u).grad.mean(axis=-1)
    xx, yy, shear = grad[0, 0], grad[1, 1], grad[0, 1]+grad[1, 0]
    stress = np.column_stack([lam*(xx+yy)+2*mu*xx, lam*(xx+yy)+2*mu*yy, mu*shear])
    x, y = np.meshgrid(np.linspace(0, p["L"], r["eval_nx"]), np.linspace(0, p["H"], r["eval_ny"]))
    coords = np.vstack([x.ravel(), y.ravel()])
    displacement, elements = sample_tri_p1(mesh, u[basis.nodal_dofs].T, coords)
    sigma = stress[elements]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"reference.npz", x=x, y=y, u=displacement, sigma=sigma,
                        von_mises=von_mises(sigma), nodes=mesh.p.T, elements=mesh.t.T, nodal_u=u[basis.nodal_dofs].T)
    residual = K@u-f
    free = np.setdiff1d(np.arange(basis.N), fixed)
    checks = dict(free_residual_max=float(np.max(np.abs(residual[free]))),
                  dirichlet_error_max=float(np.max(np.abs(u[fixed]-prescribed[fixed]))),
                  applied_force=[float(f[d].sum()) for d in basis.nodal_dofs],
                  reaction_force=[float(residual[np.intersect1d(d, fixed)].sum()) for d in basis.nodal_dofs],
                  nodes=int(mesh.nvertices), elements=int(mesh.nelements))
    (output/"checks.json").write_text(json.dumps(checks, indent=2))
    return checks


def make_model(config, model, root=None):
    kind = "adapter" if model == "film" else "plain"
    network = FieldNetwork(kind, [[0.]], config["hidden_dim"], config["num_layers"], outputs=5)
    if config["target"] != "source":
        checkpoint = Path(root)/"runs"/"transfer"/"source"/"source"/config["source_tag"]/"model.pt"
        state = torch.load(checkpoint, map_location="cpu")
        missing, unexpected = network.load_state_dict(state["model"], strict=False)
        if unexpected or set(missing) != ({"adapters"} if kind == "adapter" else set()):
            raise RuntimeError((missing, unexpected))
    if kind == "adapter":
        tail_layers = config.get("adapter_tail_layers", 0)
        if not 0 <= tail_layers <= config["num_layers"]:
            raise ValueError("Invalid adapter_tail_layers")
        prefixes = tuple(f"layers.{index}." for index in range(config["num_layers"]-tail_layers, config["num_layers"]))
        for name, param in network.named_parameters():
            param.requires_grad_(name == "adapters" or bool(prefixes) and (name.startswith(prefixes) or name.startswith("output.")))
    return network


class TransferProblem:
    def __init__(self, config, device):
        self.config, self.p, self.case = config, config["physics"], config["target"]
        p = self.p
        n, m = config["pde_points"], config["edge_points"]
        order = config.get("quadrature_order", 0)
        if order:
            if n != order*order:
                raise ValueError("Quadrature point count does not match pde_points")
            nodes, weights = np.polynomial.legendre.leggauss(order)
            xx, yy = np.meshgrid((nodes+1)/2, (nodes+1)/2, indexing="ij")
            interior = torch.as_tensor(np.column_stack([xx.ravel(), yy.ravel()]), dtype=torch.float64)
            integration_weights = np.outer(weights/2, weights/2).ravel()
        else:
            interior = torch.quasirandom.SobolEngine(2, scramble=True, seed=config["seed"]).draw(n).double()
            integration_weights = np.full(n, 1/n)
        self.integration = torch.as_tensor(integration_weights, dtype=torch.float64, device=device)
        q = (torch.arange(m, dtype=torch.float64)+.5)/m
        right = torch.stack([torch.ones_like(q), q], dim=-1)
        top = torch.stack([q, torch.ones_like(q)], dim=-1)
        self.coords = torch.cat([interior, right, top])[None].to(device)
        self.n, self.m = n, m
        tx, top_ty = tractions(q.numpy()*p["H"], self.case, p)
        self.right_tx = torch.as_tensor(tx, dtype=torch.float64, device=device)
        self.top_ty = top_ty
        self.u_scale, self.s_scale = p["U0"], p["T0"]
        self.lam, self.mu = p["E"]*p["nu"]/(1-p["nu"]**2), p["E"]/(2*(1+p["nu"]))
        self.weak_weight = config.get("weak_weight", 0.)
        self.boundary_constitutive_weight = config.get("boundary_constitutive_weight", 0.)
        if self.weak_weight:
            x, y = interior.numpy().T
            t, wt = np.polynomial.legendre.leggauss(64)
            full_t, full_wt = (t+1)/2, wt/2
            right_t = p["patch_low"]+(p["patch_high"]-p["patch_low"])*full_t if self.case == "B" else full_t
            right_wt = full_wt*(p["patch_high"]-p["patch_low"]) if self.case == "B" else full_wt
            tx = tractions(right_t*p["H"], self.case, p)[0]
            derivatives_x, derivatives_y, work_x, work_y = [], [], [], []
            for i in range(3):
                px = np.polynomial.Legendre.basis(i)
                for j in range(4):
                    py = np.polynomial.Legendre.basis(j)
                    derivatives_x.append(y*(px(2*x-1)+2*x*px.deriv()(2*x-1))*py(2*y-1)/p["L"])
                    derivatives_y.append(x*px(2*x-1)*(py(2*y-1)+2*y*py.deriv()(2*y-1))/p["H"])
                    work_x.append(p["H"]*np.sum(right_wt*tx*right_t*py(2*right_t-1)))
                    work_y.append(p["L"]*self.top_ty*np.sum(full_wt*full_t*px(2*full_t-1)))
            scale = integration_weights[:, None]*p["L"]*p["H"]
            self.test_dx = torch.as_tensor(np.stack(derivatives_x, axis=-1)*scale, dtype=torch.float64, device=device)
            self.test_dy = torch.as_tensor(np.stack(derivatives_y, axis=-1)*scale, dtype=torch.float64, device=device)
            self.work_x = torch.as_tensor(work_x, dtype=torch.float64, device=device)
            self.work_y = torch.as_tensor(work_y, dtype=torch.float64, device=device)

    def fields(self, raw, coords):
        u = self.u_scale*(coords[..., :1]*coords[..., 1:2])*raw[..., :2]
        if self.case == "D":
            u = u+.5*self.p["U0"]*coords
        return torch.cat([u, self.s_scale*raw[..., 2:]], dim=-1)

    def loss(self, model):
        count = self.coords.shape[1] if self.boundary_constitutive_weight else self.n
        raw, jac = model.forward_with_jacobian(self.coords, derivative_count=count)
        raw, jac = raw[0], jac[0]
        coords = self.coords[0]
        x, y = coords[:count, 0], coords[:count, 1]
        ux_x = self.u_scale*y*(raw[:count, 0]+x*jac[:, 0, 0])/self.p["L"]
        uy_y = self.u_scale*x*(raw[:count, 1]+y*jac[:, 1, 1])/self.p["H"]
        shear = self.u_scale*(x*(raw[:count, 0]+y*jac[:, 0, 1])/self.p["H"]+y*(raw[:count, 1]+x*jac[:, 1, 0])/self.p["L"])
        if self.case == "D":
            ux_x = ux_x+.5*self.p["U0"]/self.p["L"]
            uy_y = uy_y+.5*self.p["U0"]/self.p["H"]
        stress = self.s_scale*raw[:, 2:]
        constitutive_stress = torch.stack([self.lam*(ux_x+uy_y)+2*self.mu*ux_x,
                                          self.lam*(ux_x+uy_y)+2*self.mu*uy_y, self.mu*shear], dim=-1)
        n, m = self.n, self.m
        mse = lambda v: v.square().mean()
        equilibrium = (self.integration*((jac[:n, 2, 0]/self.p["L"]+jac[:n, 4, 1]/self.p["H"]).square()
                       +(jac[:n, 4, 0]/self.p["L"]+jac[:n, 3, 1]/self.p["H"]).square())).sum()
        constitutive = (self.integration*((stress[:n]-constitutive_stress[:n])/self.s_scale).square().mean(dim=-1)).sum()
        boundary = mse((stress[n:n+m, 0]-self.right_tx)/self.s_scale)+mse(stress[n:n+m, 2]/self.s_scale)
        boundary = boundary+mse((stress[n+m:, 1]-self.top_ty)/self.s_scale)+mse(stress[n+m:, 2]/self.s_scale)
        total = equilibrium+5*constitutive+10*boundary
        terms = dict(equilibrium=equilibrium, constitutive=constitutive, boundary=boundary)
        if self.boundary_constitutive_weight:
            boundary_constitutive = mse((stress[n:]-constitutive_stress[n:])/self.s_scale)
            total = total+self.boundary_constitutive_weight*boundary_constitutive
            terms["boundary_constitutive"] = boundary_constitutive
        if self.weak_weight:
            vx = (constitutive_stress[:n, 0, None]*self.test_dx+constitutive_stress[:n, 2, None]*self.test_dy).sum(dim=0)
            vy = (constitutive_stress[:n, 2, None]*self.test_dx+constitutive_stress[:n, 1, None]*self.test_dy).sum(dim=0)
            weak = mse((vx-self.work_x)/self.s_scale)+mse((vy-self.work_y)/self.s_scale)
            total = total+self.weak_weight*weak
            terms["weak_equilibrium"] = weak
        return total, terms

    @torch.no_grad()
    def predict(self, model, points, batch=4096):
        predictions = []
        for start in range(0, len(points), batch):
            coords = torch.as_tensor(points[start:start+batch], dtype=self.coords.dtype, device=self.coords.device)
            coords = coords/coords.new_tensor([self.p["L"], self.p["H"]])
            raw = model(coords[None])[0]
            predictions.append(self.fields(raw, coords).cpu().numpy())
        return np.vstack(predictions)


def evaluate(problem, model, reference, output):
    with np.load(reference) as z:
        x, y = z["x"], z["y"]
        truth = np.column_stack([z["u"], z["sigma"], z["von_mises"]])
    pred = problem.predict(model, np.column_stack([x.ravel(), y.ravel()]))
    pred = np.column_stack([pred, von_mises(pred[:, 2:5])])
    metrics = {key:relative_l2(pred[:, i], truth[:, i]) for i, key in enumerate(["ux", "uy", "sigma_xx", "sigma_yy", "sigma_xy", "von_mises"])}
    metrics.update(u=relative_l2(pred[:, :2], truth[:, :2]), sigma=relative_l2(pred[:, 2:5], truth[:, 2:5]))
    if problem.config.get("validation_pde_points", 0):
        config = dict(problem.config, seed=problem.config["seed"]+7919,
                      pde_points=problem.config["validation_pde_points"], quadrature_order=0)
        independent = TransferProblem(config, problem.coords.device)
        with torch.no_grad():
            _, terms = independent.loss(model)
        metrics["validation_physics"] = {key:float(value) for key, value in terms.items()}
    np.savez_compressed(Path(output)/"fields.npz", x=x, y=y, reference=truth, prediction=pred)
    return metrics
