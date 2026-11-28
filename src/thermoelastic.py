import json
from pathlib import Path
import numpy as np
import torch
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, MeshLine, asm
from skfem.element import ElementLineP1
from skfem.helpers import dot, grad
from .networks import FieldNetwork
from .metrics import relative_l2


def make_reference(config, output):
    p = config["physics"]
    spec = config["reference"]
    nx, nt = spec["nx"], spec["nt"]
    if nx % 2 or nx % spec["eval_nx"] or nt % spec["eval_nt"]:
        raise ValueError("Reference mesh must resolve the interface and evaluation grid")
    x = np.linspace(0, p["L"], nx + 1)
    times = np.linspace(0, p["t_final"], nt + 1)
    basis = Basis(MeshLine(x), ElementLineP1(), intorder=3)

    @BilinearForm
    def mass(u, v, w):
        c = np.where(w.x[0] < p["interface"], *p["capacity"])
        return c*u*v

    @BilinearForm
    def stiffness(u, v, w):
        k = np.where(w.x[0] < p["interface"], *p["conductivity"])
        return k*dot(grad(u), grad(v))

    M, K = asm(mass, basis), asm(stiffness, basis)
    dt = times[1] - times[0]
    lhs, rhs_op = M + .5*dt*K, M - .5*dt*K
    factor = splu(lhs[1:-1, 1:-1].tocsc())
    boundary = lhs[1:-1][:, [0, nx]]
    T = np.zeros(nx+1)
    snapshots = [T.copy()]
    max_residual = 0.
    for step, t in enumerate(times[1:], 1):
        old = T.copy()
        prescribed = np.array([1-np.exp(-p["left_temperature_rate"]*t), p["right_temperature"]])
        rhs = (rhs_op@old)[1:-1] - boundary@prescribed
        T[1:-1] = factor.solve(rhs)
        T[[0, nx]] = prescribed
        residual = M@((T-old)/dt) + K@((T+old)/2)
        max_residual = max(max_residual, float(np.max(np.abs(residual[1:-1]))))
        if step % (nt//spec["eval_nt"]) == 0:
            snapshots.append(T.copy())
    temp = np.array(snapshots)
    hx = np.diff(x)
    left = (x[1:]+x[:-1])/2 < p["interface"]
    E = np.where(left, *p["E"])
    alpha = np.where(left, *p["alpha"])
    thermal_strain = alpha*(temp[:, 1:]+temp[:, :-1])/2
    stress = -(thermal_strain@hx)/(hx/E).sum()
    strain = thermal_strain + stress[:, None]/E
    displacement = np.column_stack([np.zeros(len(temp)), np.cumsum(strain*hx, axis=1)])
    stride = nx//spec["eval_nx"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"reference.npz", x=x[::stride], t=times[::nt//spec["eval_nt"]],
                        T=temp[:, ::stride], u=displacement[:, ::stride],
                        sigma=np.broadcast_to(stress[:, None], temp[:, ::stride].shape), nx=nx, nt=nt)
    checks = dict(heat_free_residual_max=max_residual,
                  right_displacement_max=float(np.max(np.abs(displacement[:, -1]))),
                  left_displacement_max=float(np.max(np.abs(displacement[:, 0]))),
                  right_temperature_max=float(np.max(np.abs(temp[:, -1]))),
                  stress_min=float(stress.min()), displacement_min=float(displacement.min()),
                  displacement_max=float(displacement.max()), nx=nx, nt=nt)
    (output/"checks.json").write_text(json.dumps(checks, indent=2))
    return checks


def make_model(config, model):
    p = config["physics"]
    properties = np.column_stack([p["E"], p["alpha"], p["conductivity"], p["capacity"]])
    properties = properties/np.mean(properties, axis=0)
    conditions = np.column_stack([np.tile(properties, (2, 1)), [[1, 0], [1, 0], [0, 1], [0, 1]]])
    return FieldNetwork(model, conditions, config["hidden_dim"], config["num_layers"])


def derivative(value, points):
    return torch.autograd.grad(value, points, torch.ones_like(value), create_graph=True, retain_graph=True)[0]


class ThermalProblem:
    def __init__(self, config, device):
        self.config = config
        self.p = config["physics"]
        n, ni = config["pde_points_per_layer"], config["interface_points"]
        sobol = torch.quasirandom.SobolEngine(2, scramble=True, seed=config["seed"])
        base = sobol.draw(n).to(dtype=torch.float64, device=device)
        time = torch.linspace(.0001, 1, ni, dtype=torch.float64, device=device)
        interface = torch.stack([torch.full_like(time, .5), time], dim=-1)
        left = base.clone()
        right = base.clone()
        left[:, 0] = .5*left[:, 0]
        right[:, 0] = .5+.5*right[:, 0]
        coords = torch.stack([torch.cat([z, interface]) for z in [left, right, left, right]])
        self.coords = coords.requires_grad_(True)
        self.n = n
        self.E = torch.tensor(self.p["E"], dtype=torch.float64, device=device)[:, None]
        self.alpha = torch.tensor(self.p["alpha"], dtype=torch.float64, device=device)[:, None]
        self.k = torch.tensor(self.p["conductivity"], dtype=torch.float64, device=device)[:, None]
        self.c = torch.tensor(self.p["capacity"], dtype=torch.float64, device=device)[:, None]
        self.scales = (1., .65, .008, .024)

    def fields(self, model, points):
        raw = model(points)
        x, t = points[:, :, 0], points[:, :, 1]
        T = (1-x[:2])*(1-torch.exp(-self.p["left_temperature_rate"]*t[:2])) + x[:2]*(1-x[:2])*t[:2]*raw[:2, :, 0]
        q = self.scales[1]*raw[:2, :, 1]
        u = self.scales[2]*x[2:]*(1-x[2:])*t[2:]*raw[2:, :, 0]
        sigma = self.scales[3]*t[2:]*raw[2:, :, 1]
        return T, q, u, sigma

    def loss_autograd(self, model):
        x = self.coords
        T, q, u, s = self.fields(model, x)
        dT = derivative(T, x)[:2]
        dq = derivative(q, x)[:2]
        du = derivative(u, x)[2:]
        ds = derivative(s, x)[2:]
        n = self.n
        mse = lambda value: value.square().mean()
        heat = mse((self.c*dT[:, :, 1]+dq[:, :, 0])[:, :n])
        flux = mse(((q+self.k*dT[:, :, 0])/.65)[:, :n])
        eq = mse(ds[:, :n, 0]/.024)
        constitutive = mse(((s/self.E-du[:, :, 0]+self.alpha*T)/.008)[:, :n])
        continuity = mse(T[0, n:]-T[1, n:]) + mse((q[0, n:]-q[1, n:])/.65)
        continuity = continuity+mse((u[0, n:]-u[1, n:])/.008)+mse((s[0, n:]-s[1, n:])/.024)
        total = heat+flux+eq+5*constitutive+10*continuity
        return total, dict(heat=heat, flux=flux, equilibrium=eq, constitutive=constitutive, interface=continuity)

    def loss(self, model):
        raw, jac = model.forward_with_jacobian(self.coords)
        x, t = self.coords[:, :, 0], self.coords[:, :, 1]
        g = 1-torch.exp(-self.p["left_temperature_rate"]*t[:2])
        gd = self.p["left_temperature_rate"]*(1-g)
        env = x*(1-x)
        T = (1-x[:2])*g+env[:2]*t[:2]*raw[:2, :, 0]
        Tx = -g+(1-2*x[:2])*t[:2]*raw[:2, :, 0]+env[:2]*t[:2]*jac[:2, :, 0, 0]
        Tt = (1-x[:2])*gd+env[:2]*(raw[:2, :, 0]+t[:2]*jac[:2, :, 0, 1])
        q, qx = .65*raw[:2, :, 1], .65*jac[:2, :, 1, 0]
        u = .008*env[2:]*t[2:]*raw[2:, :, 0]
        ux = .008*t[2:]*((1-2*x[2:])*raw[2:, :, 0]+env[2:]*jac[2:, :, 0, 0])
        s, sx = .024*t[2:]*raw[2:, :, 1], .024*t[2:]*jac[2:, :, 1, 0]
        n = self.n
        mse = lambda value: value.square().mean()
        heat = mse((self.c*Tt+qx)[:, :n])
        flux = mse(((q+self.k*Tx)/.65)[:, :n])
        eq = mse(sx[:, :n]/.024)
        constitutive = mse(((s/self.E-ux+self.alpha*T)/.008)[:, :n])
        continuity = mse(T[0, n:]-T[1, n:])+mse((q[0, n:]-q[1, n:])/.65)
        continuity = continuity+mse((u[0, n:]-u[1, n:])/.008)+mse((s[0, n:]-s[1, n:])/.024)
        return heat+flux+eq+5*constitutive+10*continuity, dict(heat=heat, flux=flux, equilibrium=eq, constitutive=constitutive, interface=continuity)

    @torch.no_grad()
    def predict(self, model, xy, batch=4096):
        predictions = []
        for start in range(0, len(xy), batch):
            pts = torch.as_tensor(xy[start:start+batch], dtype=self.coords.dtype, device=self.coords.device)
            fields = self.fields(model, pts[None].expand(4, -1, -1))
            index = (pts[:, 0] >= .5).long()
            row = torch.arange(len(pts), device=pts.device)
            predictions.append(torch.stack([fields[i][index, row] for i in [0, 2, 3]], dim=-1).cpu().numpy())
        return np.vstack(predictions)


def evaluate(problem, model, reference, output):
    with np.load(reference) as z:
        xx, tt = np.meshgrid(z["x"], z["t"])
        points = np.column_stack([xx.ravel(), tt.ravel()])
        truth = np.column_stack([z[k].ravel() for k in ("T", "u", "sigma")])
    prediction = problem.predict(model, points)
    metrics = {k:relative_l2(prediction[:, i], truth[:, i]) for i, k in enumerate(("T", "u", "sigma"))}
    np.savez_compressed(Path(output)/"fields.npz", x=xx, t=tt, reference=truth, prediction=prediction)
    return metrics
