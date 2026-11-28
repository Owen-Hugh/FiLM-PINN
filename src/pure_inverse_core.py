import argparse
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn
from skfem import Basis, BilinearForm, ElementTriP1, ElementVector, FacetBasis, LinearForm, MeshTri, asm
from skfem.helpers import ddot, sym_grad, trace
THETA_TRUE = {'Xc1': 0.05, 'Xc2': 0.1, 'A': 0.35, 'B': 0.15, 'Gamma_deg': -30.0}

@dataclass
class ProblemConfig:
    xmin: float = -0.5
    xmax: float = 0.5
    ymin: float = -0.5
    ymax: float = 0.5
    E: float = 1.0
    nu: float = 0.3
    P0: float = 0.003
    load_scale: float = 100.0
    plane_strain: bool = True

    @property
    def P0_train(self) -> float:
        return self.P0 * self.load_scale

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

class MixedElasticityNet(nn.Module):

    def __init__(self, hidden_dim: int, num_layers: int, u_scale: float, stress_scale: float):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 2
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 5))
        self.net = nn.Sequential(*layers)
        self.u_scale = float(u_scale)
        self.stress_scale = float(stress_scale)

    def forward(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(xy)
        u = self.u_scale * raw[:, 0:2]
        sigma = self.stress_scale * raw[:, 2:5]
        return (u, sigma)

def plane_strain_lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return (lam, mu)

def inside_ellipse_np(x: np.ndarray, y: np.ndarray, theta: dict[str, float]) -> np.ndarray:
    gamma = math.radians(theta['Gamma_deg'])
    dx = x - theta['Xc1']
    dy = y - theta['Xc2']
    c = np.cos(gamma)
    s = np.sin(gamma)
    xl = c * dx + s * dy
    yl = -s * dx + c * dy
    return (xl / theta['A']) ** 2 + (yl / theta['B']) ** 2 <= 1.0

@BilinearForm
def fem_stiffness(u, v, w):
    eps_u = sym_grad(u)
    eps_v = sym_grad(v)
    return 2.0 * w.mu * ddot(eps_u, eps_v) + w.lam * trace(eps_u) * trace(eps_v)

@LinearForm
def fem_right_traction(v, w):
    return w.tx * v[0] + w.ty * v[1]

def solve_fem_reference(problem: ProblemConfig, nx: int, ny: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    x_grid = np.linspace(problem.xmin, problem.xmax, nx + 1)
    y_grid = np.linspace(problem.ymin, problem.ymax, ny + 1)
    mesh = MeshTri.init_tensor(x_grid, y_grid)
    cent = mesh.p[:, mesh.t].mean(axis=1)
    remove = np.nonzero(inside_ellipse_np(cent[0], cent[1], THETA_TRUE))[0]
    if len(remove):
        mesh = mesh.remove_elements(remove).remove_unused_nodes()
    element = ElementVector(ElementTriP1())
    basis = Basis(mesh, element, intorder=3)
    (lam, mu) = plane_strain_lame(problem.E, problem.nu)
    K = asm(fem_stiffness, basis, lam=lam, mu=mu).tocsr()
    right_facets = mesh.facets_satisfying(lambda x: np.isclose(x[0], problem.xmax))
    fbasis = FacetBasis(mesh, element, facets=right_facets, intorder=3)
    f = np.asarray(asm(fem_right_traction, fbasis, tx=problem.P0, ty=0.0), dtype=float).ravel()
    fixed = np.asarray(basis.get_dofs(lambda x: np.isclose(x[0], problem.xmin)).all(), dtype=int)
    all_dofs = np.arange(K.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    U = np.zeros(K.shape[0])
    U[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    U_node = U[basis.nodal_dofs]
    x = mesh.p[0]
    y = mesh.p[1]
    bid = np.full(mesh.p.shape[1], -1, dtype=int)
    boundary_nodes = mesh.boundary_nodes()
    bid[boundary_nodes] = 4
    bid[np.isclose(x, problem.xmin)] = 0
    bid[np.isclose(x, problem.xmax)] = 1
    bid[np.isclose(y, problem.ymin)] = 2
    bid[np.isclose(y, problem.ymax)] = 3
    full = pd.DataFrame({'x': x, 'y': y, 'boundary_id': bid, 'ux': U_node[0], 'uy': U_node[1]})
    meas_frames = []
    side_specs = [(0, 'left', 'y'), (1, 'right', 'y'), (2, 'bottom', 'x'), (3, 'top', 'x')]
    for (side_id, side_name, sort_col) in side_specs:
        side = full[full['boundary_id'] == side_id].sort_values(sort_col).reset_index(drop=True)
        if len(side) == 0:
            continue
        idx = np.linspace(0, len(side) - 1, 10).round().astype(int)
        sel = side.iloc[idx].copy()
        sel['side'] = side_name
        meas_frames.append(sel)
    meas = pd.concat(meas_frames, ignore_index=True)
    residual = K @ U - f
    left_nodes = np.nonzero(np.isclose(mesh.p[0], problem.xmin))[0]
    reaction_x = float(np.sum(residual[basis.nodal_dofs[0, left_nodes]]))
    meta = {'n_nodes': int(mesh.p.shape[1]), 'n_elements': int(mesh.t.shape[1]), 'reaction_x': reaction_x, 'expected_reaction_x': -problem.P0 * problem.height}
    return (full, meas, meta)

def logit(x: float) -> float:
    x = min(max(float(x), 1e-08), 1.0 - 1e-08)
    return math.log(x / (1.0 - x))

def init_raw_theta(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    bounds = theta_bounds()
    init = [float(args.init_Xc1), float(args.init_Xc2), float(args.init_A), float(args.init_B), math.radians(float(args.init_Gamma))]
    raw = []
    for (value, (low, high)) in zip(init, bounds):
        raw.append(logit((value - low) / (high - low)))
    return torch.tensor(raw, device=device, dtype=dtype)

def theta_bounds() -> list[tuple[float, float]]:
    return [(-0.25, 0.25), (-0.25, 0.25), (0.08, 0.42), (0.05, 0.3), (math.radians(-90.0), math.radians(90.0))]

def theta_from_raw(raw_theta: torch.Tensor) -> torch.Tensor:
    values = []
    for (i, (low, high)) in enumerate(theta_bounds()):
        z = torch.sigmoid(raw_theta[i])
        values.append(torch.as_tensor(low, dtype=raw_theta.dtype, device=raw_theta.device) + (high - low) * z)
    return torch.stack(values)

def theta_dict(theta: torch.Tensor) -> dict[str, float]:
    vals = theta.detach().cpu().numpy().astype(float)
    return {'Xc1': float(vals[0]), 'Xc2': float(vals[1]), 'A': float(vals[2]), 'B': float(vals[3]), 'Gamma_deg': float(math.degrees(vals[4]))}

def ellipse_boundary(theta: torch.Tensor, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    (xc, yc, A, B, gamma) = [theta[i] for i in range(5)]
    c = torch.cos(gamma)
    s = torch.sin(gamma)
    cp = torch.cos(phi)
    sp = torch.sin(phi)
    xl = A * cp
    yl = B * sp
    x = xc + c * xl - s * yl
    y = yc + s * xl + c * yl
    nx_void = cp / torch.clamp(A, min=1e-12)
    ny_void = sp / torch.clamp(B, min=1e-12)
    nx_g = c * nx_void - s * ny_void
    ny_g = s * nx_void + c * ny_void
    n_void = torch.cat([nx_g, ny_g], dim=1)
    n_void = n_void / torch.clamp(torch.linalg.norm(n_void, dim=1, keepdim=True), min=1e-12)
    normal_solid = -n_void
    return (torch.cat([x, y], dim=1), normal_solid)

def domain_points_from_base(theta: torch.Tensor, base: torch.Tensor, problem: ProblemConfig) -> torch.Tensor:
    angle = 2.0 * math.pi * base[:, 0:1]
    s_radial = base[:, 1:2]
    direction = torch.cat([torch.cos(angle), torch.sin(angle)], dim=1)
    (xc, yc, A, B, gamma) = [theta[i] for i in range(5)]
    cg = torch.cos(gamma)
    sg = torch.sin(gamma)
    dx = direction[:, 0:1]
    dy = direction[:, 1:2]
    dloc_x = cg * dx + sg * dy
    dloc_y = -sg * dx + cg * dy
    r_inner = 1.0 / torch.sqrt((dloc_x / A) ** 2 + (dloc_y / B) ** 2 + 1e-18)
    eps = torch.as_tensor(1e-12, dtype=base.dtype, device=base.device)
    xmax = torch.as_tensor(problem.xmax, dtype=base.dtype, device=base.device)
    xmin = torch.as_tensor(problem.xmin, dtype=base.dtype, device=base.device)
    ymax = torch.as_tensor(problem.ymax, dtype=base.dtype, device=base.device)
    ymin = torch.as_tensor(problem.ymin, dtype=base.dtype, device=base.device)
    tx = torch.where(dx > 0, (xmax - xc) / torch.clamp(dx, min=eps), (xmin - xc) / torch.clamp(dx, max=-eps))
    ty = torch.where(dy > 0, (ymax - yc) / torch.clamp(dy, min=eps), (ymin - yc) / torch.clamp(dy, max=-eps))
    r_outer = torch.minimum(tx, ty)
    r_inner = r_inner + 0.0001
    span = torch.clamp(r_outer ** 2 - r_inner ** 2, min=1e-10)
    radius = torch.sqrt(r_inner ** 2 + s_radial * span)
    center = torch.stack([xc, yc]).reshape(1, 2)
    return center + radius * direction

def sample_sobol(n: int, dim: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=int(seed))
    return engine.draw(n).to(device=device, dtype=dtype)

def fixed_outer_points(problem: ProblemConfig, n_outer: int, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    per_side = max(1, n_outer // 4)
    s = torch.linspace(0.0, 1.0, per_side, dtype=dtype, device=device).reshape(-1, 1)
    xmin = torch.full_like(s, problem.xmin)
    xmax = torch.full_like(s, problem.xmax)
    ymin = torch.full_like(s, problem.ymin)
    ymax = torch.full_like(s, problem.ymax)
    y = problem.ymin + problem.height * s
    x = problem.xmin + problem.width * s
    return {'left': torch.cat([xmin, y], dim=1), 'right': torch.cat([xmax, y], dim=1), 'bottom': torch.cat([x, ymin], dim=1), 'top': torch.cat([x, ymax], dim=1), 'left_normal': torch.tensor([-1.0, 0.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1), 'right_normal': torch.tensor([1.0, 0.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1), 'bottom_normal': torch.tensor([0.0, -1.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1), 'top_normal': torch.tensor([0.0, 1.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1)}

def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True, only_inputs=True)[0]

def fields(model: MixedElasticityNet, xy_in: torch.Tensor, problem: ProblemConfig) -> dict[str, torch.Tensor]:
    xy = xy_in.clone()
    if not xy.requires_grad:
        xy.requires_grad_(True)
    (u, sigma_hat) = model(xy)
    ux = u[:, 0:1]
    uy = u[:, 1:2]
    gux = grad(ux, xy)
    guy = grad(uy, xy)
    eps11 = gux[:, 0:1]
    eps22 = guy[:, 1:2]
    gamma12 = gux[:, 1:2] + guy[:, 0:1]
    (lam, mu) = plane_strain_lame(problem.E, problem.nu)
    lam_t = torch.as_tensor(lam, dtype=xy.dtype, device=xy.device)
    mu_t = torch.as_tensor(mu, dtype=xy.dtype, device=xy.device)
    tr = eps11 + eps22
    sigma11_const = 2.0 * mu_t * eps11 + lam_t * tr
    sigma22_const = 2.0 * mu_t * eps22 + lam_t * tr
    sigma12_const = mu_t * gamma12
    sigma_const = torch.cat([sigma11_const, sigma22_const, sigma12_const], dim=1)
    return {'xy': xy, 'u': u, 'sigma_hat': sigma_hat, 'sigma_const': sigma_const, 'sigma11': sigma_hat[:, 0:1], 'sigma22': sigma_hat[:, 1:2], 'sigma12': sigma_hat[:, 2:3]}

def traction_from_fields(f: dict[str, torch.Tensor], normal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nx = normal[:, 0:1]
    ny = normal[:, 1:2]
    tx = f['sigma11'] * nx + f['sigma12'] * ny
    ty = f['sigma12'] * nx + f['sigma22'] * ny
    return (tx, ty)

def compute_losses(model: MixedElasticityNet, raw_theta: torch.Tensor, problem: ProblemConfig, base_pde: torch.Tensor, phi_hole: torch.Tensor, outer: dict[str, torch.Tensor], obs_xy: torch.Tensor, obs_u_train: torch.Tensor, scales: dict[str, float]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    theta = theta_from_raw(raw_theta)
    xy_pde = domain_points_from_base(theta, base_pde, problem)
    f_pde = fields(model, xy_pde, problem)
    gs11 = grad(f_pde['sigma11'], f_pde['xy'])
    gs12 = grad(f_pde['sigma12'], f_pde['xy'])
    gs22 = grad(f_pde['sigma22'], f_pde['xy'])
    rx = gs11[:, 0:1] + gs12[:, 1:2]
    ry = gs12[:, 0:1] + gs22[:, 1:2]
    eq_raw = torch.mean(rx ** 2 + ry ** 2)
    const_raw = torch.mean(torch.sum((f_pde['sigma_hat'] - f_pde['sigma_const']) ** 2, dim=1, keepdim=True))
    (u_left, _) = model(outer['left'])
    left_raw = torch.mean(torch.sum(u_left ** 2, dim=1, keepdim=True))
    f_right = fields(model, outer['right'], problem)
    (txr, tyr) = traction_from_fields(f_right, outer['right_normal'])
    right_raw = torch.mean((txr - problem.P0_train) ** 2 + tyr ** 2)
    f_top = fields(model, outer['top'], problem)
    f_bottom = fields(model, outer['bottom'], problem)
    (txt, tyt) = traction_from_fields(f_top, outer['top_normal'])
    (txb, tyb) = traction_from_fields(f_bottom, outer['bottom_normal'])
    outer_free_raw = torch.mean(txt ** 2 + tyt ** 2) + torch.mean(txb ** 2 + tyb ** 2)
    (xy_hole, n_hole) = ellipse_boundary(theta, phi_hole)
    f_hole = fields(model, xy_hole, problem)
    (txh, tyh) = traction_from_fields(f_hole, n_hole)
    hole_raw = torch.mean(txh ** 2 + tyh ** 2)
    (pred_obs, _) = model(obs_xy)
    data_raw = torch.mean(torch.sum((pred_obs - obs_u_train) ** 2, dim=1, keepdim=True))
    stress_scale = max(scales['stress'], 1e-12)
    u_scale = max(scales['u'], 1e-12)
    eq = eq_raw / stress_scale ** 2
    const = const_raw / stress_scale ** 2
    left = left_raw / u_scale ** 2
    right = right_raw / stress_scale ** 2
    outer_free = outer_free_raw / stress_scale ** 2
    hole = hole_raw / stress_scale ** 2
    data = data_raw / u_scale ** 2
    total = eq + const + left + right + outer_free + hole + data
    info = {'total_loss': total, 'loss_equilibrium': eq, 'loss_constitutive': const, 'loss_left_dirichlet': left, 'loss_right_traction': right, 'loss_outer_free_traction': outer_free, 'loss_inner_hole_traction': hole, 'loss_data': data, 'equilibrium_rms': torch.sqrt(eq_raw), 'constitutive_rms': torch.sqrt(const_raw), 'outer_traction_rms': torch.sqrt(right_raw + outer_free_raw), 'inner_hole_traction_rms': torch.sqrt(hole_raw), 'data_rmse_train': torch.sqrt(data_raw)}
    return (total, info)

def relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    denom = float(np.sqrt(np.sum(true ** 2)))
    return float(np.sqrt(np.sum((pred - true) ** 2)) / max(denom, 1e-18))

def rmse_u(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - true) ** 2, axis=1)))) if len(pred) else float('nan')
