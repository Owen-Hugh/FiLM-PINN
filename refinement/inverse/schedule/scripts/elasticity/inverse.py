from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn

from skfem import Basis, BilinearForm, ElementTriP1, ElementVector, FacetBasis, LinearForm, MeshTri, asm
from skfem.helpers import ddot, sym_grad, trace


THIS_DIR = Path(__file__).resolve().parent
RUNS_DIR = THIS_DIR / "runs" / "case0_float64_full"

THETA_TRUE = {
    "Xc1": 0.05,
    "Xc2": 0.10,
    "A": 0.35,
    "B": 0.15,
    "Gamma_deg": -30.0,
}

THETA_INIT = {
    "Xc1": 0.0,
    "Xc2": 0.0,
    "A": 0.25,
    "B": 0.25,
    "Gamma_deg": 0.0,
}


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
        return u, sigma


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zhang Case0 linear-elastic elliptic-void strong-form PINN inverse.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, choices=["float32", "float64"], default="float64")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--load-scale", type=float, default=100.0)
    parser.add_argument("--init-Xc1", type=float, default=THETA_INIT["Xc1"])
    parser.add_argument("--init-Xc2", type=float, default=THETA_INIT["Xc2"])
    parser.add_argument("--init-A", type=float, default=THETA_INIT["A"])
    parser.add_argument("--init-B", type=float, default=THETA_INIT["B"])
    parser.add_argument("--init-Gamma", type=float, default=THETA_INIT["Gamma_deg"], help="Initial ellipse angle in degrees.")
    parser.add_argument("--pretrain-iters", type=int, default=50000)
    parser.add_argument("--inverse-iters", type=int, default=200000)
    parser.add_argument("--full-iters", type=int, default=1000000)
    parser.add_argument("--use-lbfgs", action="store_true")
    parser.add_argument("--lbfgs-iters", type=int, default=5000)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--lr-net", type=float, default=1.0e-3)
    parser.add_argument("--lr-theta", type=float, default=1.0e-4)
    parser.add_argument("--lbfgs-lr", type=float, default=0.2)
    parser.add_argument("--n-pde", type=int, default=3200)
    parser.add_argument("--n-outer", type=int, default=160)
    parser.add_argument("--n-hole", type=int, default=160)
    parser.add_argument("--n-meas-per-side", type=int, default=10)
    parser.add_argument("--fem-nx", type=int, default=100)
    parser.add_argument("--fem-ny", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument("--record-every", type=int, default=1000)
    parser.add_argument("--print-every", type=int, default=5000)
    parser.add_argument("--stop-after-pretrain", action="store_true", help="Run only the fixed-geometry pretrain stage and write diagnostics.")
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def apply_quick_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.quick:
        args.pretrain_iters = min(args.pretrain_iters, 20)
        args.inverse_iters = min(args.inverse_iters, 20)
        args.lbfgs_iters = min(args.lbfgs_iters, 5)
        args.hidden_dim = min(args.hidden_dim, 24)
        args.num_layers = min(args.num_layers, 2)
        args.n_pde = min(args.n_pde, 256)
        args.n_outer = min(args.n_outer, 48)
        args.n_hole = min(args.n_hole, 48)
        args.fem_nx = min(args.fem_nx, 30)
        args.fem_ny = min(args.fem_ny, 30)
        args.record_every = min(args.record_every, 5)
        args.print_every = min(args.print_every, 10)
    return args


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def dtype_from_arg(name: str) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def plane_strain_lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def rotate_np(x: np.ndarray, y: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    c = np.cos(gamma)
    s = np.sin(gamma)
    return c * x - s * y, s * x + c * y


def inside_ellipse_np(x: np.ndarray, y: np.ndarray, theta: dict[str, float]) -> np.ndarray:
    gamma = math.radians(theta["Gamma_deg"])
    dx = x - theta["Xc1"]
    dy = y - theta["Xc2"]
    # Rotate global coordinates into ellipse-local coordinates.
    c = np.cos(gamma)
    s = np.sin(gamma)
    xl = c * dx + s * dy
    yl = -s * dx + c * dy
    return (xl / theta["A"]) ** 2 + (yl / theta["B"]) ** 2 <= 1.0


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
    lam, mu = plane_strain_lame(problem.E, problem.nu)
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
    full = pd.DataFrame({"x": x, "y": y, "boundary_id": bid, "ux": U_node[0], "uy": U_node[1]})

    meas_frames = []
    side_specs = [(0, "left", "y"), (1, "right", "y"), (2, "bottom", "x"), (3, "top", "x")]
    for side_id, side_name, sort_col in side_specs:
        side = full[full["boundary_id"] == side_id].sort_values(sort_col).reset_index(drop=True)
        if len(side) == 0:
            continue
        idx = np.linspace(0, len(side) - 1, 10).round().astype(int)
        sel = side.iloc[idx].copy()
        sel["side"] = side_name
        meas_frames.append(sel)
    meas = pd.concat(meas_frames, ignore_index=True)
    residual = K @ U - f
    left_nodes = np.nonzero(np.isclose(mesh.p[0], problem.xmin))[0]
    reaction_x = float(np.sum(residual[basis.nodal_dofs[0, left_nodes]]))
    meta = {
        "n_nodes": int(mesh.p.shape[1]),
        "n_elements": int(mesh.t.shape[1]),
        "reaction_x": reaction_x,
        "expected_reaction_x": -problem.P0 * problem.height,
    }
    return full, meas, meta


def logit(x: float) -> float:
    x = min(max(float(x), 1.0e-8), 1.0 - 1.0e-8)
    return math.log(x / (1.0 - x))


def init_raw_theta(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    bounds = theta_bounds()
    init = [
        float(args.init_Xc1),
        float(args.init_Xc2),
        float(args.init_A),
        float(args.init_B),
        math.radians(float(args.init_Gamma)),
    ]
    raw = []
    for value, (low, high) in zip(init, bounds):
        raw.append(logit((value - low) / (high - low)))
    return torch.tensor(raw, device=device, dtype=dtype)


def initial_theta_dict(args: argparse.Namespace) -> dict[str, float]:
    return {
        "Xc1": float(args.init_Xc1),
        "Xc2": float(args.init_Xc2),
        "A": float(args.init_A),
        "B": float(args.init_B),
        "Gamma_deg": float(args.init_Gamma),
    }


def theta_bounds() -> list[tuple[float, float]]:
    return [
        (-0.25, 0.25),
        (-0.25, 0.25),
        (0.08, 0.42),
        (0.05, 0.30),
        (math.radians(-90.0), math.radians(90.0)),
    ]


def theta_from_raw(raw_theta: torch.Tensor) -> torch.Tensor:
    values = []
    for i, (low, high) in enumerate(theta_bounds()):
        z = torch.sigmoid(raw_theta[i])
        values.append(torch.as_tensor(low, dtype=raw_theta.dtype, device=raw_theta.device) + (high - low) * z)
    return torch.stack(values)


def theta_dict(theta: torch.Tensor) -> dict[str, float]:
    vals = theta.detach().cpu().numpy().astype(float)
    return {
        "Xc1": float(vals[0]),
        "Xc2": float(vals[1]),
        "A": float(vals[2]),
        "B": float(vals[3]),
        "Gamma_deg": float(math.degrees(vals[4])),
    }


def theta_error(theta: torch.Tensor) -> dict[str, float]:
    vals = theta_dict(theta)
    return {
        "Xc1_abs_error": abs(vals["Xc1"] - THETA_TRUE["Xc1"]),
        "Xc2_abs_error": abs(vals["Xc2"] - THETA_TRUE["Xc2"]),
        "A_abs_error": abs(vals["A"] - THETA_TRUE["A"]),
        "B_abs_error": abs(vals["B"] - THETA_TRUE["B"]),
        "Gamma_abs_error_deg": abs(vals["Gamma_deg"] - THETA_TRUE["Gamma_deg"]),
    }


def ellipse_boundary(theta: torch.Tensor, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xc, yc, A, B, gamma = [theta[i] for i in range(5)]
    c = torch.cos(gamma)
    s = torch.sin(gamma)
    cp = torch.cos(phi)
    sp = torch.sin(phi)
    xl = A * cp
    yl = B * sp
    x = xc + c * xl - s * yl
    y = yc + s * xl + c * yl
    # grad of local ellipse level set points from void to solid.
    nx_void = cp / torch.clamp(A, min=1.0e-12)
    ny_void = sp / torch.clamp(B, min=1.0e-12)
    nx_g = c * nx_void - s * ny_void
    ny_g = s * nx_void + c * ny_void
    n_void = torch.cat([nx_g, ny_g], dim=1)
    n_void = n_void / torch.clamp(torch.linalg.norm(n_void, dim=1, keepdim=True), min=1.0e-12)
    # Solid-domain outward normal on a hole points into the void.
    normal_solid = -n_void
    return torch.cat([x, y], dim=1), normal_solid


def domain_points_from_base(theta: torch.Tensor, base: torch.Tensor, problem: ProblemConfig) -> torch.Tensor:
    angle = 2.0 * math.pi * base[:, 0:1]
    s_radial = base[:, 1:2]
    direction = torch.cat([torch.cos(angle), torch.sin(angle)], dim=1)
    xc, yc, A, B, gamma = [theta[i] for i in range(5)]
    cg = torch.cos(gamma)
    sg = torch.sin(gamma)
    dx = direction[:, 0:1]
    dy = direction[:, 1:2]
    dloc_x = cg * dx + sg * dy
    dloc_y = -sg * dx + cg * dy
    r_inner = 1.0 / torch.sqrt((dloc_x / A) ** 2 + (dloc_y / B) ** 2 + 1.0e-18)
    eps = torch.as_tensor(1.0e-12, dtype=base.dtype, device=base.device)
    xmax = torch.as_tensor(problem.xmax, dtype=base.dtype, device=base.device)
    xmin = torch.as_tensor(problem.xmin, dtype=base.dtype, device=base.device)
    ymax = torch.as_tensor(problem.ymax, dtype=base.dtype, device=base.device)
    ymin = torch.as_tensor(problem.ymin, dtype=base.dtype, device=base.device)
    tx = torch.where(dx > 0, (xmax - xc) / torch.clamp(dx, min=eps), (xmin - xc) / torch.clamp(dx, max=-eps))
    ty = torch.where(dy > 0, (ymax - yc) / torch.clamp(dy, min=eps), (ymin - yc) / torch.clamp(dy, max=-eps))
    r_outer = torch.minimum(tx, ty)
    r_inner = r_inner + 1.0e-4
    span = torch.clamp(r_outer**2 - r_inner**2, min=1.0e-10)
    radius = torch.sqrt(r_inner**2 + s_radial * span)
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
    return {
        "left": torch.cat([xmin, y], dim=1),
        "right": torch.cat([xmax, y], dim=1),
        "bottom": torch.cat([x, ymin], dim=1),
        "top": torch.cat([x, ymax], dim=1),
        "left_normal": torch.tensor([-1.0, 0.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1),
        "right_normal": torch.tensor([1.0, 0.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1),
        "bottom_normal": torch.tensor([0.0, -1.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1),
        "top_normal": torch.tensor([0.0, 1.0], dtype=dtype, device=device).reshape(1, 2).repeat(per_side, 1),
    }


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def fields(model: MixedElasticityNet, xy_in: torch.Tensor, problem: ProblemConfig) -> dict[str, torch.Tensor]:
    # Do not detach here: geometry-parameterized PDE and hole-boundary points
    # must keep their computational graph back to the trainable ellipse
    # parameters, while still being differentiable with respect to x,y.
    xy = xy_in.clone()
    if not xy.requires_grad:
        xy.requires_grad_(True)
    u, sigma_hat = model(xy)
    ux = u[:, 0:1]
    uy = u[:, 1:2]
    gux = grad(ux, xy)
    guy = grad(uy, xy)
    eps11 = gux[:, 0:1]
    eps22 = guy[:, 1:2]
    gamma12 = gux[:, 1:2] + guy[:, 0:1]
    lam, mu = plane_strain_lame(problem.E, problem.nu)
    lam_t = torch.as_tensor(lam, dtype=xy.dtype, device=xy.device)
    mu_t = torch.as_tensor(mu, dtype=xy.dtype, device=xy.device)
    tr = eps11 + eps22
    sigma11_const = 2.0 * mu_t * eps11 + lam_t * tr
    sigma22_const = 2.0 * mu_t * eps22 + lam_t * tr
    sigma12_const = mu_t * gamma12
    sigma_const = torch.cat([sigma11_const, sigma22_const, sigma12_const], dim=1)
    return {
        "xy": xy,
        "u": u,
        "sigma_hat": sigma_hat,
        "sigma_const": sigma_const,
        "sigma11": sigma_hat[:, 0:1],
        "sigma22": sigma_hat[:, 1:2],
        "sigma12": sigma_hat[:, 2:3],
    }


def traction_from_fields(f: dict[str, torch.Tensor], normal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nx = normal[:, 0:1]
    ny = normal[:, 1:2]
    tx = f["sigma11"] * nx + f["sigma12"] * ny
    ty = f["sigma12"] * nx + f["sigma22"] * ny
    return tx, ty


def compute_losses(
    model: MixedElasticityNet,
    raw_theta: torch.Tensor,
    problem: ProblemConfig,
    base_pde: torch.Tensor,
    phi_hole: torch.Tensor,
    outer: dict[str, torch.Tensor],
    obs_xy: torch.Tensor,
    obs_u_train: torch.Tensor,
    scales: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    theta = theta_from_raw(raw_theta)
    xy_pde = domain_points_from_base(theta, base_pde, problem)
    f_pde = fields(model, xy_pde, problem)
    gs11 = grad(f_pde["sigma11"], f_pde["xy"])
    gs12 = grad(f_pde["sigma12"], f_pde["xy"])
    gs22 = grad(f_pde["sigma22"], f_pde["xy"])
    rx = gs11[:, 0:1] + gs12[:, 1:2]
    ry = gs12[:, 0:1] + gs22[:, 1:2]
    eq_raw = torch.mean(rx**2 + ry**2)
    const_raw = torch.mean(torch.sum((f_pde["sigma_hat"] - f_pde["sigma_const"]) ** 2, dim=1, keepdim=True))

    u_left, _ = model(outer["left"])
    left_raw = torch.mean(torch.sum(u_left**2, dim=1, keepdim=True))

    f_right = fields(model, outer["right"], problem)
    txr, tyr = traction_from_fields(f_right, outer["right_normal"])
    right_raw = torch.mean((txr - problem.P0_train) ** 2 + tyr**2)

    f_top = fields(model, outer["top"], problem)
    f_bottom = fields(model, outer["bottom"], problem)
    txt, tyt = traction_from_fields(f_top, outer["top_normal"])
    txb, tyb = traction_from_fields(f_bottom, outer["bottom_normal"])
    outer_free_raw = torch.mean(txt**2 + tyt**2) + torch.mean(txb**2 + tyb**2)

    xy_hole, n_hole = ellipse_boundary(theta, phi_hole)
    f_hole = fields(model, xy_hole, problem)
    txh, tyh = traction_from_fields(f_hole, n_hole)
    hole_raw = torch.mean(txh**2 + tyh**2)

    pred_obs, _ = model(obs_xy)
    data_raw = torch.mean(torch.sum((pred_obs - obs_u_train) ** 2, dim=1, keepdim=True))

    stress_scale = max(scales["stress"], 1.0e-12)
    u_scale = max(scales["u"], 1.0e-12)
    eq = eq_raw / stress_scale**2
    const = const_raw / stress_scale**2
    left = left_raw / u_scale**2
    right = right_raw / stress_scale**2
    outer_free = outer_free_raw / stress_scale**2
    hole = hole_raw / stress_scale**2
    data = data_raw / u_scale**2
    total = eq + const + left + right + outer_free + hole + data
    info = {
        "total_loss": total,
        "loss_equilibrium": eq,
        "loss_constitutive": const,
        "loss_left_dirichlet": left,
        "loss_right_traction": right,
        "loss_outer_free_traction": outer_free,
        "loss_inner_hole_traction": hole,
        "loss_data": data,
        "equilibrium_rms": torch.sqrt(eq_raw),
        "constitutive_rms": torch.sqrt(const_raw),
        "outer_traction_rms": torch.sqrt(right_raw + outer_free_raw),
        "inner_hole_traction_rms": torch.sqrt(hole_raw),
        "data_rmse_train": torch.sqrt(data_raw),
    }
    return total, info


def tensor_info(info: dict[str, torch.Tensor]) -> dict[str, float]:
    return {k: float(v.detach().cpu()) for k, v in info.items()}


def component_gradient_audit(
    model: MixedElasticityNet,
    raw_theta: torch.Tensor,
    problem: ProblemConfig,
    base_pde: torch.Tensor,
    phi_hole: torch.Tensor,
    outer: dict[str, torch.Tensor],
    obs_xy: torch.Tensor,
    obs_u_train: torch.Tensor,
    scales: dict[str, float],
    stage: str,
    step: int,
) -> list[dict[str, float | str | int]]:
    rows = []
    component_names = [
        "loss_equilibrium",
        "loss_constitutive",
        "loss_inner_hole_traction",
        "loss_data",
        "total_loss",
    ]
    theta = theta_from_raw(raw_theta)
    td = theta_dict(theta)
    for name in component_names:
        _, info = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
        value = info[name]
        grad_raw = torch.autograd.grad(value, raw_theta, retain_graph=False, allow_unused=True)[0]
        if grad_raw is None:
            grad_np = np.zeros(5)
            norm = 0.0
        else:
            grad_np = grad_raw.detach().cpu().numpy().astype(float)
            norm = float(np.linalg.norm(grad_np))
        rows.append(
            {
                "stage": stage,
                "step": step,
                "component": name,
                "value": float(value.detach().cpu()),
                "raw_grad_norm": norm,
                "grad_Xc1_raw": grad_np[0],
                "grad_Xc2_raw": grad_np[1],
                "grad_A_raw": grad_np[2],
                "grad_B_raw": grad_np[3],
                "grad_Gamma_raw": grad_np[4],
                **td,
            }
        )
    return rows


def predict(model: MixedElasticityNet, xy: np.ndarray, device: torch.device, dtype: torch.dtype, batch: int = 32768) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(xy), batch):
            inp = torch.tensor(xy[i : i + batch], dtype=dtype, device=device)
            u, _ = model(inp)
            chunks.append(u.detach().cpu().numpy())
    return np.vstack(chunks) if chunks else np.empty((0, 2))


def relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    denom = float(np.sqrt(np.sum(true**2)))
    return float(np.sqrt(np.sum((pred - true) ** 2)) / max(denom, 1.0e-18))


def rmse_u(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - true) ** 2, axis=1)))) if len(pred) else float("nan")


def compute_physical_displacement_metrics(
    model: MixedElasticityNet,
    fem_full: pd.DataFrame,
    meas: pd.DataFrame,
    problem: ProblemConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    obs_pred_train = predict(model, meas[["x", "y"]].to_numpy(float), device, dtype)
    full_pred_train = predict(model, fem_full[["x", "y"]].to_numpy(float), device, dtype)
    obs_pred_physical = obs_pred_train / problem.load_scale
    full_pred_physical = full_pred_train / problem.load_scale
    obs_true_physical = meas[["ux", "uy"]].to_numpy(float)
    full_true_physical = fem_full[["ux", "uy"]].to_numpy(float)
    return {
        "boundary_rmse": rmse_u(obs_pred_physical, obs_true_physical),
        "fullfield_rmse": rmse_u(full_pred_physical, full_true_physical),
        "boundary_relative_l2": relative_l2(obs_pred_physical, obs_true_physical),
        "fullfield_relative_l2": relative_l2(full_pred_physical, full_true_physical),
    }


def train(args: argparse.Namespace) -> Path:
    args = apply_quick_args(args)
    dtype = dtype_from_arg(args.dtype)
    torch.set_default_dtype(dtype)
    set_seed(args.seed)
    device = device_from_arg(args.device)
    problem = ProblemConfig(load_scale=float(args.load_scale))
    run_name = args.run_name or time.strftime("case0_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_name
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    save_json(
        run_dir / "config.json",
        {
            "args": vars(args),
            "problem": asdict(problem),
            "theta_true": THETA_TRUE,
            "theta_init": initial_theta_dict(args),
            "load_scaling_rule": "FEM physical displacement is multiplied by load_scale for training; PINN predictions are divided by load_scale for final metrics.",
        },
    )

    print("Generating FEM reference at physical load scale...")
    fem_full, meas, fem_meta = solve_fem_reference(problem, args.fem_nx, args.fem_ny)
    fem_full["ux_train"] = fem_full["ux"] * problem.load_scale
    fem_full["uy_train"] = fem_full["uy"] * problem.load_scale
    meas["ux_train"] = meas["ux"] * problem.load_scale
    meas["uy_train"] = meas["uy"] * problem.load_scale
    fem_full.to_csv(run_dir / "fem_reference.csv", index=False)
    meas.to_csv(run_dir / "measurement_points.csv", index=False)
    save_json(run_dir / "fem_metadata.json", fem_meta)

    obs_u_train_np = meas[["ux_train", "uy_train"]].to_numpy(float)
    u_scale = max(rmse_u(obs_u_train_np, np.zeros_like(obs_u_train_np)), 1.0e-6)
    scales = {"u": u_scale, "stress": abs(problem.P0_train)}
    model = MixedElasticityNet(args.hidden_dim, args.num_layers, u_scale=u_scale, stress_scale=abs(problem.P0_train)).to(device=device, dtype=dtype)
    raw_theta = init_raw_theta(args, device, dtype)
    raw_theta = nn.Parameter(raw_theta)

    base_pde = sample_sobol(args.n_pde, 2, args.seed + 1, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, args.n_hole + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = fixed_outer_points(problem, args.n_outer, device, dtype)
    obs_xy = torch.tensor(meas[["x", "y"]].to_numpy(float), dtype=dtype, device=device)
    obs_u_train = torch.tensor(obs_u_train_np, dtype=dtype, device=device)

    history = []
    theta_history = []
    audit_rows = []
    best_loss = float("inf")

    def record(stage: str, step: int, info: dict[str, torch.Tensor]) -> None:
        theta = theta_from_raw(raw_theta)
        td = theta_dict(theta)
        err = theta_error(theta)
        row = {"stage": stage, "step": step, **td, **err, **tensor_info(info)}
        history.append(row)
        theta_history.append({k: row[k] for k in ["stage", "step", "Xc1", "Xc2", "A", "B", "Gamma_deg", *err.keys(), "loss_data", "total_loss"]})
        pd.DataFrame(history).to_csv(run_dir / "loss_history_live.csv", index=False)
        pd.DataFrame(theta_history).to_csv(run_dir / "theta_history_live.csv", index=False)

    print(f"Device: {device}; dtype: {dtype}; load_scale={problem.load_scale}; P0_train={problem.P0_train}", flush=True)
    raw_theta.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr_net)
    start = time.perf_counter()
    for it in range(1, args.pretrain_iters + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        if it == 1 or it % args.record_every == 0 or it == args.pretrain_iters:
            record("pretrain", it, info)
        if it == 1 or it % args.print_every == 0 or it == args.pretrain_iters:
            print(f"pretrain {it:7d} total={float(info['total_loss'].detach().cpu()):.3e} data={float(info['loss_data'].detach().cpu()):.3e}", flush=True)
    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": vars(args)}, run_dir / "pretrain_model.pt")
    pretrain_metrics = {
        **tensor_info(info),
        **theta_dict(theta_from_raw(raw_theta)),
        **compute_physical_displacement_metrics(model, fem_full, meas, problem, device, dtype),
    }
    save_json(run_dir / "pretrain_metrics.json", pretrain_metrics)
    print(
        "pretrain physical metrics | "
        f"boundary_rel={pretrain_metrics['boundary_relative_l2']:.3e} "
        f"fullfield_rel={pretrain_metrics['fullfield_relative_l2']:.3e}",
        flush=True,
    )
    with torch.enable_grad():
        raw_theta.requires_grad_(True)
        audit_rows += component_gradient_audit(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales, "post_pretrain", args.pretrain_iters)

    if args.stop_after_pretrain:
        pd.DataFrame(history).to_csv(run_dir / "loss_history.csv", index=False)
        pd.DataFrame(theta_history).to_csv(run_dir / "theta_history.csv", index=False)
        pd.DataFrame(audit_rows).to_csv(run_dir / "gradient_audit.csv", index=False)
        plot_training_histories(pd.DataFrame(history), pd.DataFrame(theta_history), fig_dir)
        plot_hole_traction(model, raw_theta, problem, device, dtype, fig_dir)
        metrics = evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, run_dir, fig_dir, time.perf_counter() - start)
        save_json(run_dir / "final_metrics.json", metrics)
        write_report(run_dir / "case0_report.md", args, problem, metrics, fem_meta, pretrain_metrics)
        return run_dir

    opt = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": args.lr_net},
            {"params": [raw_theta], "lr": args.lr_theta},
        ]
    )
    for it in range(1, args.inverse_iters + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [raw_theta], 100.0)
        opt.step()
        total_value = float(info["total_loss"].detach().cpu())
        if total_value < best_loss:
            best_loss = total_value
            torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": vars(args)}, run_dir / "best_model.pt")
        if it == 1 or it % args.record_every == 0 or it == args.inverse_iters:
            record("inverse", it, info)
            audit_rows += component_gradient_audit(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales, "inverse", it)
        if it == 1 or it % args.print_every == 0 or it == args.inverse_iters:
            td = theta_dict(theta_from_raw(raw_theta))
            print(
                f"inverse {it:7d} total={total_value:.3e} data={float(info['loss_data'].detach().cpu()):.3e} "
                f"theta=({td['Xc1']:.4f},{td['Xc2']:.4f},{td['A']:.4f},{td['B']:.4f},{td['Gamma_deg']:.2f})",
                flush=True,
            )

    if args.use_lbfgs and args.lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(list(model.parameters()) + [raw_theta], lr=args.lbfgs_lr, max_iter=1, history_size=50, line_search_fn="strong_wolfe")
        for it in range(1, args.lbfgs_iters + 1):
            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                l, _ = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
                l.backward()
                return l
            lbfgs.step(closure)
            if it == 1 or it % args.record_every == 0 or it == args.lbfgs_iters:
                _, info = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
                record("lbfgs", it, info)

    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": vars(args)}, run_dir / "last_model.pt")
    pd.DataFrame(history).to_csv(run_dir / "loss_history.csv", index=False)
    pd.DataFrame(theta_history).to_csv(run_dir / "theta_history.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(run_dir / "gradient_audit.csv", index=False)
    plot_training_histories(pd.DataFrame(history), pd.DataFrame(theta_history), fig_dir)
    plot_hole_traction(model, raw_theta, problem, device, dtype, fig_dir)

    metrics = evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, run_dir, fig_dir, time.perf_counter() - start)
    save_json(run_dir / "final_metrics.json", metrics)
    write_report(run_dir / "case0_report.md", args, problem, metrics, fem_meta, pretrain_metrics)
    return run_dir


def evaluate_and_save(
    model: MixedElasticityNet,
    raw_theta: torch.Tensor,
    fem_full: pd.DataFrame,
    meas: pd.DataFrame,
    problem: ProblemConfig,
    device: torch.device,
    dtype: torch.dtype,
    run_dir: Path,
    fig_dir: Path,
    runtime: float,
) -> dict:
    obs_xy = meas[["x", "y"]].to_numpy(float)
    full_xy = fem_full[["x", "y"]].to_numpy(float)
    obs_pred_train = predict(model, obs_xy, device, dtype)
    full_pred_train = predict(model, full_xy, device, dtype)
    # Critical load-scaling rule: PINN is trained at scaled load, then brought
    # back to the original physical load before comparing with FEM reference.
    obs_pred_physical = obs_pred_train / problem.load_scale
    full_pred_physical = full_pred_train / problem.load_scale
    obs_true_physical = meas[["ux", "uy"]].to_numpy(float)
    full_true_physical = fem_full[["ux", "uy"]].to_numpy(float)
    boundary = meas[["x", "y", "boundary_id", "side", "ux", "uy", "ux_train", "uy_train"]].copy()
    boundary.rename(columns={"ux": "ux_fem_physical", "uy": "uy_fem_physical"}, inplace=True)
    boundary["ux_pinn_train"] = obs_pred_train[:, 0]
    boundary["uy_pinn_train"] = obs_pred_train[:, 1]
    boundary["ux_pinn_physical"] = obs_pred_physical[:, 0]
    boundary["uy_pinn_physical"] = obs_pred_physical[:, 1]
    boundary.to_csv(run_dir / "final_boundary_predictions.csv", index=False)
    full = fem_full[["x", "y", "boundary_id", "ux", "uy", "ux_train", "uy_train"]].copy()
    full.rename(columns={"ux": "ux_fem_physical", "uy": "uy_fem_physical"}, inplace=True)
    full["ux_pinn_train"] = full_pred_train[:, 0]
    full["uy_pinn_train"] = full_pred_train[:, 1]
    full["ux_pinn_physical"] = full_pred_physical[:, 0]
    full["uy_pinn_physical"] = full_pred_physical[:, 1]
    full["u_error_physical"] = np.sqrt((full["ux_pinn_physical"] - full["ux_fem_physical"]) ** 2 + (full["uy_pinn_physical"] - full["uy_fem_physical"]) ** 2)
    full.to_csv(run_dir / "final_fullfield_predictions.csv", index=False)
    theta = theta_from_raw(raw_theta)
    td = theta_dict(theta)
    err = theta_error(theta)
    metrics = {
        **td,
        **err,
        "boundary_rmse": rmse_u(obs_pred_physical, obs_true_physical),
        "fullfield_rmse": rmse_u(full_pred_physical, full_true_physical),
        "boundary_relative_l2": relative_l2(obs_pred_physical, obs_true_physical),
        "fullfield_relative_l2": relative_l2(full_pred_physical, full_true_physical),
        "runtime_seconds": runtime,
        "load_scale": problem.load_scale,
        "P0_physical": problem.P0,
        "P0_train": problem.P0_train,
    }
    plot_basic_figures(fig_dir, full, boundary, metrics)
    return metrics


def plot_basic_figures(fig_dir: Path, full: pd.DataFrame, boundary: pd.DataFrame, metrics: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    for col, title in [
        ("ux_pinn_physical", "PINN ux physical"),
        ("uy_pinn_physical", "PINN uy physical"),
        ("u_error_physical", "|u_PINN - u_FEM| physical"),
    ]:
        fig, ax = plt.subplots(figsize=(5.8, 5.0), constrained_layout=True)
        sc = ax.scatter(full["x"], full["y"], c=full[col], s=5.0, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title(title)
        fig.colorbar(sc, ax=ax)
        fig.savefig(fig_dir / f"{col}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)
    ax.scatter(boundary["ux_fem_physical"], boundary["ux_pinn_physical"], label="ux", s=18)
    ax.scatter(boundary["uy_fem_physical"], boundary["uy_pinn_physical"], label="uy", s=18)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("FEM physical displacement")
    ax.set_ylabel("PINN physical displacement")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.savefig(fig_dir / "fem_vs_pinn_deformed_shape.png", dpi=160)
    plt.close(fig)


def plot_training_histories(history: pd.DataFrame, theta_history: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not history.empty:
        fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
        for col in [
            "total_loss",
            "loss_equilibrium",
            "loss_constitutive",
            "loss_right_traction",
            "loss_inner_hole_traction",
            "loss_data",
        ]:
            if col in history:
                ax.plot(np.arange(len(history)), history[col], label=col)
        ax.set_yscale("log")
        ax.set_xlabel("record index")
        ax.set_ylabel("loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.savefig(fig_dir / "loss_curve.png", dpi=160)
        plt.close(fig)

    if not theta_history.empty:
        fig, axes = plt.subplots(3, 2, figsize=(9.0, 8.0), constrained_layout=True)
        axes = axes.ravel()
        cols = ["Xc1", "Xc2", "A", "B", "Gamma_deg"]
        true_vals = [THETA_TRUE["Xc1"], THETA_TRUE["Xc2"], THETA_TRUE["A"], THETA_TRUE["B"], THETA_TRUE["Gamma_deg"]]
        x = np.arange(len(theta_history))
        for ax, col, true_val in zip(axes, cols, true_vals):
            ax.plot(x, theta_history[col], label=col)
            ax.axhline(true_val, color="k", ls="--", lw=1.0, label="true")
            ax.set_title(col)
            ax.grid(True, alpha=0.25)
        axes[-1].axis("off")
        fig.savefig(fig_dir / "theta_history.png", dpi=160)
        plt.close(fig)


def plot_hole_traction(
    model: MixedElasticityNet,
    raw_theta: torch.Tensor,
    problem: ProblemConfig,
    device: torch.device,
    dtype: torch.dtype,
    fig_dir: Path,
) -> None:
    phi = 2.0 * math.pi * torch.linspace(0.0, 1.0, 361, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    theta = theta_from_raw(raw_theta)
    xy, normal = ellipse_boundary(theta, phi)
    f = fields(model, xy, problem)
    tx, ty = traction_from_fields(f, normal)
    mag = torch.sqrt(tx**2 + ty**2).detach().cpu().numpy().ravel()
    ph = phi.detach().cpu().numpy().ravel()
    pd.DataFrame({"phi": ph, "traction_magnitude_train_scale": mag}).to_csv(fig_dir.parent / "hole_traction_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    ax.plot(ph, mag)
    ax.set_xlabel("phi")
    ax.set_ylabel("|sigma n|, train load scale")
    ax.grid(True, alpha=0.25)
    fig.savefig(fig_dir / "hole_traction_distribution.png", dpi=160)
    plt.close(fig)


def write_report(path: Path, args: argparse.Namespace, problem: ProblemConfig, metrics: dict, fem_meta: dict, pretrain_metrics: dict) -> None:
    lines = [
        "# Zhang Case0 Linear Elastic Elliptic Void Report",
        "",
        "## Scope",
        "- Strong-form mixed PINN geometry identification for Zhang Case0-like elliptic void.",
        "- Default coordinate domain is `[-0.5, 0.5]^2`.",
        "- Default boundary protocol is left fixed, right horizontal traction, top/bottom free.",
        "- Constitutive model is plane strain linear elasticity.",
        "",
        "## Load Scaling",
        f"- FEM reference is generated and saved at physical load `P0={problem.P0}`.",
        f"- Training uses `P0_train=P0*load_scale={problem.P0_train}`.",
        "- Training displacement data use `u_meas_train = u_fem_physical * load_scale`.",
        "- PINN outputs represent the scaled-load displacement during training.",
        "- Final metrics divide PINN displacement by `load_scale` and compare against unscaled physical FEM displacement.",
        "",
        "## FEM Metadata",
        *[f"- {k}: `{v}`" for k, v in fem_meta.items()],
        "",
        "## Pretrain Physical-Scale Metrics",
        *[f"- {k}: `{v}`" for k, v in pretrain_metrics.items()],
        "",
        "## Final Metrics",
        *[f"- {k}: `{v}`" for k, v in metrics.items()],
        "",
        "## Notes",
        "- If the exact Zhang figure boundary protocol differs, rerun with a protocol-specific extension; this script records the adopted protocol in `config.json`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_dir = train(parse_args())
    print(f"Case0 run complete: {run_dir}")


if __name__ == "__main__":
    main()
