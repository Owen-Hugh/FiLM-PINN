from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = PROJECT_ROOT / "Case4_Defect_Final"
DATASET_DIR = PROJECT_ROOT / "test" / "FiLM_WideRange_HardAware_Hybrid" / "outputs" / "00_shared_dataset" / "hardaware_400theta"
RUN_DIR = FINAL_ROOT / "runs" / "mixed_hybrid_film_field_wide_hardaware_400theta"
OLD_CORE_SCRIPT = (
    PROJECT_ROOT
    / "Case4_Defect_Identification"
    / "Case0_Default_vs_FiLM_AlignedSchedule"
    / "scripts"
    / "source_original"
    / "run_case0_linear_elastic_elliptic_void_inverse.py"
)

THETA_COLUMNS = ["Xc1", "Xc2", "A", "B", "Gamma_deg"]
THETA_TRUE = np.array([0.05, 0.10, 0.35, 0.15, -30.0], dtype=float)
THETA_FEATURE_LOW = np.array([-0.20, -0.20, 0.18, 0.06, -75.0], dtype=float)
THETA_FEATURE_HIGH = np.array([0.20, 0.20, 0.42, 0.25, 75.0], dtype=float)
EPS = 1.0e-12


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = import_module(OLD_CORE_SCRIPT, "case4_old_core_for_consistent_sampler_training")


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


class MixedFiLMFieldNet(nn.Module):
    """Geometry-conditioned mixed FiLM field model matching the PINN output head."""

    def __init__(
        self,
        theta_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 5,
        u_scale: float = 1.0,
        stress_scale: float = 0.3,
        hard_left: bool = True,
    ):
        super().__init__()
        self.theta_dim = int(theta_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.u_scale = float(u_scale)
        self.stress_scale = float(stress_scale)
        self.hard_left = bool(hard_left)
        self.input_layer = nn.Linear(2, hidden_dim)
        self.hidden_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(max(0, num_layers - 1))])
        self.output_layer = nn.Linear(hidden_dim, 5)
        self.condition_net = nn.Sequential(
            nn.Linear(theta_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2 * num_layers * hidden_dim),
        )
        self.activation = nn.Tanh()

    def forward(self, xy: torch.Tensor, theta_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if theta_feat.dim() == 1:
            theta_feat = theta_feat.reshape(1, -1)
        if theta_feat.shape[0] == 1 and xy.shape[0] > 1:
            theta_feat = theta_feat.repeat(xy.shape[0], 1)
        film = self.condition_net(theta_feat).reshape(xy.shape[0], self.num_layers, 2, self.hidden_dim)
        h = self.input_layer(xy)
        h = self.activation((1.0 + film[:, 0, 0, :]) * h + film[:, 0, 1, :])
        for i, layer in enumerate(self.hidden_layers, start=1):
            h = layer(h)
            h = self.activation((1.0 + film[:, i, 0, :]) * h + film[:, i, 1, :])
        raw = self.output_layer(h)
        u = self.u_scale * raw[:, 0:2]
        if self.hard_left:
            u = (xy[:, 0:1] + 0.5) * u
        sigma = self.stress_scale * raw[:, 2:5]
        return u, sigma


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_dtype(name: str) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def theta_features(theta: torch.Tensor) -> torch.Tensor:
    if theta.dim() == 1:
        theta = theta.reshape(1, 5)
    low = torch.tensor(THETA_FEATURE_LOW, dtype=theta.dtype, device=theta.device)
    high = torch.tensor(THETA_FEATURE_HIGH, dtype=theta.dtype, device=theta.device)
    norm = 2.0 * (theta - low) / (high - low) - 1.0
    gamma = theta[:, 4:5] * math.pi / 180.0
    return torch.cat([norm[:, 0:4], torch.sin(gamma), torch.cos(gamma)], dim=1)


def plane_strain_lame(problem: ProblemConfig) -> tuple[float, float]:
    lam = problem.E * problem.nu / ((1.0 + problem.nu) * (1.0 - 2.0 * problem.nu))
    mu = problem.E / (2.0 * (1.0 + problem.nu))
    return lam, mu


def grad_scalar(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]


def fields(model: MixedFiLMFieldNet, xy: torch.Tensor, theta_feat: torch.Tensor, problem: ProblemConfig) -> dict[str, torch.Tensor]:
    # Keep the same convention as the integrated inverse refinement: do not
    # detach geometry-parameterized coordinates before taking x/y derivatives.
    xy_req = xy.clone()
    if not xy_req.requires_grad:
        xy_req.requires_grad_(True)
    u, sigma_hat = model(xy_req, theta_feat)
    u1 = u[:, 0:1]
    u2 = u[:, 1:2]
    g1 = grad_scalar(u1, xy_req)
    g2 = grad_scalar(u2, xy_req)
    exx = g1[:, 0:1]
    eyy = g2[:, 1:2]
    exy = 0.5 * (g1[:, 1:2] + g2[:, 0:1])
    lam, mu = plane_strain_lame(problem)
    trace = exx + eyy
    s11 = 2.0 * mu * exx + lam * trace
    s22 = 2.0 * mu * eyy + lam * trace
    s12 = 2.0 * mu * exy
    sigma_const = torch.cat([s11, s22, s12], dim=1)
    return {
        "xy": xy_req,
        "u": u,
        "sigma_hat": sigma_hat,
        "sigma_const": sigma_const,
        "sigma11": sigma_hat[:, 0:1],
        "sigma22": sigma_hat[:, 1:2],
        "sigma12": sigma_hat[:, 2:3],
    }


def traction(f: dict[str, torch.Tensor], normal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nx = normal[:, 0:1]
    ny = normal[:, 1:2]
    tx = f["sigma11"] * nx + f["sigma12"] * ny
    ty = f["sigma12"] * nx + f["sigma22"] * ny
    return tx, ty


def outside_ellipse_mask(xy: np.ndarray, theta: np.ndarray) -> np.ndarray:
    gamma = math.radians(float(theta[4]))
    dx = xy[:, 0] - theta[0]
    dy = xy[:, 1] - theta[1]
    c = math.cos(gamma)
    s = math.sin(gamma)
    xl = c * dx + s * dy
    yl = -s * dx + c * dy
    val = (xl / theta[2]) ** 2 + (yl / theta[3]) ** 2
    return val > 1.0


def sample_interior(theta: np.ndarray, n: int, device: torch.device, dtype: torch.dtype, rng: np.random.Generator) -> torch.Tensor:
    rows: list[np.ndarray] = []
    count = 0
    while count < n:
        cand = rng.uniform(-0.5, 0.5, size=(max(n * 2, 2048), 2))
        keep = cand[outside_ellipse_mask(cand, theta)]
        rows.append(keep)
        count += len(keep)
    arr = np.vstack(rows)[:n]
    return torch.tensor(arr, dtype=dtype, device=device)


def outer_points(n_each: int, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    t = torch.linspace(-0.5, 0.5, n_each, dtype=dtype, device=device).reshape(-1, 1)
    x = torch.linspace(-0.5, 0.5, n_each, dtype=dtype, device=device).reshape(-1, 1)
    return {
        "left": torch.cat([-0.5 * torch.ones_like(t), t], dim=1),
        "right": torch.cat([0.5 * torch.ones_like(t), t], dim=1),
        "bottom": torch.cat([x, -0.5 * torch.ones_like(x)], dim=1),
        "top": torch.cat([x, 0.5 * torch.ones_like(x)], dim=1),
        "left_normal": torch.tensor([[-1.0, 0.0]], dtype=dtype, device=device).repeat(n_each, 1),
        "right_normal": torch.tensor([[1.0, 0.0]], dtype=dtype, device=device).repeat(n_each, 1),
        "bottom_normal": torch.tensor([[0.0, -1.0]], dtype=dtype, device=device).repeat(n_each, 1),
        "top_normal": torch.tensor([[0.0, 1.0]], dtype=dtype, device=device).repeat(n_each, 1),
    }


def ellipse_boundary(theta_t: torch.Tensor, n: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    phi = 2.0 * math.pi * torch.linspace(0.0, 1.0, n + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    xc, yc, A, B, gamma_deg = [theta_t[i] for i in range(5)]
    gamma = gamma_deg * math.pi / 180.0
    c = torch.cos(gamma)
    s = torch.sin(gamma)
    cp = torch.cos(phi)
    sp = torch.sin(phi)
    xl = A * cp
    yl = B * sp
    x = xc + c * xl - s * yl
    y = yc + s * xl + c * yl
    nx_l = cp / A
    ny_l = sp / B
    nx = c * nx_l - s * ny_l
    ny = s * nx_l + c * ny_l
    normal = torch.cat([nx, ny], dim=1)
    normal = normal / torch.clamp(torch.linalg.norm(normal, dim=1, keepdim=True), min=EPS)
    return torch.cat([x, y], dim=1), normal


def theta_deg_to_core(theta_t: torch.Tensor) -> torch.Tensor:
    """Convert the dataset theta convention to the inverse-core convention.

    The dataset stores Gamma in degrees.  The integrated inverse core expects
    Gamma in radians and A/B as the same ellipse semi-axes.
    """
    if theta_t.dim() != 1:
        theta_t = theta_t.reshape(-1)
    gamma_rad = theta_t[4] * math.pi / 180.0
    return torch.stack([theta_t[0], theta_t[1], theta_t[2], theta_t[3], gamma_rad])


def material_domain_mask_np(xy: np.ndarray, theta: np.ndarray, tol: float = 1.0e-9) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    theta = np.asarray(theta, dtype=float)
    gamma = math.radians(float(theta[4]))
    dx = xy[:, 0] - theta[0]
    dy = xy[:, 1] - theta[1]
    c = math.cos(gamma)
    s = math.sin(gamma)
    xl = c * dx + s * dy
    yl = -s * dx + c * dy
    val = (xl / theta[2]) ** 2 + (yl / theta[3]) ** 2
    return val >= 1.0 - tol


def load_cache(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1.0e-18))


def rmse_vec(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - true) ** 2, axis=1))))


def predict_u(model: MixedFiLMFieldNet, theta: np.ndarray, xy: np.ndarray, device: torch.device, dtype: torch.dtype, batch: int = 65536) -> np.ndarray:
    model.eval()
    theta_t = torch.tensor(theta, dtype=dtype, device=device)
    tf = theta_features(theta_t)
    outs = []
    with torch.no_grad():
        for i in range(0, len(xy), batch):
            xy_t = torch.tensor(xy[i : i + batch], dtype=dtype, device=device)
            u, _ = model(xy_t, tf)
            outs.append(u.detach().cpu().numpy())
    return np.vstack(outs) if outs else np.empty((0, 2))


def compute_losses(
    model: MixedFiLMFieldNet,
    theta: np.ndarray,
    cache: dict[str, np.ndarray],
    data_idx: np.ndarray,
    base_pde: torch.Tensor,
    phi_hole: torch.Tensor,
    outer: dict[str, torch.Tensor],
    problem: ProblemConfig,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    u_scale: float,
    stress_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    theta_t_deg = torch.tensor(theta, dtype=dtype, device=device)
    theta_t_core = theta_deg_to_core(theta_t_deg)
    tf = theta_features(theta_t_deg)
    interior = core.domain_points_from_base(theta_t_core, base_pde, problem)
    hole_xy, hole_n = core.ellipse_boundary(theta_t_core, phi_hole)

    f_int = fields(model, interior, tf, problem)
    gs11 = grad_scalar(f_int["sigma11"], f_int["xy"])
    gs12 = grad_scalar(f_int["sigma12"], f_int["xy"])
    gs22 = grad_scalar(f_int["sigma22"], f_int["xy"])
    rx = gs11[:, 0:1] + gs12[:, 1:2]
    ry = gs12[:, 0:1] + gs22[:, 1:2]
    eq_raw = torch.mean(rx**2 + ry**2)
    cons_raw = torch.mean(torch.sum((f_int["sigma_hat"] - f_int["sigma_const"]) ** 2, dim=1, keepdim=True))

    u_left, _ = model(outer["left"], tf)
    left_raw = torch.mean(torch.sum(u_left**2, dim=1, keepdim=True))

    f_right = fields(model, outer["right"], tf, problem)
    txr, tyr = traction(f_right, outer["right_normal"])
    right_raw = torch.mean((txr - problem.P0_train) ** 2 + tyr**2)

    f_top = fields(model, outer["top"], tf, problem)
    f_bottom = fields(model, outer["bottom"], tf, problem)
    txt, tyt = traction(f_top, outer["top_normal"])
    txb, tyb = traction(f_bottom, outer["bottom_normal"])
    outer_free_raw = torch.mean(txt**2 + tyt**2) + torch.mean(txb**2 + tyb**2)

    f_hole = fields(model, hole_xy, tf, problem)
    txh, tyh = traction(f_hole, hole_n)
    hole_raw = torch.mean(txh**2 + tyh**2)

    data_xy = torch.tensor(cache["data_xy"][data_idx], dtype=dtype, device=device)
    data_u = torch.tensor(cache["data_u_train"][data_idx], dtype=dtype, device=device)
    pred_u, _ = model(data_xy, tf)
    data_raw = torch.mean(torch.sum((pred_u - data_u) ** 2, dim=1, keepdim=True))

    eq = eq_raw / max(stress_scale, EPS) ** 2
    cons = cons_raw / max(stress_scale, EPS) ** 2
    left = left_raw / max(u_scale, EPS) ** 2
    right = right_raw / max(stress_scale, EPS) ** 2
    outer_free = outer_free_raw / max(stress_scale, EPS) ** 2
    hole = hole_raw / max(stress_scale, EPS) ** 2
    data = data_raw / max(u_scale, EPS) ** 2
    physics = eq + cons + left + right + outer_free + hole
    total = args.w_data * data + args.w_physics * physics
    info = {
        "total_loss": total,
        "physics_loss": physics,
        "data_loss": data,
        "loss_equilibrium": eq,
        "loss_constitutive": cons,
        "loss_left_dirichlet": left,
        "loss_right_traction": right,
        "loss_outer_free_traction": outer_free,
        "loss_inner_hole_traction": hole,
        "equilibrium_rms_raw": torch.sqrt(eq_raw),
        "constitutive_rms_raw": torch.sqrt(cons_raw),
        "right_traction_rms_raw": torch.sqrt(right_raw),
        "hole_traction_rms_raw": torch.sqrt(hole_raw),
        "sampler_base_pde_mean_radius": torch.mean(torch.linalg.norm(interior - theta_t_core[0:2].reshape(1, 2), dim=1)),
    }
    return total, info


def full_data_loss(model: MixedFiLMFieldNet, theta: np.ndarray, cache: dict[str, np.ndarray], device: torch.device, dtype: torch.dtype, problem: ProblemConfig) -> dict[str, float]:
    pred_train = predict_u(model, theta, cache["data_xy"], device, dtype)
    pred_phys = pred_train / problem.load_scale
    true_phys = cache["data_u_phys"]
    return {
        "data_relative_l2": relative_l2(pred_phys, true_phys),
        "data_rmse": rmse_vec(pred_phys, true_phys),
    }


def fem_metrics(model: MixedFiLMFieldNet, theta: np.ndarray, cache: dict[str, np.ndarray], device: torch.device, dtype: torch.dtype, problem: ProblemConfig) -> dict[str, float]:
    pred_train = predict_u(model, theta, cache["full_xy"], device, dtype)
    pred_phys = pred_train / problem.load_scale
    true_phys = cache["full_u_phys"]
    sample_type = cache.get("sample_type", np.array([], dtype=str))
    data_xy = cache["data_xy"]
    data_pred = predict_u(model, theta, data_xy, device, dtype) / problem.load_scale
    data_true = cache["data_u_phys"]
    out = {
        "field_L2": relative_l2(pred_phys, true_phys),
        "RMSE": rmse_vec(pred_phys, true_phys),
        "MAE": float(np.mean(np.abs(pred_phys - true_phys))),
        "boundary_L2": float("nan"),
        "four_boundary_40pt_L2": relative_l2(predict_u(model, theta, cache["meas_xy"], device, dtype) / problem.load_scale, cache["meas_u_phys"]),
        "nearhole_L2": float("nan"),
        "interior_L2": float("nan"),
    }
    if len(sample_type) == len(data_xy):
        for label, key in [("outer_dense", "boundary_L2"), ("nearhole", "nearhole_L2"), ("interior", "interior_L2")]:
            mask = sample_type == label
            if np.any(mask):
                out[key] = relative_l2(data_pred[mask], data_true[mask])
    return out


def grad_norm(parameters) -> float:
    sq = 0.0
    for p in parameters:
        if p.grad is not None:
            sq += float(torch.sum(p.grad.detach() ** 2).cpu())
    return math.sqrt(sq)


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(DATASET_DIR / "dataset_manifest.csv")
    train = pd.read_csv(DATASET_DIR / "theta_train.csv")
    val = pd.read_csv(DATASET_DIR / "theta_val.csv")
    test = pd.read_csv(DATASET_DIR / "theta_test.csv")
    merged = pd.concat([train, val, test], ignore_index=True).merge(manifest[["theta_id", "cache_path"]], on="theta_id", how="left")
    return train, val, test, merged


def theta_np(row: pd.Series) -> np.ndarray:
    return row[THETA_COLUMNS].to_numpy(float)


def compute_u_scale(train_df: pd.DataFrame) -> float:
    vals = []
    manifest = pd.read_csv(DATASET_DIR / "dataset_manifest.csv")
    merged = train_df.merge(manifest[["theta_id", "cache_path"]], on="theta_id", how="left")
    for _, row in merged.iterrows():
        cache = load_cache(row["cache_path"])
        vals.append(cache["data_u_train"])
    arr = np.vstack(vals)
    return float(max(np.sqrt(np.mean(np.sum(arr**2, axis=1))), 1.0e-6))


def audit_data_cache_material_domain(theta_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows = []
    valid_by_id: dict[str, np.ndarray] = {}
    for _, row in theta_df.iterrows():
        theta = theta_np(row)
        cache = load_cache(row["cache_path"])
        xy = cache["data_xy"]
        valid = material_domain_mask_np(xy, theta, tol=1.0e-8)
        valid_idx = np.flatnonzero(valid)
        valid_by_id[str(row["theta_id"])] = valid_idx
        rows.append(
            {
                "theta_id": row["theta_id"],
                "split": row["split"],
                "n_data_xy": int(len(xy)),
                "n_valid_material": int(valid.sum()),
                "n_inside_or_near_hole": int((~valid).sum()),
                "valid_fraction": float(valid.mean()) if len(valid) else float("nan"),
            }
        )
    return pd.DataFrame(rows), valid_by_id


def save_checkpoint(model: MixedFiLMFieldNet, path: Path, config: dict, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config, "step": int(step)}, path)


def evaluate_checkpoint(model: MixedFiLMFieldNet, theta_df: pd.DataFrame, problem: ProblemConfig, device: torch.device, dtype: torch.dtype) -> pd.DataFrame:
    rows = []
    for _, row in theta_df.iterrows():
        theta = theta_np(row)
        cache = load_cache(row["cache_path"])
        rows.append(
            {
                "theta_id": row["theta_id"],
                "split": row["split"],
                **{c: float(theta[i]) for i, c in enumerate(THETA_COLUMNS)},
                **fem_metrics(model, theta, cache, device, dtype, problem),
                **full_data_loss(model, theta, cache, device, dtype, problem),
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    out = {}
    for col in ["field_L2", "boundary_L2", "four_boundary_40pt_L2", "nearhole_L2", "interior_L2", "RMSE", "MAE", "data_relative_l2"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(float)
            if len(vals):
                out[f"{prefix}{col}_mean"] = float(np.mean(vals))
                out[f"{prefix}{col}_median"] = float(np.median(vals))
                out[f"{prefix}{col}_p90"] = float(np.percentile(vals, 90))
                out[f"{prefix}{col}_max"] = float(np.max(vals))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float64")
    p.add_argument("--seed", type=int, default=20260702)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--record-every", type=int, default=100)
    p.add_argument("--theta-batch-size", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--lr", type=float, default=5.0e-4)
    p.add_argument("--n-interior", type=int, default=3000)
    p.add_argument("--n-outer", type=int, default=160)
    p.add_argument("--n-hole", type=int, default=160)
    p.add_argument("--n-data-batch", type=int, default=512)
    p.add_argument("--w-data", type=float, default=10.0)
    p.add_argument("--w-physics", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    dtype = torch_dtype(args.dtype)
    torch.set_default_dtype(dtype)
    device = device_from_arg(args.device)
    problem = core.ProblemConfig()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "checkpoints").mkdir(exist_ok=True)
    train_df, val_df, test_df, all_df = load_dataset()
    train_merged = all_df[all_df["split"] == "train"].reset_index(drop=True)
    val_merged = all_df[all_df["split"] == "val"].reset_index(drop=True)
    test_merged = all_df[all_df["split"] == "test"].reset_index(drop=True)
    cache_audit, valid_data_idx_by_id = audit_data_cache_material_domain(all_df)
    cache_audit.to_csv(RUN_DIR / "data_cache_material_domain_audit.csv", index=False)
    u_scale = compute_u_scale(train_df)
    stress_scale = abs(problem.P0_train)
    config = {
        "method": "mixed_hybrid_film_field_wide_hardaware",
        "description": "Wide-range hard-aware mixed-output FiLM field model. Output order is ux, uy, sigma_xx, sigma_yy, sigma_xy. Training uses FEM displacement labels plus mixed strong-form physics losses with the same radial sampler used by integrated inverse refinement.",
        "dataset": str(DATASET_DIR),
        "old_core_script": str(OLD_CORE_SCRIPT),
        "args": vars(args),
        "problem": asdict(problem),
        "u_scale": u_scale,
        "stress_scale": stress_scale,
        "uses_fem_displacement_labels": True,
        "stress_supervision": "physics/constitutive residual only; no FEM stress labels in cache",
        "output_order": ["ux", "uy", "sigma_xx", "sigma_yy", "sigma_xy"],
        "theta_feature_low": THETA_FEATURE_LOW.tolist(),
        "theta_feature_high": THETA_FEATURE_HIGH.tolist(),
        "wide_theta_range": {
            "Xc1": [-0.20, 0.20],
            "Xc2": [-0.20, 0.20],
            "A": [0.18, 0.42],
            "B": [0.06, 0.25],
            "Gamma_deg": [-75.0, 75.0],
        },
        "sampler": {
            "pde_residual": "core.domain_points_from_base(theta_core_rad, base_pde, problem)",
            "hole_boundary": "core.ellipse_boundary(theta_core_rad, phi_hole)",
            "outer_boundary": "core.fixed_outer_points(problem, n_outer, device, dtype)",
            "theta_feature_gamma_units": "dataset Gamma_deg for normalization; core Gamma_rad for geometry",
        },
        "data_cache_audit": {
            "n_theta_total": int(len(cache_audit)),
            "total_data_points": int(cache_audit["n_data_xy"].sum()),
            "total_inside_or_near_hole": int(cache_audit["n_inside_or_near_hole"].sum()),
            "min_valid_fraction": float(cache_audit["valid_fraction"].min()),
        },
    }
    save_json(RUN_DIR / "train_config.json", config)
    model = MixedFiLMFieldNet(hidden_dim=args.hidden_dim, num_layers=args.num_layers, u_scale=u_scale, stress_scale=stress_scale).to(device=device, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    cache_by_id = {str(row["theta_id"]): load_cache(row["cache_path"]) for _, row in train_merged.iterrows()}
    base_pde = core.sample_sobol(args.n_interior, 2, args.seed + 17, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, args.n_hole + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = core.fixed_outer_points(problem, args.n_outer, device, dtype)
    history = []
    val_rows = []
    best_step = None
    best_score = float("inf")
    start = time.perf_counter()
    print(f"Training mixed-output hybrid FiLM on {len(train_merged)} train theta, device={device}, dtype={dtype}", flush=True)

    for step in range(1, args.max_steps + 1):
        idxs = rng.choice(len(train_merged), size=args.theta_batch_size, replace=False)
        opt.zero_grad(set_to_none=True)
        total = None
        infos = []
        batch_ids = []
        for idx in idxs:
            row = train_merged.iloc[int(idx)]
            theta = theta_np(row)
            cache = cache_by_id[str(row["theta_id"])]
            valid_idx = valid_data_idx_by_id[str(row["theta_id"])]
            if len(valid_idx) == 0:
                raise RuntimeError(f"No valid material-domain data points for theta_id={row['theta_id']}")
            data_idx = rng.choice(valid_idx, size=min(args.n_data_batch, len(valid_idx)), replace=False)
            loss, info = compute_losses(model, theta, cache, data_idx, base_pde, phi_hole, outer, problem, args, device, dtype, u_scale, stress_scale)
            total = loss if total is None else total + loss
            infos.append(info)
            batch_ids.append(str(row["theta_id"]))
        assert total is not None
        total = total / args.theta_batch_size
        total.backward()
        gnorm = grad_norm(model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()

        if step == 1 or step % args.record_every == 0:
            row = {
                "step": step,
                "runtime_s": time.perf_counter() - start,
                "grad_norm": gnorm,
                "theta_batch_ids": ";".join(batch_ids),
            }
            for key in infos[0].keys():
                vals = [float(info[key].detach().cpu()) for info in infos]
                row[key] = float(np.mean(vals))
            history.append(row)
            pd.DataFrame(history).to_csv(RUN_DIR / "loss_history.csv", index=False)
            print(
                f"[{step:05d}] loss={row['total_loss']:.3e} data={row['data_loss']:.3e} "
                f"physics={row['physics_loss']:.3e} grad={gnorm:.3e}",
                flush=True,
            )

        if step == 1 or step % args.checkpoint_every == 0 or step == args.max_steps:
            ckpt_path = RUN_DIR / "checkpoints" / f"model_step{step:05d}.pt"
            save_checkpoint(model, ckpt_path, config, step)
            val_eval = evaluate_checkpoint(model, val_merged, problem, device, dtype)
            agg = {"step": step, "runtime_s": time.perf_counter() - start, **summarize(val_eval, "val_")}
            val_rows.append(agg)
            pd.DataFrame(val_rows).to_csv(RUN_DIR / "validation_history.csv", index=False)
            score = float(agg.get("val_data_relative_l2_mean", np.inf)) + 0.25 * float(agg.get("val_field_L2_mean", np.inf))
            if score < best_score:
                best_score = score
                best_step = step
                save_checkpoint(model, RUN_DIR / "best_mixed_film_model.pt", config, step)
            print(
                f"[validation {step:05d}] val_field={agg.get('val_field_L2_mean', float('nan')):.4e} "
                f"val_data={agg.get('val_data_relative_l2_mean', float('nan')):.4e} best={best_step}",
                flush=True,
            )

    best_model = MixedFiLMFieldNet(hidden_dim=args.hidden_dim, num_layers=args.num_layers, u_scale=u_scale, stress_scale=stress_scale).to(device=device, dtype=dtype)
    best_ckpt = torch.load(RUN_DIR / "best_mixed_film_model.pt", map_location=device)
    best_model.load_state_dict(best_ckpt["model_state_dict"])
    best_model.eval()
    eval_all = evaluate_checkpoint(best_model, all_df, problem, device, dtype)
    eval_all.to_csv(RUN_DIR / "per_case_metrics_best.csv", index=False)
    summary = {
        "best_step": int(best_step or args.max_steps),
        "best_score": float(best_score),
        "runtime_s": time.perf_counter() - start,
        **summarize(eval_all[eval_all["split"] == "train"], "train_"),
        **summarize(eval_all[eval_all["split"] == "val"], "val_"),
        **summarize(eval_all[eval_all["split"] == "test"], "test_"),
    }
    save_json(RUN_DIR / "test_metrics_summary.json", summary)
    plot_training()
    print("Mixed-output hybrid FiLM training complete:", RUN_DIR, flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def plot_training() -> None:
    hist_path = RUN_DIR / "loss_history.csv"
    val_path = RUN_DIR / "validation_history.csv"
    fig_dir = RUN_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)
    if hist_path.exists():
        hist = pd.read_csv(hist_path)
        fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
        for col in ["total_loss", "data_loss", "physics_loss", "loss_constitutive", "loss_equilibrium"]:
            if col in hist.columns:
                ax.plot(hist["step"], hist[col], label=col)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.savefig(fig_dir / "mixed_film_training_losses.png", dpi=220)
        fig.savefig(fig_dir / "mixed_film_training_losses.pdf")
        plt.close(fig)
    if val_path.exists():
        val = pd.read_csv(val_path)
        fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
        for col in ["val_field_L2_mean", "val_data_relative_l2_mean", "val_four_boundary_40pt_L2_mean"]:
            if col in val.columns:
                ax.plot(val["step"], val[col], marker="o", ms=3, label=col)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("relative L2")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.savefig(fig_dir / "mixed_film_validation_l2.png", dpi=220)
        fig.savefig(fig_dir / "mixed_film_validation_l2.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
