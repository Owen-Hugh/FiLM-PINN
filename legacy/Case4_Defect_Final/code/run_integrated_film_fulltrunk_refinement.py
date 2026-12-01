from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = PROJECT_ROOT / "Case4_Defect_Final"
OLD_CORE_SCRIPT = (
    PROJECT_ROOT
    / "Case4_Defect_Identification"
    / "Case0_Default_vs_FiLM_AlignedSchedule"
    / "scripts"
    / "source_original"
    / "run_case0_linear_elastic_elliptic_void_inverse.py"
)
MIXED_FILM_SCRIPT = FINAL_ROOT / "code" / "train_mixed_hybrid_film_field_wide_hardaware.py"
MIXED_FILM_CKPT = FINAL_ROOT / "runs" / "mixed_hybrid_film_field_wide_hardaware_400theta" / "best_mixed_film_model.pt"
CASE0_INVERSE_SUMMARY = (
    PROJECT_ROOT
    / "test"
    / "FiLM_Boundary40_InverseTheta"
    / "outputs"
    / "inverse_results"
    / "best_inverse_summary.csv"
)
RUN_ROOT = FINAL_ROOT / "runs" / "case0_leftfixed_final" / "integrated_film_fulltrunk_refinement"
REPORT_PATH = FINAL_ROOT / "reports" / "integrated_film_fulltrunk_refinement_report.md"

THETA_FALLBACK = {
    "Xc1": 0.046211,
    "Xc2": 0.100246,
    "A": 0.353814,
    "B": 0.153287,
    "Gamma_deg": -28.315147,
}


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = import_module(OLD_CORE_SCRIPT, "case4_old_core_for_integrated_film")
mixed_lib = import_module(MIXED_FILM_SCRIPT, "case4_mixed_film_lib_for_integrated_refine")
MixedFiLMFieldNet = mixed_lib.MixedFiLMFieldNet


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def dtype_from_arg(name: str) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_theta_init() -> tuple[dict[str, float], str]:
    if CASE0_INVERSE_SUMMARY.exists():
        df = pd.read_csv(CASE0_INVERSE_SUMMARY)
        df = df[df.get("model_name", "") == "local_100theta_hybrid_wdata10"] if "model_name" in df else df
        if "best_selection" in df:
            preferred = df[df["best_selection"].astype(str).str.contains("official", case=False, na=False)]
            if not preferred.empty:
                df = preferred
        if not df.empty:
            row = df.iloc[0]
            return (
                {
                    "Xc1": float(row["theta_final_Xc1"]),
                    "Xc2": float(row["theta_final_Xc2"]),
                    "A": float(row["theta_final_A"]),
                    "B": float(row["theta_final_B"]),
                    "Gamma_deg": float(row["theta_final_Gamma_deg"]),
                    "geometry_error_norm": float(row.get("geometry_error_norm", np.nan)),
                    "boundary_relative_L2_40pt": float(row.get("boundary_relative_L2_40pt", np.nan)),
                },
                str(CASE0_INVERSE_SUMMARY),
            )
    return ({**THETA_FALLBACK}, "fallback_literal_from_user_request")


def raw_from_theta_dict(theta: dict[str, float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    vals = [
        float(theta["Xc1"]),
        float(theta["Xc2"]),
        float(theta["A"]),
        float(theta["B"]),
        math.radians(float(theta["Gamma_deg"])),
    ]
    raws: list[float] = []
    for value, (low, high) in zip(vals, core.theta_bounds()):
        z = min(max((value - low) / (high - low), 1.0e-8), 1.0 - 1.0e-8)
        raws.append(math.log(z / (1.0 - z)))
    return torch.tensor(raws, device=device, dtype=dtype)


def theta_features_from_core_theta(theta: torch.Tensor) -> torch.Tensor:
    if theta.dim() == 1:
        theta = theta.reshape(1, 5)
    gamma_deg = theta[:, 4:5] * 180.0 / math.pi
    theta_deg = torch.cat([theta[:, 0:4], gamma_deg], dim=1)
    low = torch.tensor(mixed_lib.THETA_FEATURE_LOW, dtype=theta.dtype, device=theta.device)
    high = torch.tensor(mixed_lib.THETA_FEATURE_HIGH, dtype=theta.dtype, device=theta.device)
    norm = 2.0 * (theta_deg - low) / (high - low) - 1.0
    return torch.cat([norm[:, 0:4], torch.sin(theta[:, 4:5]), torch.cos(theta[:, 4:5])], dim=1)


def grad_scalar(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def film_fields(model: nn.Module, xy_in: torch.Tensor, theta_feat: torch.Tensor, problem) -> dict[str, torch.Tensor]:
    xy = xy_in.clone()
    if not xy.requires_grad:
        xy.requires_grad_(True)
    u, sigma_hat = model(xy, theta_feat)
    ux = u[:, 0:1]
    uy = u[:, 1:2]
    gux = grad_scalar(ux, xy)
    guy = grad_scalar(uy, xy)
    eps11 = gux[:, 0:1]
    eps22 = guy[:, 1:2]
    gamma12 = gux[:, 1:2] + guy[:, 0:1]
    lam, mu = core.plane_strain_lame(problem.E, problem.nu)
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


def weight_anchor_loss(model: nn.Module, anchor: dict[str, torch.Tensor] | None) -> torch.Tensor:
    if not anchor:
        first = next(model.parameters())
        return torch.zeros((), dtype=first.dtype, device=first.device)
    terms = []
    for name, p in model.named_parameters():
        if name in anchor and p.requires_grad:
            terms.append(torch.mean((p - anchor[name].to(device=p.device, dtype=p.dtype)) ** 2))
    if not terms:
        first = next(model.parameters())
        return torch.zeros((), dtype=first.dtype, device=first.device)
    return torch.stack(terms).mean()


def capture_trainable_noncondition_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().clone().cpu()
        for name, p in model.named_parameters()
        if not name.startswith("condition_net.")
    }


def theta_prior_loss(theta: torch.Tensor, theta_ref: torch.Tensor) -> torch.Tensor:
    scale = torch.tensor([0.50, 0.50, 0.34, 0.25, math.pi], dtype=theta.dtype, device=theta.device)
    return torch.mean(((theta - theta_ref) / scale) ** 2)


def compute_film_losses(
    model: nn.Module,
    raw_theta: torch.Tensor,
    problem,
    base_pde: torch.Tensor,
    phi_hole: torch.Tensor,
    outer: dict[str, torch.Tensor],
    obs_xy: torch.Tensor,
    obs_u_train: torch.Tensor,
    scales: dict[str, float],
    theta_ref: torch.Tensor | None = None,
    weight_anchor: dict[str, torch.Tensor] | None = None,
    theta_prior_weight: float = 0.0,
    weight_anchor_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    theta = core.theta_from_raw(raw_theta)
    theta_feat = theta_features_from_core_theta(theta)
    xy_pde = core.domain_points_from_base(theta, base_pde, problem)
    f_pde = film_fields(model, xy_pde, theta_feat, problem)
    gs11 = grad_scalar(f_pde["sigma11"], f_pde["xy"])
    gs12 = grad_scalar(f_pde["sigma12"], f_pde["xy"])
    gs22 = grad_scalar(f_pde["sigma22"], f_pde["xy"])
    rx = gs11[:, 0:1] + gs12[:, 1:2]
    ry = gs12[:, 0:1] + gs22[:, 1:2]
    eq_raw = torch.mean(rx**2 + ry**2)
    const_raw = torch.mean(torch.sum((f_pde["sigma_hat"] - f_pde["sigma_const"]) ** 2, dim=1, keepdim=True))

    u_left, _ = model(outer["left"], theta_feat)
    left_raw = torch.mean(torch.sum(u_left**2, dim=1, keepdim=True))

    f_right = film_fields(model, outer["right"], theta_feat, problem)
    txr, tyr = traction_from_fields(f_right, outer["right_normal"])
    right_raw = torch.mean((txr - problem.P0_train) ** 2 + tyr**2)

    f_top = film_fields(model, outer["top"], theta_feat, problem)
    f_bottom = film_fields(model, outer["bottom"], theta_feat, problem)
    txt, tyt = traction_from_fields(f_top, outer["top_normal"])
    txb, tyb = traction_from_fields(f_bottom, outer["bottom_normal"])
    outer_free_raw = torch.mean(txt**2 + tyt**2) + torch.mean(txb**2 + tyb**2)

    xy_hole, n_hole = core.ellipse_boundary(theta, phi_hole)
    f_hole = film_fields(model, xy_hole, theta_feat, problem)
    txh, tyh = traction_from_fields(f_hole, n_hole)
    hole_raw = torch.mean(txh**2 + tyh**2)

    pred_obs, _ = model(obs_xy, theta_feat)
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
    physics = eq + const + left + right + outer_free + hole
    base_total = physics + data

    theta_pen = theta_prior_loss(theta, theta_ref) if theta_ref is not None and theta_prior_weight > 0.0 else torch.zeros_like(base_total)
    weight_pen = weight_anchor_loss(model, weight_anchor) if weight_anchor is not None and weight_anchor_weight > 0.0 else torch.zeros_like(base_total)
    total = base_total + float(theta_prior_weight) * theta_pen + float(weight_anchor_weight) * weight_pen

    info = {
        "total_loss": total,
        "base_total_loss": base_total,
        "loss_equilibrium": eq,
        "loss_constitutive": const,
        "loss_left_dirichlet": left,
        "loss_right_traction": right,
        "loss_outer_free_traction": outer_free,
        "loss_inner_hole_traction": hole,
        "loss_data": data,
        "loss_theta_prior": theta_pen,
        "loss_weight_anchor": weight_pen,
        "equilibrium_rms": torch.sqrt(eq_raw),
        "constitutive_rms": torch.sqrt(const_raw),
        "outer_traction_rms": torch.sqrt(right_raw + outer_free_raw),
        "inner_hole_traction_rms": torch.sqrt(hole_raw),
        "data_rmse_train": torch.sqrt(data_raw),
    }
    return total, info


def tensor_info(info: dict[str, torch.Tensor]) -> dict[str, float]:
    return {k: float(v.detach().cpu()) for k, v in info.items()}


def angle_error_180(a: float, b: float) -> float:
    return float(abs((a - b + 90.0) % 180.0 - 90.0))


def canonical_geometry_errors(theta_dict: dict[str, float]) -> dict[str, float | bool]:
    theta_true = np.array(
        [core.THETA_TRUE["Xc1"], core.THETA_TRUE["Xc2"], core.THETA_TRUE["A"], core.THETA_TRUE["B"], core.THETA_TRUE["Gamma_deg"]],
        dtype=float,
    )
    theta_pred = np.array([theta_dict["Xc1"], theta_dict["Xc2"], theta_dict["A"], theta_dict["B"], theta_dict["Gamma_deg"]], dtype=float)
    candidates = [
        theta_pred.copy(),
        np.array([theta_pred[0], theta_pred[1], theta_pred[3], theta_pred[2], theta_pred[4] + 90.0], dtype=float),
    ]
    center_scale = math.sqrt(0.50**2 + 0.50**2)
    shape_scale = math.sqrt(0.34**2 + 0.25**2)
    angle_scale = 180.0
    best = None
    for i, cand in enumerate(candidates):
        center_error = float(np.linalg.norm(cand[:2] - theta_true[:2]))
        shape_error = float(np.linalg.norm(cand[2:4] - theta_true[2:4]))
        angle_error = angle_error_180(float(cand[4]), float(theta_true[4]))
        norm = math.sqrt((center_error / center_scale) ** 2 + (shape_error / shape_scale) ** 2 + (angle_error / angle_scale) ** 2)
        row = {
            "center_error": center_error,
            "shape_error": shape_error,
            "angle_error_deg": angle_error,
            "geometry_error_norm": float(norm),
            "used_axis_swap": bool(i == 1),
            "canonical_Xc1": float(cand[0]),
            "canonical_Xc2": float(cand[1]),
            "canonical_A": float(cand[2]),
            "canonical_B": float(cand[3]),
            "canonical_Gamma_deg": float(((cand[4] + 90.0) % 180.0) - 90.0),
        }
        if best is None or row["geometry_error_norm"] < best["geometry_error_norm"]:
            best = row
    return best


def predict_film_u(model: nn.Module, raw_theta: torch.Tensor, xy: np.ndarray, device: torch.device, dtype: torch.dtype, batch: int = 32768) -> np.ndarray:
    model.eval()
    theta = core.theta_from_raw(raw_theta).detach()
    theta_feat = theta_features_from_core_theta(theta)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(xy), batch):
            inp = torch.tensor(xy[i : i + batch], dtype=dtype, device=device)
            u, _ = model(inp, theta_feat)
            chunks.append(u.detach().cpu().numpy())
    return np.vstack(chunks) if chunks else np.empty((0, 2))


def compute_physical_metrics(model: nn.Module, raw_theta: torch.Tensor, fem_full: pd.DataFrame, meas: pd.DataFrame, problem, device: torch.device, dtype: torch.dtype) -> dict[str, float]:
    obs_xy = meas[["x", "y"]].to_numpy(float)
    full_xy = fem_full[["x", "y"]].to_numpy(float)
    obs_pred_train = predict_film_u(model, raw_theta, obs_xy, device, dtype)
    full_pred_train = predict_film_u(model, raw_theta, full_xy, device, dtype)
    obs_pred_physical = obs_pred_train / problem.load_scale
    full_pred_physical = full_pred_train / problem.load_scale
    obs_true_physical = meas[["ux", "uy"]].to_numpy(float)
    full_true_physical = fem_full[["ux", "uy"]].to_numpy(float)
    return {
        "boundary_rmse": core.rmse_u(obs_pred_physical, obs_true_physical),
        "fullfield_rmse": core.rmse_u(full_pred_physical, full_true_physical),
        "boundary_relative_l2": core.relative_l2(obs_pred_physical, obs_true_physical),
        "fullfield_relative_l2": core.relative_l2(full_pred_physical, full_true_physical),
    }


def evaluate_and_save(
    model: nn.Module,
    raw_theta: torch.Tensor,
    fem_full: pd.DataFrame,
    meas: pd.DataFrame,
    problem,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    runtime_s: float,
) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_xy = meas[["x", "y"]].to_numpy(float)
    full_xy = fem_full[["x", "y"]].to_numpy(float)
    obs_pred_train = predict_film_u(model, raw_theta, obs_xy, device, dtype)
    full_pred_train = predict_film_u(model, raw_theta, full_xy, device, dtype)
    obs_pred_physical = obs_pred_train / problem.load_scale
    full_pred_physical = full_pred_train / problem.load_scale
    obs_true_physical = meas[["ux", "uy"]].to_numpy(float)
    full_true_physical = fem_full[["ux", "uy"]].to_numpy(float)
    boundary = meas[["x", "y", "boundary_id", "side", "ux", "uy", "ux_train", "uy_train"]].copy()
    boundary.rename(columns={"ux": "ux_fem_physical", "uy": "uy_fem_physical"}, inplace=True)
    boundary["ux_film_train"] = obs_pred_train[:, 0]
    boundary["uy_film_train"] = obs_pred_train[:, 1]
    boundary["ux_film_physical"] = obs_pred_physical[:, 0]
    boundary["uy_film_physical"] = obs_pred_physical[:, 1]
    boundary.to_csv(out_dir / "boundary_predictions.csv", index=False)
    full = fem_full[["x", "y", "boundary_id", "ux", "uy", "ux_train", "uy_train"]].copy()
    full.rename(columns={"ux": "ux_fem_physical", "uy": "uy_fem_physical"}, inplace=True)
    full["ux_film_train"] = full_pred_train[:, 0]
    full["uy_film_train"] = full_pred_train[:, 1]
    full["ux_film_physical"] = full_pred_physical[:, 0]
    full["uy_film_physical"] = full_pred_physical[:, 1]
    full["u_error_physical"] = np.sqrt((full["ux_film_physical"] - full["ux_fem_physical"]) ** 2 + (full["uy_film_physical"] - full["uy_fem_physical"]) ** 2)
    full.to_csv(out_dir / "fullfield_predictions.csv", index=False)
    theta = core.theta_from_raw(raw_theta)
    td = core.theta_dict(theta)
    metrics = {
        **td,
        **core.theta_error(theta),
        **canonical_geometry_errors(td),
        "boundary_rmse": core.rmse_u(obs_pred_physical, obs_true_physical),
        "fullfield_rmse": core.rmse_u(full_pred_physical, full_true_physical),
        "boundary_relative_l2": core.relative_l2(obs_pred_physical, obs_true_physical),
        "fullfield_relative_l2": core.relative_l2(full_pred_physical, full_true_physical),
        "runtime_seconds": float(runtime_s),
        "load_scale": problem.load_scale,
        "P0_physical": problem.P0,
        "P0_train": problem.P0_train,
    }
    save_json(out_dir / "metrics.json", metrics)
    plot_basic_figures(out_dir / "figures", full, boundary, metrics)
    return metrics


def plot_basic_figures(fig_dir: Path, full: pd.DataFrame, boundary: pd.DataFrame, metrics: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    for col, title in [
        ("ux_film_physical", "FiLM ux physical"),
        ("uy_film_physical", "FiLM uy physical"),
        ("u_error_physical", "|u_FiLM - u_FEM| physical"),
    ]:
        fig, ax = plt.subplots(figsize=(5.8, 5.0), constrained_layout=True)
        sc = ax.scatter(full["x"], full["y"], c=full[col], s=5.0, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title(title)
        fig.colorbar(sc, ax=ax)
        fig.savefig(fig_dir / f"{col}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)
    ax.scatter(boundary["ux_fem_physical"], boundary["ux_film_physical"], label="ux", s=18)
    ax.scatter(boundary["uy_fem_physical"], boundary["uy_film_physical"], label="uy", s=18)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("FEM physical displacement")
    ax.set_ylabel("FiLM physical displacement")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.savefig(fig_dir / "boundary_fem_vs_film.png", dpi=160)
    plt.close(fig)


def record_row(stage: str, step: int, model: nn.Module, raw_theta: torch.Tensor, info: dict[str, torch.Tensor], runtime_s: float) -> dict:
    theta = core.theta_from_raw(raw_theta)
    td = core.theta_dict(theta)
    row = {"stage": stage, "step": int(step), **td, **core.theta_error(theta), **canonical_geometry_errors(td), **tensor_info(info), "runtime_s": runtime_s}
    return row


def set_trainable_mode(model: nn.Module, train_condition_last: bool = False) -> None:
    for name, p in model.named_parameters():
        if name.startswith("condition_net."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
    if train_condition_last:
        for p in model.condition_net[-1].parameters():
            p.requires_grad_(True)


def trainable_parameters(model: nn.Module, include_condition_last: bool = False) -> list[nn.Parameter]:
    set_trainable_mode(model, include_condition_last)
    return [p for p in model.parameters() if p.requires_grad]


def load_model(device: torch.device, dtype: torch.dtype) -> tuple[nn.Module, dict]:
    ckpt = torch.load(MIXED_FILM_CKPT, map_location="cpu")
    cfg = ckpt.get("config", {})
    u_scale = float(cfg.get("u_scale", 1.0))
    stress_scale = float(cfg.get("stress_scale", 0.3))
    args_cfg = cfg.get("args", {})
    model = MixedFiLMFieldNet(
        hidden_dim=int(args_cfg.get("hidden_dim", 64)),
        num_layers=int(args_cfg.get("num_layers", 5)),
        u_scale=u_scale,
        stress_scale=stress_scale,
        hard_left=True,
    ).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, cfg


def plot_histories(history: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if history.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    for col in [
        "total_loss",
        "base_total_loss",
        "loss_data",
        "loss_equilibrium",
        "loss_constitutive",
        "loss_inner_hole_traction",
        "loss_theta_prior",
        "loss_weight_anchor",
    ]:
        if col in history:
            ax.plot(history.index, history[col], label=col)
    ax.set_yscale("log")
    ax.set_xlabel("record index")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "loss_history.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(9.0, 8.0), constrained_layout=True)
    axes = axes.ravel()
    for ax, col, true_val in zip(
        axes,
        ["Xc1", "Xc2", "A", "B", "Gamma_deg", "geometry_error_norm"],
        [0.05, 0.10, 0.35, 0.15, -30.0, None],
    ):
        if col in history:
            ax.plot(history.index, history[col])
            if true_val is not None:
                ax.axhline(true_val, color="k", ls="--", lw=1)
            ax.set_title(col)
            ax.grid(True, alpha=0.25)
    fig.savefig(out_dir / "theta_history.png", dpi=180)
    plt.close(fig)


def write_report(config: dict, stage_metrics: dict[str, dict], comparison: pd.DataFrame) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Integrated FiLM Full-Trunk Refinement Report",
        "",
        "## Scope",
        "",
        "- This experiment keeps the inverse refinement inside `MixedFiLMFieldNet`.",
        "- No ordinary `MixedElasticityNet` student is created in this integrated run.",
        "- The loaded mixed-output FiLM checkpoint remains the starting field representation.",
        "- `theta` is used both as FiLM condition and as the geometry variable for PDE / hole-boundary points.",
        "- Full-field FEM is used only for evaluation, not for training loss.",
        "",
        "## Configuration",
        "",
        f"- Checkpoint: `{MIXED_FILM_CKPT}`",
        f"- Theta init source: `{config['theta_init_source']}`",
        f"- Stage A steps: `{config['args']['stage_a_steps']}`",
        f"- Stage B Adam steps: `{config['args']['stage_b_adam_steps']}`",
        f"- Stage B L-BFGS steps: `{config['args']['stage_b_lbfgs_steps']}`",
        f"- Stage C enabled: `{config['args']['run_stage_c']}`",
        f"- Condition net in Stage A/B: frozen.",
        f"- Coordinate trunk / output head in Stage A/B: trainable.",
        "",
        "## Stage Metrics",
        "",
        "| stage | geometry error | boundary L2 | full-field L2 | runtime s |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, m in stage_metrics.items():
        lines.append(
            f"| {stage} | {m.get('geometry_error_norm', float('nan')):.6f} | "
            f"{m.get('boundary_relative_l2', float('nan')):.6f} | {m.get('fullfield_relative_l2', float('nan')):.6f} | "
            f"{m.get('runtime_seconds', float('nan')):.2f} |"
        )
    comp_cols = ["method", "geometry_error_norm", "boundary_relative_l2", "fullfield_relative_l2", "runtime_seconds"]
    comp_lines = ["| " + " | ".join(comp_cols) + " |", "|" + "|".join(["---"] * len(comp_cols)) + "|"]
    for _, row in comparison[comp_cols].iterrows():
        comp_lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    f"{float(row['geometry_error_norm']):.6f}" if pd.notna(row["geometry_error_norm"]) else "nan",
                    f"{float(row['boundary_relative_l2']):.6f}" if pd.notna(row["boundary_relative_l2"]) else "nan",
                    f"{float(row['fullfield_relative_l2']):.6f}" if pd.notna(row["fullfield_relative_l2"]) else "nan",
                    f"{float(row['runtime_seconds']):.2f}" if pd.notna(row["runtime_seconds"]) else "nan",
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Baseline Comparison",
        "",
        *comp_lines,
        "",
        "## Interpretation",
        "",
        "- This run is the intended same-architecture FiLM refinement test: refinement stays in `MixedFiLMFieldNet`.",
        "- If geometry still drifts, the issue is not merely cross-network warm-start mismatch.",
        "- Remaining failure modes include sparse-boundary geometry identifiability, FiLM manifold mismatch near Case0, or excessive trunk freedom compensating for geometry error.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    dtype = dtype_from_arg(args.dtype)
    torch.set_default_dtype(dtype)
    set_seed(args.seed)
    device = device_from_arg(args.device)
    if args.overwrite and RUN_ROOT.exists():
        shutil.rmtree(RUN_ROOT)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    theta_init, theta_source = read_theta_init()
    problem = core.ProblemConfig(load_scale=float(args.load_scale))
    print("Generating Case0 FEM reference...", flush=True)
    fem_full, meas, fem_meta = core.solve_fem_reference(problem, args.fem_nx, args.fem_ny)
    fem_full["ux_train"] = fem_full["ux"] * problem.load_scale
    fem_full["uy_train"] = fem_full["uy"] * problem.load_scale
    meas["ux_train"] = meas["ux"] * problem.load_scale
    meas["uy_train"] = meas["uy"] * problem.load_scale
    fem_full.to_csv(RUN_ROOT / "fem_reference.csv", index=False)
    meas.to_csv(RUN_ROOT / "measurement_points.csv", index=False)
    save_json(RUN_ROOT / "fem_metadata.json", fem_meta)

    model, model_config = load_model(device, dtype)
    raw_theta = nn.Parameter(raw_from_theta_dict(theta_init, device, dtype))
    theta_ref = core.theta_from_raw(raw_theta.detach()).detach().clone()

    obs_u_train_np = meas[["ux_train", "uy_train"]].to_numpy(float)
    u_scale = max(core.rmse_u(obs_u_train_np, np.zeros_like(obs_u_train_np)), 1.0e-6)
    scales = {"u": u_scale, "stress": abs(problem.P0_train)}
    base_pde = core.sample_sobol(args.n_pde, 2, args.seed + 1, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, args.n_hole + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = core.fixed_outer_points(problem, args.n_outer, device, dtype)
    obs_xy = torch.tensor(meas[["x", "y"]].to_numpy(float), dtype=dtype, device=device)
    obs_u_train = torch.tensor(obs_u_train_np, dtype=dtype, device=device)

    config = {
        "method": "integrated_film_fulltrunk_refinement",
        "mixed_film_checkpoint": str(MIXED_FILM_CKPT),
        "mixed_film_config": model_config,
        "theta_init": theta_init,
        "theta_init_source": theta_source,
        "theta_true": core.THETA_TRUE,
        "problem": asdict(problem),
        "args": vars(args),
        "scales": scales,
        "load_scaling_rule": "FEM physical displacement is multiplied by load_scale for training; FiLM predictions are divided by load_scale for final metrics.",
        "architecture_rule": "No ordinary MixedElasticityNet is created; refinement stays in MixedFiLMFieldNet.",
    }
    save_json(RUN_ROOT / "config.json", config)

    history: list[dict] = []
    stage_metrics: dict[str, dict] = {}
    start_time = time.perf_counter()

    print(f"Device={device}; dtype={dtype}; theta_init={theta_init}", flush=True)
    set_trainable_mode(model, train_condition_last=False)
    raw_theta.requires_grad_(False)
    opt = torch.optim.Adam(trainable_parameters(model), lr=args.stage_a_lr)
    stage_a_dir = RUN_ROOT / "stageA_field_adapt"
    stage_a_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.stage_a_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = compute_film_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model), args.grad_clip)
        opt.step()
        if step == 1 or step % args.record_every == 0 or step == args.stage_a_steps:
            row = record_row("stageA_field_adapt", step, model, raw_theta, info, time.perf_counter() - start_time)
            history.append(row)
            pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
            print(
                f"A {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} "
                f"geom={row['geometry_error_norm']:.5f}",
                flush=True,
            )
    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": config}, stage_a_dir / "stageA_model.pt")
    _, info_a = compute_film_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
    metrics_a = {**evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, stage_a_dir, time.perf_counter() - start_time), **tensor_info(info_a)}
    save_json(stage_a_dir / "final_metrics.json", metrics_a)
    stage_metrics["stageA_field_adapt"] = metrics_a

    anchor_after_a = capture_trainable_noncondition_params(model)
    raw_theta.requires_grad_(True)
    set_trainable_mode(model, train_condition_last=False)
    opt = torch.optim.Adam(
        [
            {"params": trainable_parameters(model), "lr": args.stage_b_lr_net},
            {"params": [raw_theta], "lr": args.stage_b_lr_theta},
        ]
    )
    stage_b_dir = RUN_ROOT / "stageB_inverse_refine"
    stage_b_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.stage_b_adam_steps + 1):
        frac = step / max(args.stage_b_adam_steps, 1)
        theta_w = args.theta_prior_weight * max(args.theta_prior_min_factor, 1.0 - frac)
        weight_w = args.weight_anchor_weight * max(args.weight_anchor_min_factor, 1.0 - frac)
        opt.zero_grad(set_to_none=True)
        loss, info = compute_film_losses(
            model,
            raw_theta,
            problem,
            base_pde,
            phi_hole,
            outer,
            obs_xy,
            obs_u_train,
            scales,
            theta_ref=theta_ref,
            weight_anchor=anchor_after_a,
            theta_prior_weight=theta_w,
            weight_anchor_weight=weight_w,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model) + [raw_theta], args.grad_clip)
        opt.step()
        if step == 1 or step % args.record_every == 0 or step == args.stage_b_adam_steps:
            row = record_row("stageB_adam", step, model, raw_theta, info, time.perf_counter() - start_time)
            row["theta_prior_weight"] = theta_w
            row["weight_anchor_weight"] = weight_w
            history.append(row)
            pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
            print(
                f"B-adam {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} "
                f"geom={row['geometry_error_norm']:.5f}",
                flush=True,
            )

    if args.stage_b_lbfgs_steps > 0:
        lbfgs_params = trainable_parameters(model) + [raw_theta]
        lbfgs = torch.optim.LBFGS(lbfgs_params, lr=args.lbfgs_lr, max_iter=1, history_size=50, line_search_fn="strong_wolfe")
        for step in range(1, args.stage_b_lbfgs_steps + 1):
            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                l, _ = compute_film_losses(
                    model,
                    raw_theta,
                    problem,
                    base_pde,
                    phi_hole,
                    outer,
                    obs_xy,
                    obs_u_train,
                    scales,
                    theta_ref=theta_ref,
                    weight_anchor=anchor_after_a,
                    theta_prior_weight=args.lbfgs_theta_prior_weight,
                    weight_anchor_weight=args.lbfgs_weight_anchor_weight,
                )
                l.backward()
                return l

            lbfgs.step(closure)
            if step == 1 or step % args.record_every == 0 or step == args.stage_b_lbfgs_steps:
                _, info = compute_film_losses(
                    model,
                    raw_theta,
                    problem,
                    base_pde,
                    phi_hole,
                    outer,
                    obs_xy,
                    obs_u_train,
                    scales,
                    theta_ref=theta_ref,
                    weight_anchor=anchor_after_a,
                    theta_prior_weight=args.lbfgs_theta_prior_weight,
                    weight_anchor_weight=args.lbfgs_weight_anchor_weight,
                )
                row = record_row("stageB_lbfgs", step, model, raw_theta, info, time.perf_counter() - start_time)
                row["theta_prior_weight"] = args.lbfgs_theta_prior_weight
                row["weight_anchor_weight"] = args.lbfgs_weight_anchor_weight
                history.append(row)
                pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
                print(
                    f"B-lbfgs {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} "
                    f"geom={row['geometry_error_norm']:.5f}",
                    flush=True,
                )

    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": config}, stage_b_dir / "stageB_model.pt")
    _, info_b = compute_film_losses(
        model,
        raw_theta,
        problem,
        base_pde,
        phi_hole,
        outer,
        obs_xy,
        obs_u_train,
        scales,
        theta_ref=theta_ref,
        weight_anchor=anchor_after_a,
        theta_prior_weight=args.lbfgs_theta_prior_weight,
        weight_anchor_weight=args.lbfgs_weight_anchor_weight,
    )
    metrics_b = {**evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, stage_b_dir, time.perf_counter() - start_time), **tensor_info(info_b)}
    save_json(stage_b_dir / "final_metrics.json", metrics_b)
    stage_metrics["stageB_inverse_refine"] = metrics_b

    if args.run_stage_c:
        raw_theta.requires_grad_(True)
        set_trainable_mode(model, train_condition_last=True)
        anchor_c = capture_trainable_noncondition_params(model)
        opt = torch.optim.Adam(
            [
                {"params": trainable_parameters(model, include_condition_last=True), "lr": args.stage_c_lr_net},
                {"params": [raw_theta], "lr": args.stage_c_lr_theta},
            ]
        )
        stage_c_dir = RUN_ROOT / "stageC_small_film_adapter"
        stage_c_dir.mkdir(parents=True, exist_ok=True)
        for step in range(1, args.stage_c_steps + 1):
            opt.zero_grad(set_to_none=True)
            loss, info = compute_film_losses(
                model,
                raw_theta,
                problem,
                base_pde,
                phi_hole,
                outer,
                obs_xy,
                obs_u_train,
                scales,
                theta_ref=theta_ref,
                weight_anchor=anchor_c,
                theta_prior_weight=args.stage_c_theta_prior_weight,
                weight_anchor_weight=args.stage_c_weight_anchor_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters(model, include_condition_last=True) + [raw_theta], args.grad_clip)
            opt.step()
            if step == 1 or step % args.record_every == 0 or step == args.stage_c_steps:
                row = record_row("stageC_adapter", step, model, raw_theta, info, time.perf_counter() - start_time)
                history.append(row)
                pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
                print(f"C {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} geom={row['geometry_error_norm']:.5f}", flush=True)
        torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": config}, stage_c_dir / "stageC_model.pt")
        _, info_c = compute_film_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
        metrics_c = {**evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, stage_c_dir, time.perf_counter() - start_time), **tensor_info(info_c)}
        save_json(stage_c_dir / "final_metrics.json", metrics_c)
        stage_metrics["stageC_small_film_adapter"] = metrics_c

    history_df = pd.DataFrame(history)
    history_df.to_csv(RUN_ROOT / "loss_history.csv", index=False)
    plot_histories(history_df, RUN_ROOT / "figures")

    comparison = pd.DataFrame(
        [
            {
                "method": "default_pretrain20k_adam100k_lbfgs20k",
                "geometry_error_norm": 0.004510,
                "boundary_relative_l2": 0.001976,
                "fullfield_relative_l2": 0.001951,
                "runtime_seconds": 8079.25,
            },
            {
                "method": "film_init_pretrain20k_lbfgs20k",
                "geometry_error_norm": 0.006566,
                "boundary_relative_l2": 0.005618,
                "fullfield_relative_l2": 0.002476,
                "runtime_seconds": 3609.46,
            },
            {
                "method": "previous_hybrid_theta_fieldwarm_ordinary_mixed",
                "geometry_error_norm": 0.209852,
                "boundary_relative_l2": 0.023344,
                "fullfield_relative_l2": 0.039958,
                "runtime_seconds": 2434.84,
            },
            {
                "method": "previous_mixed_film_fieldwarm_ordinary_mixed",
                "geometry_error_norm": 0.204718,
                "boundary_relative_l2": 0.022324,
                "fullfield_relative_l2": 0.040892,
                "runtime_seconds": 2162.99,
            },
            *[
                {
                    "method": stage,
                    "geometry_error_norm": metrics.get("geometry_error_norm"),
                    "boundary_relative_l2": metrics.get("boundary_relative_l2"),
                    "fullfield_relative_l2": metrics.get("fullfield_relative_l2"),
                    "runtime_seconds": metrics.get("runtime_seconds"),
                }
                for stage, metrics in stage_metrics.items()
            ],
        ]
    )
    comparison.to_csv(RUN_ROOT / "comparison_summary.csv", index=False)
    save_json(RUN_ROOT / "stage_metrics.json", stage_metrics)
    write_report(config, stage_metrics, comparison)
    print(f"Integrated FiLM refinement complete: {RUN_ROOT}", flush=True)
    return RUN_ROOT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Same-architecture integrated MixedFiLMFieldNet Case0 inverse refinement.")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=20260702)
    p.add_argument("--load-scale", type=float, default=100.0)
    p.add_argument("--fem-nx", type=int, default=100)
    p.add_argument("--fem-ny", type=int, default=100)
    p.add_argument("--n-pde", type=int, default=3200)
    p.add_argument("--n-outer", type=int, default=160)
    p.add_argument("--n-hole", type=int, default=160)
    p.add_argument("--stage-a-steps", type=int, default=20000)
    p.add_argument("--stage-b-adam-steps", type=int, default=20000)
    p.add_argument("--stage-b-lbfgs-steps", type=int, default=10000)
    p.add_argument("--stage-a-lr", type=float, default=5.0e-4)
    p.add_argument("--stage-b-lr-net", type=float, default=2.0e-4)
    p.add_argument("--stage-b-lr-theta", type=float, default=5.0e-5)
    p.add_argument("--lbfgs-lr", type=float, default=0.5)
    p.add_argument("--theta-prior-weight", type=float, default=10.0)
    p.add_argument("--theta-prior-min-factor", type=float, default=0.2)
    p.add_argument("--weight-anchor-weight", type=float, default=1.0e3)
    p.add_argument("--weight-anchor-min-factor", type=float, default=0.2)
    p.add_argument("--lbfgs-theta-prior-weight", type=float, default=2.0)
    p.add_argument("--lbfgs-weight-anchor-weight", type=float, default=100.0)
    p.add_argument("--run-stage-c", action="store_true")
    p.add_argument("--stage-c-steps", type=int, default=5000)
    p.add_argument("--stage-c-lr-net", type=float, default=1.0e-4)
    p.add_argument("--stage-c-lr-theta", type=float, default=2.0e-5)
    p.add_argument("--stage-c-theta-prior-weight", type=float, default=2.0)
    p.add_argument("--stage-c-weight-anchor-weight", type=float, default=100.0)
    p.add_argument("--record-every", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=100.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.fem_nx = min(args.fem_nx, 40)
        args.fem_ny = min(args.fem_ny, 40)
        args.n_pde = min(args.n_pde, 512)
        args.n_outer = min(args.n_outer, 48)
        args.n_hole = min(args.n_hole, 64)
        args.stage_a_steps = min(args.stage_a_steps, 50)
        args.stage_b_adam_steps = min(args.stage_b_adam_steps, 50)
        args.stage_b_lbfgs_steps = min(args.stage_b_lbfgs_steps, 20)
        args.record_every = min(args.record_every, 10)
    return args


if __name__ == "__main__":
    run(parse_args())
