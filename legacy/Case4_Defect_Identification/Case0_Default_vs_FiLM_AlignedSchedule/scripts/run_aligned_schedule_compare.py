from __future__ import annotations

import argparse
import shutil
import json
import math
import sys
import time
from argparse import Namespace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


THIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = THIS_DIR.parent
SOURCE_DIR = THIS_DIR / "source_original"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import run_case0_linear_elastic_elliptic_void_inverse as core  # noqa: E402


THETA_TRUE = np.array([0.05, 0.10, 0.35, 0.15, -30.0], dtype=float)
THETA_DEFAULT = np.array([0.0, 0.0, 0.25, 0.25, 0.0], dtype=float)
THETA_FILM = np.array([0.046211, 0.100246, 0.353814, 0.153287, -28.315147], dtype=float)
METHOD_CONFIGS = {
    "default": {
        "method": "default_pretrain20k_adam100k_lbfgs20k",
        "theta": THETA_DEFAULT,
        "adam_inverse_iters": 100000,
        "color": "0.10",
    },
    "film": {
        "method": "film_init_pretrain20k_lbfgs20k",
        "theta": THETA_FILM,
        "adam_inverse_iters": 0,
        "color": "#d62728",
    },
    "film_trust": {
        "method": "film_init_pretrain20k_lbfgs20k_trust1e-2",
        "theta": THETA_FILM,
        "adam_inverse_iters": 0,
        "color": "#1f77b4",
        "trust_lambda": 1.0e-2,
    },
}
METHOD_COLORS = {
    "default_pretrain20k_adam100k_lbfgs20k": "0.10",
    "film_init_pretrain20k_lbfgs20k": "#d62728",
    "film_init_pretrain20k_lbfgs20k_trust1e-2": "#1f77b4",
}
METHOD_LABELS = {
    "default_pretrain20k_adam100k_lbfgs20k": "Default",
    "film_init_pretrain20k_lbfgs20k": "FiLM free",
    "film_init_pretrain20k_lbfgs20k_trust1e-2": "FiLM trust 1e-2",
}
METHOD_SHORT_LABELS = {
    "default_pretrain20k_adam100k_lbfgs20k": "Default",
    "film_init_pretrain20k_lbfgs20k": "FiLM free",
    "film_init_pretrain20k_lbfgs20k_trust1e-2": "FiLM trust",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aligned schedule comparison using original Zhang Case0 code.")
    parser.add_argument("--run-name", default="default_vs_film_aligned_schedule")
    parser.add_argument("--methods", default="default,film")
    parser.add_argument("--output-dir", default=None, help="Optional explicit output directory. Defaults to results/<run-name>.")
    parser.add_argument("--reuse-run", default=None, help="Optional existing run directory to reuse selected method folders from.")
    parser.add_argument("--reuse-methods", default="", help="Comma-separated method keys to copy from --reuse-run instead of retraining.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--pretrain-iters", type=int, default=20000)
    parser.add_argument("--adam-inverse-iters", type=int, default=100000)
    parser.add_argument("--lbfgs-iters", type=int, default=20000)
    parser.add_argument("--min-lbfgs-iters", type=int, default=10000)
    parser.add_argument("--quality-boundary-tol", type=float, default=0.005)
    parser.add_argument("--quality-physics-tol", type=float, default=0.01)
    parser.add_argument("--quality-patience", type=int, default=3)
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
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def apply_smoke(args: argparse.Namespace) -> argparse.Namespace:
    if not args.smoke:
        return args
    args.run_name = f"{args.run_name}_smoke"
    args.pretrain_iters = min(args.pretrain_iters, 20)
    args.adam_inverse_iters = min(args.adam_inverse_iters, 20)
    args.lbfgs_iters = min(args.lbfgs_iters, 6)
    args.min_lbfgs_iters = min(args.min_lbfgs_iters, 3)
    args.quality_patience = min(args.quality_patience, 2)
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


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_yamlish(path: Path, data: dict) -> None:
    def fmt(value, indent=0):
        pad = " " * indent
        if isinstance(value, dict):
            lines = []
            for k, v in value.items():
                if isinstance(v, dict):
                    lines.append(f"{pad}{k}:")
                    lines.append(fmt(v, indent + 2))
                else:
                    lines.append(f"{pad}{k}: {v}")
            return "\n".join(lines)
        return f"{pad}{value}"

    path.write_text(fmt(data) + "\n", encoding="utf-8")


def theta_to_dict(theta: np.ndarray) -> dict[str, float]:
    return {
        "Xc1": float(theta[0]),
        "Xc2": float(theta[1]),
        "A": float(theta[2]),
        "B": float(theta[3]),
        "Gamma_deg": float(theta[4]),
    }


def make_core_args(args: argparse.Namespace, method_cfg: dict) -> Namespace:
    theta = method_cfg["theta"]
    return Namespace(
        device=args.device,
        dtype=args.dtype,
        run_name=method_cfg["method"],
        load_scale=100.0,
        init_Xc1=float(theta[0]),
        init_Xc2=float(theta[1]),
        init_A=float(theta[2]),
        init_B=float(theta[3]),
        init_Gamma=float(theta[4]),
        pretrain_iters=int(args.pretrain_iters),
        inverse_iters=int(method_cfg["adam_inverse_iters"]),
        full_iters=1000000,
        use_lbfgs=True,
        lbfgs_iters=int(args.lbfgs_iters),
        hidden_dim=int(args.hidden_dim),
        num_layers=int(args.num_layers),
        lr_net=float(args.lr_net),
        lr_theta=float(args.lr_theta),
        lbfgs_lr=float(args.lbfgs_lr),
        n_pde=int(args.n_pde),
        n_outer=int(args.n_outer),
        n_hole=int(args.n_hole),
        n_meas_per_side=int(args.n_meas_per_side),
        fem_nx=int(args.fem_nx),
        fem_ny=int(args.fem_ny),
        seed=int(args.seed),
        record_every=int(args.record_every),
        print_every=int(args.print_every),
        stop_after_pretrain=False,
        quick=False,
    )


def angle_error_180(a: float, b: float) -> float:
    diff = abs((a - b + 90.0) % 180.0 - 90.0)
    return float(diff)


def canonical_geometry_errors(theta_pred: np.ndarray, theta_true: np.ndarray = THETA_TRUE) -> dict[str, float]:
    candidates = [
        theta_pred.copy(),
        np.array([theta_pred[0], theta_pred[1], theta_pred[3], theta_pred[2], theta_pred[4] + 90.0], dtype=float),
    ]
    center_scale = math.sqrt(0.50**2 + 0.50**2)
    shape_scale = math.sqrt(0.34**2 + 0.25**2)
    angle_scale = 180.0
    best: dict[str, float] | None = None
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
    assert best is not None
    return best


def total_physics_norm_from_info(info_vals: dict[str, float]) -> float:
    keys = [
        "loss_equilibrium",
        "loss_constitutive",
        "loss_left_dirichlet",
        "loss_right_traction",
        "loss_outer_free_traction",
        "loss_inner_hole_traction",
    ]
    return float(math.sqrt(max(0.0, sum(float(info_vals.get(k, 0.0)) for k in keys))))


def angle_delta_180(a: float, b: float) -> float:
    return float((a - b + 90.0) % 180.0 - 90.0)


def range_normalized_theta_mse(theta: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    scales = torch.tensor(
        [0.30, 0.30, 0.18, 0.14, math.radians(120.0)],
        dtype=theta.dtype,
        device=theta.device,
    )
    diff = theta - anchor
    diff_gamma = torch.remainder(diff[4] + math.pi / 2.0, math.pi) - math.pi / 2.0
    diff = torch.stack([diff[0], diff[1], diff[2], diff[3], diff_gamma])
    return torch.mean((diff / scales) ** 2)


def range_normalized_theta_mse_np(theta: np.ndarray, anchor: np.ndarray = THETA_FILM) -> float:
    scales = np.array([0.30, 0.30, 0.18, 0.14, 120.0], dtype=float)
    diff = np.array(
        [
            theta[0] - anchor[0],
            theta[1] - anchor[1],
            theta[2] - anchor[2],
            theta[3] - anchor[3],
            angle_delta_180(float(theta[4]), float(anchor[4])),
        ],
        dtype=float,
    )
    return float(np.mean((diff / scales) ** 2))


def current_boundary_l2(model, meas: pd.DataFrame, problem, device, dtype) -> float:
    pred_train = core.predict(model, meas[["x", "y"]].to_numpy(float), device, dtype)
    pred_physical = pred_train / problem.load_scale
    true = meas[["ux", "uy"]].to_numpy(float)
    return core.relative_l2(pred_physical, true)


def model_checkpoint(model, raw_theta, cfg_args) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "raw_theta": raw_theta.detach().cpu(),
        "config": vars(cfg_args),
    }


def run_method(args: argparse.Namespace, method_key: str, base_out: Path) -> dict:
    method_cfg = METHOD_CONFIGS[method_key].copy()
    if method_key == "default":
        method_cfg["adam_inverse_iters"] = int(args.adam_inverse_iters)
    cfg_args = make_core_args(args, method_cfg)
    dtype = core.dtype_from_arg(args.dtype)
    torch.set_default_dtype(dtype)
    device = core.device_from_arg(args.device)
    problem = core.ProblemConfig(load_scale=float(cfg_args.load_scale))
    run_dir = base_out / method_cfg["method"]
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    core.set_seed(cfg_args.seed)
    config_payload = {
        "method": method_cfg["method"],
        "source_core": str(SOURCE_DIR / "run_case0_linear_elastic_elliptic_void_inverse.py"),
        "args": vars(cfg_args),
        "problem": problem.__dict__,
        "theta_true": theta_to_dict(THETA_TRUE),
        "theta_init": theta_to_dict(method_cfg["theta"]),
        "quality_stop": {
            "min_lbfgs_iters": args.min_lbfgs_iters,
            "boundary_relative_l2": args.quality_boundary_tol,
            "total_physics_rms_norm": args.quality_physics_tol,
            "patience": args.quality_patience,
        },
        "trust_region": {
            "enabled": float(method_cfg.get("trust_lambda", 0.0)) > 0.0,
            "lambda": float(method_cfg.get("trust_lambda", 0.0)),
            "anchor_theta": theta_to_dict(THETA_FILM),
            "normalized_scales": {
                "Xc1": 0.30,
                "Xc2": 0.30,
                "A": 0.18,
                "B": 0.14,
                "Gamma_deg": 120.0,
            },
            "applied_stage": "lbfgs_only",
        },
        "measurement_protocol": "Original Zhang Case0 protocol: 10 measured displacement points per side, four outer sides, total 40 points.",
    }
    save_json(run_dir / "config.json", config_payload)
    write_yamlish(run_dir / "run_config.yaml", config_payload)

    print(f"\n=== {method_cfg['method']} ===", flush=True)
    print(f"Device: {device}; dtype: {dtype}; init={theta_to_dict(method_cfg['theta'])}", flush=True)
    fem_full, meas, fem_meta = core.solve_fem_reference(problem, cfg_args.fem_nx, cfg_args.fem_ny)
    fem_full["ux_train"] = fem_full["ux"] * problem.load_scale
    fem_full["uy_train"] = fem_full["uy"] * problem.load_scale
    meas["ux_train"] = meas["ux"] * problem.load_scale
    meas["uy_train"] = meas["uy"] * problem.load_scale
    fem_full.to_csv(run_dir / "fem_reference.csv", index=False)
    meas.to_csv(run_dir / "measurement_points.csv", index=False)
    save_json(run_dir / "fem_metadata.json", fem_meta)
    side_counts = meas["side"].value_counts().to_dict()
    print(f"measurement points: {len(meas)}; side_counts={side_counts}", flush=True)

    obs_u_train_np = meas[["ux_train", "uy_train"]].to_numpy(float)
    u_scale = max(core.rmse_u(obs_u_train_np, np.zeros_like(obs_u_train_np)), 1.0e-6)
    scales = {"u": u_scale, "stress": abs(problem.P0_train)}
    model = core.MixedElasticityNet(cfg_args.hidden_dim, cfg_args.num_layers, u_scale=u_scale, stress_scale=abs(problem.P0_train)).to(device=device, dtype=dtype)
    raw_theta = nn.Parameter(core.init_raw_theta(cfg_args, device, dtype))

    base_pde = core.sample_sobol(cfg_args.n_pde, 2, cfg_args.seed + 1, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, cfg_args.n_hole + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = core.fixed_outer_points(problem, cfg_args.n_outer, device, dtype)
    obs_xy = torch.tensor(meas[["x", "y"]].to_numpy(float), dtype=dtype, device=device)
    obs_u_train = torch.tensor(obs_u_train_np, dtype=dtype, device=device)
    trust_lambda = float(method_cfg.get("trust_lambda", 0.0))
    trust_anchor = torch.tensor(
        [THETA_FILM[0], THETA_FILM[1], THETA_FILM[2], THETA_FILM[3], math.radians(THETA_FILM[4])],
        dtype=dtype,
        device=device,
    )

    history: list[dict] = []
    theta_history: list[dict] = []
    audit_rows: list[dict] = []
    best_observable: dict | None = None
    best_geometry: dict | None = None
    quality_counter = 0
    quality_stop = {"reached": False, "stage": "", "stage_step": None, "global_step": None, "walltime": None}
    stage_runtime = {"pretrain_runtime_s": 0.0, "adam_runtime_s": 0.0, "lbfgs_runtime_s": 0.0}
    start_all = time.perf_counter()

    def record(stage: str, stage_step: int, global_step: int, info: dict[str, torch.Tensor], walltime: float) -> dict:
        nonlocal best_observable, best_geometry
        theta_t = core.theta_from_raw(raw_theta)
        td = core.theta_dict(theta_t)
        theta_np = np.array([td["Xc1"], td["Xc2"], td["A"], td["B"], td["Gamma_deg"]], dtype=float)
        geom = canonical_geometry_errors(theta_np)
        drift = canonical_geometry_errors(theta_np, THETA_FILM)
        vals = core.tensor_info(info)
        vals["total_physics_rms_norm"] = total_physics_norm_from_info(vals)
        vals["boundary_relative_l2"] = current_boundary_l2(model, meas, problem, device, dtype)
        vals["trust_loss"] = range_normalized_theta_mse_np(theta_np, THETA_FILM)
        vals["trust_penalty"] = trust_lambda * vals["trust_loss"]
        row = {
            "stage": stage,
            "stage_step": int(stage_step),
            "global_step": int(global_step),
            "step": int(global_step),
            "walltime_seconds": float(walltime),
            **td,
            **geom,
            "drift_from_film_init_norm": float(drift["geometry_error_norm"]),
            "drift_from_film_init_center": float(drift["center_error"]),
            "drift_from_film_init_shape": float(drift["shape_error"]),
            "drift_from_film_init_angle_deg": float(drift["angle_error_deg"]),
            **vals,
        }
        history.append(row)
        theta_history.append(
            {
                k: row[k]
                for k in [
                    "stage",
                    "stage_step",
                    "global_step",
                    "step",
                    "walltime_seconds",
                    "Xc1",
                    "Xc2",
                    "A",
                    "B",
                    "Gamma_deg",
                    "center_error",
                    "shape_error",
                    "angle_error_deg",
                    "geometry_error_norm",
                    "loss_data",
                    "total_loss",
                    "boundary_relative_l2",
                    "total_physics_rms_norm",
                    "trust_loss",
                    "trust_penalty",
                    "drift_from_film_init_norm",
                ]
            }
        )
        pd.DataFrame(history).to_csv(run_dir / "loss_history_live.csv", index=False)
        pd.DataFrame(theta_history).to_csv(run_dir / "theta_history_live.csv", index=False)
        if best_observable is None or row["total_loss"] < best_observable["total_loss"]:
            best_observable = dict(row)
            torch.save(model_checkpoint(model, raw_theta, cfg_args), run_dir / "best_model.pt")
        if best_geometry is None or row["geometry_error_norm"] < best_geometry["geometry_error_norm"]:
            best_geometry = dict(row)
        return row

    # Initial record.
    _, info = core.compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
    initial_row = record("start", 0, 0, info, 0.0)
    initial_geometry_error = initial_row["geometry_error_norm"]

    print("Stage 1: fixed-theta pretrain", flush=True)
    raw_theta.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_args.lr_net)
    t_stage = time.perf_counter()
    for it in range(1, cfg_args.pretrain_iters + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = core.compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        if it == 1 or it % cfg_args.record_every == 0 or it == cfg_args.pretrain_iters:
            row = record("pretrain", it, it, info, time.perf_counter() - start_all)
        if it == 1 or it % cfg_args.print_every == 0 or it == cfg_args.pretrain_iters:
            print(
                f"{method_cfg['method']} pretrain {it:7d} total={float(info['total_loss'].detach().cpu()):.3e} "
                f"data={float(info['loss_data'].detach().cpu()):.3e}",
                flush=True,
            )
    stage_runtime["pretrain_runtime_s"] = time.perf_counter() - t_stage
    torch.save(model_checkpoint(model, raw_theta, cfg_args), run_dir / "pretrain_model.pt")
    pretrain_metrics = {
        **core.tensor_info(info),
        **core.theta_dict(core.theta_from_raw(raw_theta)),
        **core.compute_physical_displacement_metrics(model, fem_full, meas, problem, device, dtype),
    }
    pretrain_metrics["total_physics_rms_norm"] = total_physics_norm_from_info(pretrain_metrics)
    save_json(run_dir / "pretrain_metrics.json", pretrain_metrics)

    raw_theta.requires_grad_(True)
    audit_rows += core.component_gradient_audit(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales, "post_pretrain", cfg_args.pretrain_iters)

    if cfg_args.inverse_iters > 0:
        print("Stage 2: Adam inverse", flush=True)
        opt = torch.optim.Adam(
            [
                {"params": model.parameters(), "lr": cfg_args.lr_net},
                {"params": [raw_theta], "lr": cfg_args.lr_theta},
            ]
        )
        t_stage = time.perf_counter()
        for it in range(1, cfg_args.inverse_iters + 1):
            opt.zero_grad(set_to_none=True)
            loss, info = core.compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [raw_theta], 100.0)
            opt.step()
            global_step = cfg_args.pretrain_iters + it
            if it == 1 or it % cfg_args.record_every == 0 or it == cfg_args.inverse_iters:
                row = record("inverse", it, global_step, info, time.perf_counter() - start_all)
                audit_rows += core.component_gradient_audit(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales, "inverse", it)
            if it == 1 or it % cfg_args.print_every == 0 or it == cfg_args.inverse_iters:
                td = core.theta_dict(core.theta_from_raw(raw_theta))
                print(
                    f"{method_cfg['method']} inverse {it:7d} total={float(info['total_loss'].detach().cpu()):.3e} "
                    f"data={float(info['loss_data'].detach().cpu()):.3e} "
                    f"theta=({td['Xc1']:.4f},{td['Xc2']:.4f},{td['A']:.4f},{td['B']:.4f},{td['Gamma_deg']:.2f})",
                    flush=True,
                )
        stage_runtime["adam_runtime_s"] = time.perf_counter() - t_stage
        torch.save(model_checkpoint(model, raw_theta, cfg_args), run_dir / "adam_last_model.pt")
    else:
        print("Stage 2: Adam inverse skipped (0 iterations)", flush=True)

    print("Stage 3: L-BFGS refine", flush=True)
    torch.save(model_checkpoint(model, raw_theta, cfg_args), run_dir / "pre_lbfgs_model.pt")
    lbfgs = torch.optim.LBFGS(list(model.parameters()) + [raw_theta], lr=cfg_args.lbfgs_lr, max_iter=1, history_size=50, line_search_fn="strong_wolfe")
    t_stage = time.perf_counter()
    lbfgs_steps_used = 0
    for it in range(1, cfg_args.lbfgs_iters + 1):
        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss, _ = core.compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
            if trust_lambda > 0.0:
                theta_now = core.theta_from_raw(raw_theta)
                loss = loss + trust_lambda * range_normalized_theta_mse(theta_now, trust_anchor)
            loss.backward()
            return loss

        lbfgs.step(closure)
        lbfgs_steps_used = it
        global_step = cfg_args.pretrain_iters + cfg_args.inverse_iters + it
        do_record = it == 1 or it % cfg_args.record_every == 0 or it == cfg_args.lbfgs_iters
        if do_record:
            _, info = core.compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
            row = record("lbfgs", it, global_step, info, time.perf_counter() - start_all)
            if it >= args.min_lbfgs_iters and row["boundary_relative_l2"] < args.quality_boundary_tol and row["total_physics_rms_norm"] < args.quality_physics_tol:
                quality_counter += 1
            else:
                quality_counter = 0
            if it >= args.min_lbfgs_iters and quality_counter >= args.quality_patience:
                quality_stop = {
                    "reached": True,
                    "stage": "lbfgs",
                    "stage_step": int(it),
                    "global_step": int(global_step),
                    "walltime": float(time.perf_counter() - start_all),
                    "reason": "quality condition reached after min_lbfgs_iters and patience records",
                }
                print(f"{method_cfg['method']} quality stop at lbfgs step {it}", flush=True)
                break
        if it == 1 or it % cfg_args.print_every == 0 or it == cfg_args.lbfgs_iters:
            _, info_print = core.compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
            td = core.theta_dict(core.theta_from_raw(raw_theta))
            print(
                f"{method_cfg['method']} lbfgs {it:7d} total={float(info_print['total_loss'].detach().cpu()):.3e} "
                f"data={float(info_print['loss_data'].detach().cpu()):.3e} "
                f"theta=({td['Xc1']:.4f},{td['Xc2']:.4f},{td['A']:.4f},{td['B']:.4f},{td['Gamma_deg']:.2f})",
                flush=True,
            )
    stage_runtime["lbfgs_runtime_s"] = time.perf_counter() - t_stage

    total_runtime = time.perf_counter() - start_all
    torch.save(model_checkpoint(model, raw_theta, cfg_args), run_dir / "final_model.pt")
    if not (run_dir / "best_model.pt").exists():
        torch.save(model_checkpoint(model, raw_theta, cfg_args), run_dir / "best_model.pt")
    history_df = pd.DataFrame(history)
    theta_df = pd.DataFrame(theta_history)
    history_df.to_csv(run_dir / "loss_history.csv", index=False)
    theta_df.to_csv(run_dir / "theta_history.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(run_dir / "gradient_audit.csv", index=False)
    core.plot_training_histories(history_df, theta_df, fig_dir)
    core.plot_hole_traction(model, raw_theta, problem, device, dtype, fig_dir)
    metrics = core.evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, run_dir, fig_dir, total_runtime)
    final_theta = np.array([metrics["Xc1"], metrics["Xc2"], metrics["A"], metrics["B"], metrics["Gamma_deg"]], dtype=float)
    geom_final = canonical_geometry_errors(final_theta)
    metrics.update(geom_final)
    drift_final = canonical_geometry_errors(final_theta, THETA_FILM)
    final_record = history_df.iloc[-1].to_dict()
    metrics["final_total_physics_rms_norm"] = float(final_record.get("total_physics_rms_norm", float("nan")))
    metrics["quality_stop_reached"] = bool(quality_stop["reached"])
    metrics["quality_stop_step"] = quality_stop["global_step"]
    metrics["quality_stop_stage_step"] = quality_stop["stage_step"]
    metrics["lbfgs_steps_used"] = int(lbfgs_steps_used)
    metrics["adam_steps_used"] = int(cfg_args.inverse_iters)
    metrics["pretrain_steps"] = int(cfg_args.pretrain_iters)
    metrics["initial_geometry_error"] = float(initial_geometry_error)
    metrics["runtime_seconds"] = float(total_runtime)
    metrics["trust_lambda"] = float(trust_lambda)
    metrics["trust_loss_final"] = float(range_normalized_theta_mse_np(final_theta, THETA_FILM))
    metrics["drift_from_film_init_norm"] = float(drift_final["geometry_error_norm"])
    metrics["drift_from_film_init_center"] = float(drift_final["center_error"])
    metrics["drift_from_film_init_shape"] = float(drift_final["shape_error"])
    metrics["drift_from_film_init_angle_deg"] = float(drift_final["angle_error_deg"])
    metrics.update(stage_runtime)
    save_json(run_dir / "final_metrics.json", metrics)
    save_json(run_dir / "best_geometry_metrics.json", best_geometry or {})
    save_json(run_dir / "best_observable_metrics.json", best_observable or {})
    save_json(run_dir / "per_stage_runtime.json", {**stage_runtime, "total_runtime_s": float(total_runtime), "quality_stop": quality_stop})

    best_geom = best_geometry or {}
    best_obs = best_observable or {}
    threshold_steps = {}
    threshold_labels = [(0.30, "0p30"), (0.20, "0p20"), (0.15, "0p15"), (0.10, "0p10"), (0.05, "0p05")]
    for threshold, label in threshold_labels:
        hit = history_df[history_df["geometry_error_norm"] < threshold]
        threshold_steps[f"first_step_geom_below_{label}"] = int(hit.iloc[0]["global_step"]) if not hit.empty else "not reached"
    summary = {
        "method": method_cfg["method"],
        "initial_theta": tuple(float(x) for x in method_cfg["theta"]),
        "final_theta": tuple(float(x) for x in final_theta),
        "best_theta": tuple(float(best_geom.get(k, float("nan"))) for k in ["Xc1", "Xc2", "A", "B", "Gamma_deg"]),
        "initial_geometry_error": float(initial_geometry_error),
        "final_geometry_error": float(metrics["geometry_error_norm"]),
        "best_geometry_error": float(best_geom.get("geometry_error_norm", float("nan"))),
        "best_observable_geometry_error": float(best_obs.get("geometry_error_norm", float("nan"))),
        "final_boundary_l2": float(metrics["boundary_relative_l2"]),
        "final_physics_norm": float(metrics["final_total_physics_rms_norm"]),
        "final_fullfield_l2": float(metrics["fullfield_relative_l2"]),
        "pretrain_steps": int(cfg_args.pretrain_iters),
        "adam_steps": int(cfg_args.inverse_iters),
        "lbfgs_steps": int(lbfgs_steps_used),
        "quality_stop_reached": bool(quality_stop["reached"]),
        "quality_stop_step": quality_stop["global_step"] if quality_stop["global_step"] is not None else "not reached",
        "pretrain_runtime_s": float(stage_runtime["pretrain_runtime_s"]),
        "adam_runtime_s": float(stage_runtime["adam_runtime_s"]),
        "lbfgs_runtime_s": float(stage_runtime["lbfgs_runtime_s"]),
        "total_runtime_s": float(total_runtime),
        "trust_lambda": float(trust_lambda),
        "drift_from_film_init": float(drift_final["geometry_error_norm"]),
        "trust_loss_final": float(range_normalized_theta_mse_np(final_theta, THETA_FILM)),
        **threshold_steps,
    }
    pd.DataFrame([summary]).to_csv(run_dir / "training_summary.csv", index=False)
    core.write_report(run_dir / "case0_report.md", cfg_args, problem, metrics, fem_meta, pretrain_metrics)
    print(f"Completed {method_cfg['method']}: {run_dir}", flush=True)
    return summary


def ellipse_xy(theta: np.ndarray, n: int = 360) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 2.0 * np.pi, n)
    gamma = math.radians(float(theta[4]))
    x = theta[0] + theta[2] * np.cos(t) * np.cos(gamma) - theta[3] * np.sin(t) * np.sin(gamma)
    y = theta[1] + theta[2] * np.cos(t) * np.sin(gamma) + theta[3] * np.sin(t) * np.cos(gamma)
    return x, y


def coerce_theta(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(float)
    if isinstance(value, (list, tuple)):
        return np.array(value, dtype=float)
    if isinstance(value, str):
        text = value.strip().strip("()[]")
        return np.array([float(part.strip()) for part in text.split(",") if part.strip()], dtype=float)
    raise TypeError(f"Cannot parse theta value: {value!r}")


def add_drift_column_if_needed(hist: pd.DataFrame) -> pd.DataFrame:
    if "drift_from_film_init_norm" in hist.columns:
        return hist
    required = {"Xc1", "Xc2", "A", "B", "Gamma_deg"}
    if not required.issubset(hist.columns):
        return hist
    hist = hist.copy()
    drifts = []
    for _, row in hist.iterrows():
        theta = np.array([row["Xc1"], row["Xc2"], row["A"], row["B"], row["Gamma_deg"]], dtype=float)
        drifts.append(canonical_geometry_errors(theta, THETA_FILM)["geometry_error_norm"])
    hist["drift_from_film_init_norm"] = drifts
    return hist


def plot_metric(histories: dict[str, pd.DataFrame], out_path: Path, metric: str, ylabel: str, logy: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.5), constrained_layout=True)
    for method, hist in histories.items():
        if metric not in hist.columns:
            continue
        vals = pd.to_numeric(hist[metric], errors="coerce")
        ax.plot(hist["global_step"], vals, color=METHOD_COLORS.get(method, None), lw=1.8, label=METHOD_LABELS.get(method, method))
    ax.axvline(20000, color="0.45", ls="--", lw=1.0, label="pretrain end")
    ax.axvline(120000, color="0.12", ls=":", lw=1.1, label="default Adam end")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("global training step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out_path.with_suffix(".png"), dpi=240)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def generate_combined_outputs(base_out: Path, summaries: list[dict]) -> None:
    fig_dir = base_out / "figures"
    report_dir = PROJECT_DIR / "reports"
    fig_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(base_out / "final_metrics_summary.csv", index=False)
    summary_df.to_csv(base_out / "summary.csv", index=False)
    histories = {}
    for row in summaries:
        method = row["method"]
        histories[method] = pd.read_csv(base_out / method / "loss_history.csv")

    has_trust = "film_init_pretrain20k_lbfgs20k_trust1e-2" in histories
    suffix = "default_film_free_trust1e2" if has_trust else "default_vs_film"

    plot_metric(histories, fig_dir / f"geometry_error_vs_step_{suffix}", "geometry_error_norm", "canonical geometry error", logy=True)
    plot_metric(histories, fig_dir / f"boundary_l2_vs_step_{suffix}", "boundary_relative_l2", "boundary relative L2", logy=True)
    plot_metric(histories, fig_dir / f"physics_norm_vs_step_{suffix}", "total_physics_rms_norm", "total physics RMS norm", logy=True)
    plot_metric(histories, fig_dir / f"total_loss_vs_step_{suffix}", "total_loss", "total loss", logy=True)

    # Theta evolution.
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 8.4), constrained_layout=True)
    axes = axes.ravel()
    params = ["Xc1", "Xc2", "A", "B", "Gamma_deg", "geometry_error_norm"]
    true_vals = [THETA_TRUE[0], THETA_TRUE[1], THETA_TRUE[2], THETA_TRUE[3], THETA_TRUE[4], None]
    for ax, col, tv in zip(axes, params, true_vals):
        for method, hist in histories.items():
            ax.plot(hist["global_step"], hist[col], color=METHOD_COLORS[method], label=METHOD_LABELS[method], lw=1.6)
        if tv is not None:
            ax.axhline(tv, color="k", ls="--", lw=0.9)
        ax.axvline(20000, color="0.45", ls="--", lw=0.9)
        ax.axvline(120000, color="0.12", ls=":", lw=0.9)
        if col == "geometry_error_norm":
            ax.set_yscale("log")
            title = "geometry error"
        else:
            title = col
        ax.set_title(title)
        ax.set_xlabel("global step")
        ax.grid(True, alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(fig_dir / f"theta_evolution_{suffix}.png", dpi=240)
    fig.savefig(fig_dir / f"theta_evolution_{suffix}.pdf")
    plt.close(fig)

    # Geometry overlay.
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    true_x, true_y = ellipse_xy(THETA_TRUE)
    ax.plot(true_x, true_y, "k-", lw=2.0, label="True")
    for row in summaries:
        init = coerce_theta(row["initial_theta"])
        final = coerce_theta(row["final_theta"])
        method = row["method"]
        color = METHOD_COLORS[method]
        name = METHOD_LABELS[method]
        xi, yi = ellipse_xy(init)
        xf, yf = ellipse_xy(final)
        ax.plot(xi, yi, color=color, ls="--", lw=1.3, label=f"{name} initial")
        ax.plot(xf, yf, color=color, ls="-", lw=1.8, label=f"{name} final")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(fig_dir / f"geometry_overlay_initial_final_true_{suffix}.png", dpi=240)
    fig.savefig(fig_dir / f"geometry_overlay_initial_final_true_{suffix}.pdf")
    plt.close(fig)

    # Final field error comparison.
    fullfields = {}
    vmax = 0.0
    for row in summaries:
        method = row["method"]
        full = pd.read_csv(base_out / method / "final_fullfield_predictions.csv")
        fullfields[method] = full
        vmax = max(vmax, float(full["u_error_physical"].max()))
    fig, axes = plt.subplots(1, len(summaries), figsize=(4.8 * len(summaries), 4.5), constrained_layout=True)
    if len(summaries) == 1:
        axes = [axes]
    for ax, row in zip(axes, summaries):
        method = row["method"]
        full = fullfields[method]
        sc = ax.scatter(full["x"], full["y"], c=full["u_error_physical"], s=5.0, cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_aspect("equal")
        ax.set_title(METHOD_LABELS[method])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(sc, ax=axes, label="physical displacement error")
    fig.savefig(fig_dir / f"final_field_error_comparison_{suffix}.png", dpi=240)
    fig.savefig(fig_dir / f"final_field_error_comparison_{suffix}.pdf")
    plt.close(fig)

    # Accuracy / efficiency summary.
    metric_cols = ["final_geometry_error", "best_geometry_error", "final_boundary_l2", "final_physics_norm", "final_fullfield_l2", "total_runtime_s"]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.8), constrained_layout=True)
    axes = axes.ravel()
    x = np.arange(len(summary_df))
    for ax, col in zip(axes, metric_cols):
        vals = summary_df[col].astype(float).to_numpy()
        ax.bar(x, vals, color=[METHOD_COLORS[m] for m in summary_df["method"]])
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT_LABELS.get(m, m) for m in summary_df["method"]], rotation=20, ha="right")
        ax.set_title(col)
        if col != "total_runtime_s":
            ax.set_yscale("log")
        ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(fig_dir / f"accuracy_efficiency_summary_{suffix}.png", dpi=240)
    fig.savefig(fig_dir / f"accuracy_efficiency_summary_{suffix}.pdf")
    plt.close(fig)

    # Runtime breakdown.
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    methods = summary_df["method"].tolist()
    labels_short = [METHOD_SHORT_LABELS.get(m, m) for m in methods]
    bottoms = np.zeros(len(methods))
    for col, label, color in [
        ("pretrain_runtime_s", "pretrain", "#9ecae1"),
        ("adam_runtime_s", "Adam inverse", "#969696"),
        ("lbfgs_runtime_s", "L-BFGS", "#fb6a4a"),
    ]:
        vals = summary_df[col].astype(float).to_numpy()
        ax.bar(labels_short, vals, bottom=bottoms, label=label, color=color)
        bottoms += vals
    ax.set_ylabel("runtime (s)")
    ax.set_title("Phase runtime breakdown")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(fig_dir / f"phase_runtime_breakdown_{suffix}.png", dpi=240)
    fig.savefig(fig_dir / f"phase_runtime_breakdown_{suffix}.pdf")
    plt.close(fig)

    if has_trust and "film_init_pretrain20k_lbfgs20k" in histories:
        zoom_histories = {
            "film_init_pretrain20k_lbfgs20k": histories["film_init_pretrain20k_lbfgs20k"],
            "film_init_pretrain20k_lbfgs20k_trust1e-2": histories["film_init_pretrain20k_lbfgs20k_trust1e-2"],
        }
        fig, ax = plt.subplots(figsize=(7.4, 4.5), constrained_layout=True)
        for method, hist in zoom_histories.items():
            sub = hist[pd.to_numeric(hist["global_step"], errors="coerce") >= 20000]
            ax.plot(sub["global_step"], sub["geometry_error_norm"], color=METHOD_COLORS[method], lw=1.9, label=METHOD_LABELS[method])
        ax.axvline(20000, color="0.45", ls="--", lw=1.0, label="pretrain end")
        ax.set_yscale("log")
        ax.set_xlabel("global training step")
        ax.set_ylabel("canonical geometry error")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(fig_dir / "film_free_vs_trust1e2_geometry_error_zoom.png", dpi=240)
        fig.savefig(fig_dir / "film_free_vs_trust1e2_geometry_error_zoom.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.4, 4.5), constrained_layout=True)
        for method, hist in zoom_histories.items():
            hist = add_drift_column_if_needed(hist)
            if "drift_from_film_init_norm" not in hist.columns:
                continue
            sub = hist[pd.to_numeric(hist["global_step"], errors="coerce") >= 20000]
            ax.plot(sub["global_step"], sub["drift_from_film_init_norm"], color=METHOD_COLORS[method], lw=1.9, label=METHOD_LABELS[method])
        ax.axvline(20000, color="0.45", ls="--", lw=1.0, label="pretrain end")
        ax.set_xlabel("global training step")
        ax.set_ylabel("canonical drift from FiLM init")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(fig_dir / "film_free_vs_trust1e2_theta_drift.png", dpi=240)
        fig.savefig(fig_dir / "film_free_vs_trust1e2_theta_drift.pdf")
        plt.close(fig)

    try:
        summary_markdown = summary_df.to_markdown(index=False)
    except Exception:
        summary_markdown = "```text\n" + summary_df.to_string(index=False) + "\n```"
    analysis_lines: list[str] = []
    if has_trust and {"film_init_pretrain20k_lbfgs20k", "film_init_pretrain20k_lbfgs20k_trust1e-2"}.issubset(set(summary_df["method"])):
        free_row = summary_df[summary_df["method"] == "film_init_pretrain20k_lbfgs20k"].iloc[0]
        trust_row = summary_df[summary_df["method"] == "film_init_pretrain20k_lbfgs20k_trust1e-2"].iloc[0]
        analysis_lines = [
            "## Trust-Region Comparison",
            "",
            "The only new training run in this comparison is `film_init_pretrain20k_lbfgs20k_trust1e-2`; Default and FiLM free are reused from the aligned-schedule formal run.",
            "",
            f"- FiLM free final geometry error: {float(free_row['final_geometry_error']):.6g}",
            f"- FiLM trust final geometry error: {float(trust_row['final_geometry_error']):.6g}",
            f"- FiLM free boundary L2 / physics norm: {float(free_row['final_boundary_l2']):.6g} / {float(free_row['final_physics_norm']):.6g}",
            f"- FiLM trust boundary L2 / physics norm: {float(trust_row['final_boundary_l2']):.6g} / {float(trust_row['final_physics_norm']):.6g}",
            f"- FiLM free drift from FiLM init: {float(free_row['drift_from_film_init']):.6g}",
            f"- FiLM trust drift from FiLM init: {float(trust_row['drift_from_film_init']):.6g}",
            "",
            "With lambda=1e-2, the trust penalty slightly reduces final canonical drift, but it does not improve the recorded final geometry, boundary L2, physics norm, or fullfield L2 relative to the free L-BFGS FiLM run. A stronger penalty such as 1e-1 may be worth testing only if drift control is still desired.",
            "",
        ]
    report = [
        "# Case0 Default vs FiLM Aligned Schedule Report",
        "",
        "## Goal",
        "Compare the original-code Default schedule against FiLM initialization under an aligned L-BFGS budget.",
        "",
        "## Code Source",
        f"Core PDE/loss/FEM/network/evaluation functions are imported from `{SOURCE_DIR / 'run_case0_linear_elastic_elliptic_void_inverse.py'}`, copied from the original successful Zhang Case0 reproduction directory.",
        "",
        "## Measurement Protocol",
        "Original Zhang Case0 protocol is used: four outer boundaries, 10 measurement points per side, total 40 displacement measurement points.",
        "",
        "## Methods",
        "- `default_pretrain20k_adam100k_lbfgs20k`: default theta, 20k fixed-theta pretrain, 100k Adam inverse, L-BFGS max 20k.",
        "- `film_init_pretrain20k_lbfgs20k`: FiLM theta, 20k fixed-theta pretrain, no Adam inverse, direct L-BFGS max 20k.",
        "- `film_init_pretrain20k_lbfgs20k_trust1e-2`: same as FiLM free, but with range-normalized theta drift penalty around the FiLM initial theta during L-BFGS only.",
        "",
        "## Summary",
        "",
        summary_markdown,
        "",
        *analysis_lines,
        "## Figures",
        f"- `figures/geometry_error_vs_step_{suffix}.png`",
        f"- `figures/boundary_l2_vs_step_{suffix}.png`",
        f"- `figures/physics_norm_vs_step_{suffix}.png`",
        f"- `figures/total_loss_vs_step_{suffix}.png`",
        f"- `figures/theta_evolution_{suffix}.png`",
        f"- `figures/geometry_overlay_initial_final_true_{suffix}.png`",
        f"- `figures/final_field_error_comparison_{suffix}.png`",
        f"- `figures/accuracy_efficiency_summary_{suffix}.png`",
        f"- `figures/phase_runtime_breakdown_{suffix}.png`",
        "",
        "## Interpretation Notes",
        "This report uses the actual results from this run only. If the 20k pretrain schedule reduces accuracy versus older 50k-pretrain runs, that is a schedule effect rather than a change in the core PDE/loss logic.",
    ]
    report_text = "\n".join(report) + "\n"
    (base_out / "report.md").write_text(report_text, encoding="utf-8")
    if has_trust:
        (PROJECT_DIR / "reports" / "film_trust1e2_compare_report.md").write_text(report_text, encoding="utf-8")
    else:
        (PROJECT_DIR / "reports" / "final_default_vs_film_aligned_schedule_report.md").write_text(report_text, encoding="utf-8")


def write_static_docs() -> None:
    audit = f"""# Source Code Audit

## Original Source

`E:\\WYH_PhD\\FiLM_PINN\\project_code\\test\\Zhang_Case0_LinearElastic_EllipticVoid`

## Copied Files

- `scripts/source_original/run_case0_linear_elastic_elliptic_void_inverse.py`
- `scripts/source_original/run_case0_lbfgs_refine_from_checkpoint.py`

## Reused Without Mathematical Changes

The wrapper imports and reuses the original implementation for:

- FEM reference generation and original four-side measurement protocol.
- Mixed strong-form PINN network.
- Geometry-parameterized residual points.
- Equilibrium, constitutive, outer boundary, inner traction-free, and displacement data losses.
- Physical displacement evaluation and fullfield metrics.

## New Wrapper

`scripts/run_aligned_schedule_compare.py` is new for this aligned schedule comparison. It only controls:

- Initial theta for Default vs FiLM.
- Stage budgets: pretrain, Adam inverse, and L-BFGS.
- L-BFGS quality monitor after a minimum number of steps.
- Optional range-normalized FiLM-init trust penalty for the dedicated `film_trust` method during L-BFGS only.
- Runtime accounting, summaries, and comparison figures.

No PDE, FEM, residual, or original loss formula is rewritten in the wrapper.
"""
    (PROJECT_DIR / "docs" / "source_code_audit.md").write_text(audit, encoding="utf-8")

    readme = """# Case0 Default vs FiLM Aligned Schedule

This project compares two Zhang Case0 defect inversion schedules using the original successful reproduction code as the core implementation.

## Methods

- `default_pretrain20k_adam100k_lbfgs20k`
- `film_init_pretrain20k_lbfgs20k`
- `film_init_pretrain20k_lbfgs20k_trust1e-2` when running the trust-region comparison

Both use the original four-side measurement protocol: 10 displacement points per side, 40 total.

## Run

```powershell
cd E:\\WYH_PhD\\FiLM_PINN\\project_code\\Case4_Defect_Identification\\Case0_Default_vs_FiLM_AlignedSchedule

E:\\Anaconda3\\envs\\pytorch111\\python.exe -u scripts\\run_aligned_schedule_compare.py --run-name default_vs_film_aligned_schedule --methods default,film --device cuda --dtype float64
```

## Outputs

- Per-method results: `results/<run_name>/<method>/`
- Summary table: `results/<run_name>/final_metrics_summary.csv`
- Figures: `figures/`
- Report: `reports/final_default_vs_film_aligned_schedule_report.md`
"""
    (PROJECT_DIR / "README.md").write_text(readme, encoding="utf-8")


def resolve_path(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path


def load_reused_method(method_key: str, base_out: Path, reuse_run: Path) -> dict:
    method_name = METHOD_CONFIGS[method_key]["method"]
    src = reuse_run / method_name
    dst = base_out / method_name
    if not src.exists():
        raise FileNotFoundError(f"Cannot reuse {method_name}; source folder does not exist: {src}")
    if not dst.exists():
        print(f"Reusing {method_name} from {src}", flush=True)
        shutil.copytree(src, dst)
    else:
        print(f"Reuse target already exists for {method_name}: {dst}", flush=True)
    summary_path = dst / "training_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing reused training summary: {summary_path}")
    row = pd.read_csv(summary_path).iloc[0].to_dict()
    final_theta = coerce_theta(row["final_theta"])
    drift = canonical_geometry_errors(final_theta, THETA_FILM)
    row["drift_from_film_init"] = float(drift["geometry_error_norm"])
    row["trust_loss_final"] = float(range_normalized_theta_mse_np(final_theta, THETA_FILM))
    row["trust_lambda"] = float(METHOD_CONFIGS[method_key].get("trust_lambda", 0.0))
    return row


def main() -> None:
    args = apply_smoke(parse_args())
    write_static_docs()
    method_keys = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in method_keys if m not in METHOD_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    base_out = resolve_path(args.output_dir) if args.output_dir else PROJECT_DIR / "results" / args.run_name
    base_out.mkdir(parents=True, exist_ok=True)
    reuse_run = resolve_path(args.reuse_run)
    reuse_methods = {m.strip() for m in args.reuse_methods.split(",") if m.strip()}
    if reuse_methods and reuse_run is None:
        raise ValueError("--reuse-methods requires --reuse-run")
    summaries = []
    for method_key in method_keys:
        if method_key in reuse_methods:
            assert reuse_run is not None
            summaries.append(load_reused_method(method_key, base_out, reuse_run))
        else:
            summaries.append(run_method(args, method_key, base_out))
    generate_combined_outputs(base_out, summaries)
    print(f"\nAligned schedule comparison complete: {base_out}", flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
