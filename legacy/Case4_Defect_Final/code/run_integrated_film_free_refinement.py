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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = PROJECT_ROOT / "Case4_Defect_Final"
BASE_SCRIPT = FINAL_ROOT / "code" / "run_integrated_film_fulltrunk_refinement.py"
RUN_ROOT = FINAL_ROOT / "runs" / "case0_leftfixed_final" / "integrated_film_free_refinement"
REPORT_PATH = FINAL_ROOT / "reports" / "integrated_film_free_refinement_report.md"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = import_module(BASE_SCRIPT, "integrated_film_base_for_free_refinement")
core = base.core


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def common_setup(args: argparse.Namespace) -> dict:
    dtype = base.dtype_from_arg(args.dtype)
    torch.set_default_dtype(dtype)
    base.set_seed(args.seed)
    device = base.device_from_arg(args.device)
    problem = core.ProblemConfig(load_scale=float(args.load_scale))
    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    theta_init, theta_source = base.read_theta_init()
    print("Generating Case0 FEM reference for free integrated FiLM refinement...", flush=True)
    fem_full, meas, fem_meta = core.solve_fem_reference(problem, args.fem_nx, args.fem_ny)
    fem_full["ux_train"] = fem_full["ux"] * problem.load_scale
    fem_full["uy_train"] = fem_full["uy"] * problem.load_scale
    meas["ux_train"] = meas["ux"] * problem.load_scale
    meas["uy_train"] = meas["uy"] * problem.load_scale
    fem_full.to_csv(RUN_ROOT / "fem_reference.csv", index=False)
    meas.to_csv(RUN_ROOT / "measurement_points.csv", index=False)
    save_json(RUN_ROOT / "fem_metadata.json", fem_meta)

    obs_u_train_np = meas[["ux_train", "uy_train"]].to_numpy(float)
    u_scale = max(core.rmse_u(obs_u_train_np, np.zeros_like(obs_u_train_np)), 1.0e-6)
    scales = {"u": u_scale, "stress": abs(problem.P0_train)}
    base_pde = core.sample_sobol(args.n_pde, 2, args.seed + 1, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, args.n_hole + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = core.fixed_outer_points(problem, args.n_outer, device, dtype)
    obs_xy = torch.tensor(meas[["x", "y"]].to_numpy(float), dtype=dtype, device=device)
    obs_u_train = torch.tensor(obs_u_train_np, dtype=dtype, device=device)

    model, model_config = base.load_model(device, dtype)
    raw_theta = nn.Parameter(base.raw_from_theta_dict(theta_init, device, dtype))
    config = {
        "method": "integrated_film_free_refinement",
        "description": "Same-architecture MixedFiLMFieldNet inverse refinement with theta prior and weight anchoring disabled.",
        "mixed_film_checkpoint": str(base.MIXED_FILM_CKPT),
        "mixed_film_config": model_config,
        "theta_init": theta_init,
        "theta_init_source": theta_source,
        "theta_true": core.THETA_TRUE,
        "problem": asdict(problem),
        "args": vars(args),
        "scales": scales,
        "disabled_regularization": {
            "theta_prior_weight": 0.0,
            "weight_anchor_weight": 0.0,
            "trust_region": False,
            "checkpoint_weight_regularization": False,
        },
    }
    save_json(RUN_ROOT / "config.json", config)
    return {
        "dtype": dtype,
        "device": device,
        "problem": problem,
        "theta_init": theta_init,
        "fem_full": fem_full,
        "meas": meas,
        "scales": scales,
        "base_pde": base_pde,
        "phi_hole": phi_hole,
        "outer": outer,
        "obs_xy": obs_xy,
        "obs_u_train": obs_u_train,
        "model": model,
        "raw_theta": raw_theta,
        "config": config,
    }


def compute_losses(common: dict, model: nn.Module, raw_theta: nn.Parameter):
    return base.compute_film_losses(
        model,
        raw_theta,
        common["problem"],
        common["base_pde"],
        common["phi_hole"],
        common["outer"],
        common["obs_xy"],
        common["obs_u_train"],
        common["scales"],
        theta_ref=None,
        weight_anchor=None,
        theta_prior_weight=0.0,
        weight_anchor_weight=0.0,
    )


def save_stage_metrics(stage_dir: Path, common: dict, model: nn.Module, raw_theta: nn.Parameter, runtime_s: float) -> dict:
    _, info = compute_losses(common, model, raw_theta)
    metrics = {
        **base.evaluate_and_save(
            model,
            raw_theta,
            common["fem_full"],
            common["meas"],
            common["problem"],
            common["device"],
            common["dtype"],
            stage_dir,
            runtime_s,
        ),
        **base.tensor_info(info),
    }
    save_json(stage_dir / "final_metrics.json", metrics)
    return metrics


def run_stage_a(common: dict, args: argparse.Namespace, history: list[dict], start_time: float) -> dict:
    model = common["model"]
    raw_theta = common["raw_theta"]
    stage_dir = RUN_ROOT / "stageA_free_field_adapt"
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_theta.requires_grad_(False)
    base.set_trainable_mode(model, train_condition_last=False)
    opt = torch.optim.Adam(base.trainable_parameters(model), lr=args.stage_a_lr)
    for step in range(1, args.stage_a_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = compute_losses(common, model, raw_theta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.trainable_parameters(model), args.grad_clip)
        opt.step()
        if step == 1 or step % args.record_every == 0 or step == args.stage_a_steps:
            row = base.record_row("stageA_free_field_adapt", step, model, raw_theta, info, time.perf_counter() - start_time)
            history.append(row)
            pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
            print(f"A-free {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} geom={row['geometry_error_norm']:.5f}", flush=True)
    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": common["config"]}, stage_dir / "stageA_model.pt")
    return save_stage_metrics(stage_dir, common, model, raw_theta, time.perf_counter() - start_time)


def run_stage_b(common: dict, args: argparse.Namespace, history: list[dict], start_time: float) -> dict:
    model = common["model"]
    raw_theta = common["raw_theta"]
    stage_dir = RUN_ROOT / "stageB_free_inverse"
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_theta.requires_grad_(True)
    base.set_trainable_mode(model, train_condition_last=False)
    opt = torch.optim.Adam(
        [
            {"params": base.trainable_parameters(model), "lr": args.stage_b_lr_net},
            {"params": [raw_theta], "lr": args.stage_b_lr_theta},
        ]
    )
    for step in range(1, args.stage_b_adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = compute_losses(common, model, raw_theta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.trainable_parameters(model) + [raw_theta], args.grad_clip)
        opt.step()
        if step == 1 or step % args.record_every == 0 or step == args.stage_b_adam_steps:
            row = base.record_row("stageB_free_adam", step, model, raw_theta, info, time.perf_counter() - start_time)
            history.append(row)
            pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
            print(f"B-free {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} geom={row['geometry_error_norm']:.5f}", flush=True)

    if args.stage_b_lbfgs_steps > 0:
        params = base.trainable_parameters(model) + [raw_theta]
        lbfgs = torch.optim.LBFGS(params, lr=args.lbfgs_lr, max_iter=1, history_size=50, line_search_fn="strong_wolfe")
        for step in range(1, args.stage_b_lbfgs_steps + 1):
            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                l, _ = compute_losses(common, model, raw_theta)
                l.backward()
                return l

            lbfgs.step(closure)
            if step == 1 or step % args.record_every == 0 or step == args.stage_b_lbfgs_steps:
                _, info = compute_losses(common, model, raw_theta)
                row = base.record_row("stageB_free_lbfgs", step, model, raw_theta, info, time.perf_counter() - start_time)
                history.append(row)
                pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
                print(f"B-free-lbfgs {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} geom={row['geometry_error_norm']:.5f}", flush=True)
    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": common["config"]}, stage_dir / "stageB_model.pt")
    return save_stage_metrics(stage_dir, common, model, raw_theta, time.perf_counter() - start_time)


def run_stage_c(common: dict, args: argparse.Namespace, history: list[dict], start_time: float) -> dict:
    model = common["model"]
    raw_theta = common["raw_theta"]
    stage_dir = RUN_ROOT / "stageC_free_condition_refine"
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_theta.requires_grad_(True)
    base.set_trainable_mode(model, train_condition_last=True)
    if args.stage_c_train_all_condition:
        for p in model.condition_net.parameters():
            p.requires_grad_(True)
    opt = torch.optim.Adam(
        [
            {"params": base.trainable_parameters(model, include_condition_last=True), "lr": args.stage_c_lr_net},
            {"params": [raw_theta], "lr": args.stage_c_lr_theta},
        ]
    )
    for step in range(1, args.stage_c_adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, info = compute_losses(common, model, raw_theta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base.trainable_parameters(model, include_condition_last=True) + [raw_theta], args.grad_clip)
        opt.step()
        if step == 1 or step % args.record_every == 0 or step == args.stage_c_adam_steps:
            row = base.record_row("stageC_free_adam", step, model, raw_theta, info, time.perf_counter() - start_time)
            history.append(row)
            pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
            print(f"C-free {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} geom={row['geometry_error_norm']:.5f}", flush=True)
    if args.stage_c_lbfgs_steps > 0:
        params = base.trainable_parameters(model, include_condition_last=True) + [raw_theta]
        lbfgs = torch.optim.LBFGS(params, lr=args.lbfgs_lr, max_iter=1, history_size=50, line_search_fn="strong_wolfe")
        for step in range(1, args.stage_c_lbfgs_steps + 1):
            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                l, _ = compute_losses(common, model, raw_theta)
                l.backward()
                return l

            lbfgs.step(closure)
            if step == 1 or step % args.record_every == 0 or step == args.stage_c_lbfgs_steps:
                _, info = compute_losses(common, model, raw_theta)
                row = base.record_row("stageC_free_lbfgs", step, model, raw_theta, info, time.perf_counter() - start_time)
                history.append(row)
                pd.DataFrame(history).to_csv(RUN_ROOT / "loss_history_live.csv", index=False)
                print(f"C-free-lbfgs {step:7d} total={row['total_loss']:.3e} data={row['loss_data']:.3e} geom={row['geometry_error_norm']:.5f}", flush=True)
    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": common["config"]}, stage_dir / "stageC_model.pt")
    return save_stage_metrics(stage_dir, common, model, raw_theta, time.perf_counter() - start_time)


def write_report(stage_metrics: dict[str, dict], args: argparse.Namespace) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "method": "previous_mixed_film_fieldwarm_ordinary_mixed",
            "geometry_error_norm": 0.204718,
            "boundary_relative_l2": 0.022324,
            "fullfield_relative_l2": 0.040892,
            "runtime_seconds": 2162.99,
        },
        {
            "method": "integrated_film_fulltrunk_refinement",
            "geometry_error_norm": 0.021865,
            "boundary_relative_l2": 0.010748,
            "fullfield_relative_l2": 0.014154,
            "runtime_seconds": 3775.76,
        },
        {
            "method": "integrated_ablation_best_geometry",
            "geometry_error_norm": 0.020144,
            "boundary_relative_l2": 0.011273,
            "fullfield_relative_l2": 0.015185,
            "runtime_seconds": 1659.74,
        },
        {
            "method": "film_theta_init_conventional_mixed_pinn",
            "geometry_error_norm": 0.006566,
            "boundary_relative_l2": 0.005618,
            "fullfield_relative_l2": 0.002476,
            "runtime_seconds": 3609.46,
        },
        {
            "method": "default_full_inverse",
            "geometry_error_norm": 0.004510,
            "boundary_relative_l2": 0.001976,
            "fullfield_relative_l2": 0.001951,
            "runtime_seconds": 8079.25,
        },
    ]
    for stage, m in stage_metrics.items():
        rows.append(
            {
                "method": stage,
                "geometry_error_norm": m.get("geometry_error_norm"),
                "boundary_relative_l2": m.get("boundary_relative_l2"),
                "fullfield_relative_l2": m.get("fullfield_relative_l2"),
                "runtime_seconds": m.get("runtime_seconds"),
            }
        )
    comp = pd.DataFrame(rows)
    comp.to_csv(RUN_ROOT / "comparison_summary.csv", index=False)
    cols = ["method", "geometry_error_norm", "boundary_relative_l2", "fullfield_relative_l2", "runtime_seconds"]
    lines = [
        "# Integrated FiLM Free Refinement Report",
        "",
        "## Scope",
        "",
        "- This experiment keeps all inverse optimization inside `MixedFiLMFieldNet`.",
        "- No ordinary `MixedElasticityNet` is created.",
        "- No FiLM teacher-to-student imitation loss is used.",
        "- Theta prior, trust-region penalty, and weight anchoring are disabled.",
        "- Bounded raw-theta transform is retained only for physical feasibility.",
        "- Full-field FEM is evaluation-only.",
        "",
        "## Budgets",
        "",
        f"- Stage A Adam steps: `{args.stage_a_steps}`",
        f"- Stage B Adam steps: `{args.stage_b_adam_steps}`",
        f"- Stage B L-BFGS steps: `{args.stage_b_lbfgs_steps}`",
        f"- Stage C enabled: `{args.run_stage_c}`",
        f"- Stage C Adam / L-BFGS: `{args.stage_c_adam_steps}` / `{args.stage_c_lbfgs_steps}`",
        "",
        "## Results",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, r in comp[cols].iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["method"]),
                    f"{float(r['geometry_error_norm']):.6f}" if pd.notna(r["geometry_error_norm"]) else "nan",
                    f"{float(r['boundary_relative_l2']):.6f}" if pd.notna(r["boundary_relative_l2"]) else "nan",
                    f"{float(r['fullfield_relative_l2']):.6f}" if pd.notna(r["fullfield_relative_l2"]) else "nan",
                    f"{float(r['runtime_seconds']):.2f}" if pd.notna(r["runtime_seconds"]) else "nan",
                ]
            )
            + " |"
        )
    best = comp[comp["method"].astype(str).str.startswith("stage")].sort_values("geometry_error_norm").head(1)
    if not best.empty:
        b = best.iloc[0]
        lines += [
            "",
            "## Interpretation",
            "",
            f"- Best free integrated stage: `{b['method']}` with geometry error `{float(b['geometry_error_norm']):.6f}`.",
            "- If this does not improve beyond `0.020144`, removing trust/anchor did not break the geometry-error plateau.",
            "- If boundary/physics losses improve while geometry worsens, the free trunk/head is compensating field variables for an incorrect geometry.",
            "- This result should be compared against the conventional FiLM-theta-init mixed PINN line before choosing a PPT main result.",
        ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Free same-architecture MixedFiLMFieldNet inverse refinement without priors/anchors.")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=20260704)
    p.add_argument("--load-scale", type=float, default=100.0)
    p.add_argument("--fem-nx", type=int, default=100)
    p.add_argument("--fem-ny", type=int, default=100)
    p.add_argument("--n-pde", type=int, default=3200)
    p.add_argument("--n-outer", type=int, default=160)
    p.add_argument("--n-hole", type=int, default=160)
    p.add_argument("--stage-a-steps", type=int, default=20000)
    p.add_argument("--stage-b-adam-steps", type=int, default=20000)
    p.add_argument("--stage-b-lbfgs-steps", type=int, default=1000)
    p.add_argument("--stage-a-lr", type=float, default=5.0e-4)
    p.add_argument("--stage-b-lr-net", type=float, default=2.0e-4)
    p.add_argument("--stage-b-lr-theta", type=float, default=5.0e-5)
    p.add_argument("--lbfgs-lr", type=float, default=0.5)
    p.add_argument("--run-stage-c", action="store_true")
    p.add_argument("--resume-stage-c-only", action="store_true", help="Load existing stageB checkpoint and run only Stage C.")
    p.add_argument("--stage-c-train-all-condition", action="store_true")
    p.add_argument("--stage-c-adam-steps", type=int, default=10000)
    p.add_argument("--stage-c-lbfgs-steps", type=int, default=1000)
    p.add_argument("--stage-c-lr-net", type=float, default=1.0e-4)
    p.add_argument("--stage-c-lr-theta", type=float, default=2.0e-5)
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
        args.stage_c_adam_steps = min(args.stage_c_adam_steps, 50)
        args.stage_c_lbfgs_steps = min(args.stage_c_lbfgs_steps, 20)
        args.record_every = min(args.record_every, 10)
    return args


def run(args: argparse.Namespace) -> None:
    if args.overwrite and RUN_ROOT.exists() and not args.resume_stage_c_only:
        shutil.rmtree(RUN_ROOT)
    common = common_setup(args)
    history: list[dict] = []
    stage_metrics: dict[str, dict] = {}
    start = time.perf_counter()
    print(f"Device={common['device']}; dtype={common['dtype']}; theta_init={common['theta_init']}", flush=True)
    if args.resume_stage_c_only:
        stage_b_ckpt = RUN_ROOT / "stageB_free_inverse" / "stageB_model.pt"
        if not stage_b_ckpt.exists():
            raise FileNotFoundError(f"Cannot resume Stage C; missing {stage_b_ckpt}")
        model, _ = base.load_model(common["device"], common["dtype"])
        ckpt = torch.load(stage_b_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        raw_theta = nn.Parameter(ckpt["raw_theta"].to(device=common["device"], dtype=common["dtype"]))
        common["model"] = model
        common["raw_theta"] = raw_theta
        for stage_name, rel in [
            ("stageA_free_field_adapt", "stageA_free_field_adapt/final_metrics.json"),
            ("stageB_free_inverse", "stageB_free_inverse/final_metrics.json"),
        ]:
            path = RUN_ROOT / rel
            if path.exists():
                stage_metrics[stage_name] = json.loads(path.read_text(encoding="utf-8"))
    else:
        stage_metrics["stageA_free_field_adapt"] = run_stage_a(common, args, history, start)
        stage_metrics["stageB_free_inverse"] = run_stage_b(common, args, history, start)
    if args.run_stage_c or args.resume_stage_c_only:
        stage_metrics["stageC_free_condition_refine"] = run_stage_c(common, args, history, start)
    hist = pd.DataFrame(history)
    if not hist.empty:
        suffix = "_stageC_resume" if args.resume_stage_c_only else ""
        hist.to_csv(RUN_ROOT / f"loss_history{suffix}.csv", index=False)
        base.plot_histories(hist, RUN_ROOT / "figures")
    save_json(RUN_ROOT / "stage_metrics.json", stage_metrics)
    write_report(stage_metrics, args)
    print(f"Free integrated FiLM refinement complete: {RUN_ROOT}", flush=True)


if __name__ == "__main__":
    run(parse_args())
