from __future__ import annotations

import argparse
import json
import math
import time
from argparse import Namespace
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from run_case0_linear_elastic_elliptic_void_inverse import (
    ProblemConfig,
    RUNS_DIR,
    MixedElasticityNet,
    component_gradient_audit,
    compute_losses,
    dtype_from_arg,
    evaluate_and_save,
    fixed_outer_points,
    plot_hole_traction,
    plot_training_histories,
    rmse_u,
    sample_sobol,
    save_json,
    solve_fem_reference,
    tensor_info,
    theta_dict,
    theta_error,
    theta_from_raw,
    write_report,
    device_from_arg,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L-BFGS refine for Zhang Case0 from an existing checkpoint.")
    parser.add_argument("--source-run", type=str, default="case0_float64_200k")
    parser.add_argument("--checkpoint", type=str, default="last_model.pt")
    parser.add_argument("--run-name", type=str, default="case0_float64_200k_lbfgs")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float64")
    parser.add_argument("--lbfgs-iters", type=int, default=5000)
    parser.add_argument("--lbfgs-lr", type=float, default=0.2)
    parser.add_argument("--record-every", type=int, default=500)
    parser.add_argument("--print-every", type=int, default=500)
    return parser.parse_args()


def namespace_from_config(config_args: dict, overrides: argparse.Namespace) -> Namespace:
    args = Namespace(**config_args)
    args.device = overrides.device
    args.dtype = overrides.dtype
    args.use_lbfgs = True
    args.lbfgs_iters = overrides.lbfgs_iters
    args.lbfgs_lr = overrides.lbfgs_lr
    args.record_every = overrides.record_every
    args.print_every = overrides.print_every
    args.run_name = overrides.run_name
    return args


def main() -> None:
    cli = parse_args()
    source_dir = RUNS_DIR / cli.source_run
    ckpt_path = source_dir / cli.checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = namespace_from_config(ckpt["config"], cli)
    dtype = dtype_from_arg(args.dtype)
    torch.set_default_dtype(dtype)
    device = device_from_arg(args.device)
    problem = ProblemConfig(load_scale=float(args.load_scale))

    run_dir = RUNS_DIR / args.run_name
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        run_dir / "config.json",
        {
            "source_run": str(source_dir),
            "checkpoint": str(ckpt_path),
            "args": vars(args),
            "problem": problem.__dict__,
            "note": "This run starts from an existing 200K Adam checkpoint and only performs L-BFGS refine.",
        },
    )

    print(f"Loading checkpoint: {ckpt_path}", flush=True)
    print(f"Device: {device}; dtype: {dtype}; lbfgs_iters={args.lbfgs_iters}; lbfgs_lr={args.lbfgs_lr}", flush=True)

    fem_full, meas, fem_meta = solve_fem_reference(problem, args.fem_nx, args.fem_ny)
    fem_full["ux_train"] = fem_full["ux"] * problem.load_scale
    fem_full["uy_train"] = fem_full["uy"] * problem.load_scale
    meas["ux_train"] = meas["ux"] * problem.load_scale
    meas["uy_train"] = meas["uy"] * problem.load_scale
    fem_full.to_csv(run_dir / "fem_reference.csv", index=False)
    meas.to_csv(run_dir / "measurement_points.csv", index=False)
    save_json(run_dir / "fem_metadata.json", fem_meta)

    obs_u_train_np = meas[["ux_train", "uy_train"]].to_numpy(float)
    u_scale = max(rmse_u(obs_u_train_np, obs_u_train_np * 0.0), 1.0e-6)
    scales = {"u": u_scale, "stress": abs(problem.P0_train)}

    model = MixedElasticityNet(args.hidden_dim, args.num_layers, u_scale=u_scale, stress_scale=abs(problem.P0_train)).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    raw_theta = nn.Parameter(ckpt["raw_theta"].to(device=device, dtype=dtype).clone().detach(), requires_grad=True)

    base_pde = sample_sobol(args.n_pde, 2, args.seed + 1, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, args.n_hole + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = fixed_outer_points(problem, args.n_outer, device, dtype)
    obs_xy = torch.tensor(meas[["x", "y"]].to_numpy(float), dtype=dtype, device=device)
    obs_u_train = torch.tensor(obs_u_train_np, dtype=dtype, device=device)

    history: list[dict] = []
    theta_history: list[dict] = []
    audit_rows: list[dict] = []

    def record(stage: str, step: int, info: dict[str, torch.Tensor]) -> None:
        theta = theta_from_raw(raw_theta)
        td = theta_dict(theta)
        err = theta_error(theta)
        row = {"stage": stage, "step": step, **td, **err, **tensor_info(info)}
        history.append(row)
        theta_history.append({k: row[k] for k in ["stage", "step", "Xc1", "Xc2", "A", "B", "Gamma_deg", *err.keys(), "loss_data", "total_loss"]})
        pd.DataFrame(history).to_csv(run_dir / "loss_history_live.csv", index=False)
        pd.DataFrame(theta_history).to_csv(run_dir / "theta_history_live.csv", index=False)

    start = time.perf_counter()
    _, info = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
    record("start", 0, info)
    audit_rows += component_gradient_audit(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales, "start", 0)
    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": vars(args)}, run_dir / "start_model.pt")

    lbfgs = torch.optim.LBFGS(list(model.parameters()) + [raw_theta], lr=args.lbfgs_lr, max_iter=1, history_size=50, line_search_fn="strong_wolfe")
    for it in range(1, args.lbfgs_iters + 1):
        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            loss, _ = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
            loss.backward()
            return loss

        lbfgs.step(closure)
        if it == 1 or it % args.record_every == 0 or it == args.lbfgs_iters:
            _, info = compute_losses(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales)
            record("lbfgs", it, info)
            audit_rows += component_gradient_audit(model, raw_theta, problem, base_pde, phi_hole, outer, obs_xy, obs_u_train, scales, "lbfgs", it)
        if it == 1 or it % args.print_every == 0 or it == args.lbfgs_iters:
            td = theta_dict(theta_from_raw(raw_theta))
            print(
                f"lbfgs {it:6d} total={float(info['total_loss'].detach().cpu()):.3e} "
                f"data={float(info['loss_data'].detach().cpu()):.3e} "
                f"theta=({td['Xc1']:.4f},{td['Xc2']:.4f},{td['A']:.4f},{td['B']:.4f},{td['Gamma_deg']:.2f})",
                flush=True,
            )

    torch.save({"model_state_dict": model.state_dict(), "raw_theta": raw_theta.detach().cpu(), "config": vars(args)}, run_dir / "last_model.pt")
    pd.DataFrame(history).to_csv(run_dir / "loss_history.csv", index=False)
    pd.DataFrame(theta_history).to_csv(run_dir / "theta_history.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(run_dir / "gradient_audit.csv", index=False)
    plot_training_histories(pd.DataFrame(history), pd.DataFrame(theta_history), fig_dir)
    plot_hole_traction(model, raw_theta, problem, device, dtype, fig_dir)
    metrics = evaluate_and_save(model, raw_theta, fem_full, meas, problem, device, dtype, run_dir, fig_dir, time.perf_counter() - start)
    save_json(run_dir / "final_metrics.json", metrics)

    pretrain_path = source_dir / "pretrain_metrics.json"
    pretrain_metrics = json.loads(pretrain_path.read_text(encoding="utf-8")) if pretrain_path.exists() else {}
    write_report(run_dir / "case0_report.md", args, problem, metrics, fem_meta, pretrain_metrics)
    print(f"L-BFGS refine complete: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
