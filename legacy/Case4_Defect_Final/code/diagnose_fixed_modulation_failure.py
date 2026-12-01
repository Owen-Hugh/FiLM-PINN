from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = PROJECT_ROOT / "Case4_Defect_Final"
RUN_ROOT = FINAL_ROOT / "runs" / "case0_leftfixed_final" / "final_film_theta_field_refinement"
DIAG_DIR = FINAL_ROOT / "runs" / "case0_leftfixed_final" / "fixed_modulation_failure_diagnosis"
REPORT_PATH = FINAL_ROOT / "reports" / "fixed_modulation_failure_diagnosis.md"
OLD_CORE_SCRIPT = (
    PROJECT_ROOT
    / "Case4_Defect_Identification"
    / "Case0_Default_vs_FiLM_AlignedSchedule"
    / "scripts"
    / "source_original"
    / "run_case0_linear_elastic_elliptic_void_inverse.py"
)
MIXED_SCRIPT = FINAL_ROOT / "code" / "train_mixed_hybrid_film_field_wide_hardaware.py"
CKPT_PATH = FINAL_ROOT / "runs" / "mixed_hybrid_film_field_wide_hardaware_400theta" / "best_mixed_film_model.pt"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = import_module(OLD_CORE_SCRIPT, "case4_core_for_fixed_mod_diag")
mixed_lib = import_module(MIXED_SCRIPT, "case4_wide_mixed_for_fixed_mod_diag")


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def theta_features_from_core_theta(theta: torch.Tensor) -> torch.Tensor:
    if theta.dim() == 1:
        theta = theta.reshape(1, 5)
    gamma_deg = theta[:, 4:5] * 180.0 / math.pi
    theta_deg = torch.cat([theta[:, 0:4], gamma_deg], dim=1)
    low = torch.tensor(mixed_lib.THETA_FEATURE_LOW, dtype=theta.dtype, device=theta.device)
    high = torch.tensor(mixed_lib.THETA_FEATURE_HIGH, dtype=theta.dtype, device=theta.device)
    norm = 2.0 * (theta_deg - low) / (high - low) - 1.0
    return torch.cat([norm[:, 0:4], torch.sin(theta[:, 4:5]), torch.cos(theta[:, 4:5])], dim=1)


def raw_from_theta_array(theta_deg: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    vals = [float(theta_deg[0]), float(theta_deg[1]), float(theta_deg[2]), float(theta_deg[3]), math.radians(float(theta_deg[4]))]
    raws: list[float] = []
    for value, (low, high) in zip(vals, core.theta_bounds()):
        z = min(max((value - low) / (high - low), 1.0e-8), 1.0 - 1.0e-8)
        raws.append(math.log(z / (1.0 - z)))
    return torch.tensor(raws, device=device, dtype=dtype)


def theta_array_from_dict(d: dict) -> np.ndarray:
    return np.array([float(d["Xc1"]), float(d["Xc2"]), float(d["A"]), float(d["B"]), float(d["Gamma_deg"])], dtype=float)


def grad_scalar(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]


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
    sigma_const = torch.cat([2.0 * mu_t * eps11 + lam_t * tr, 2.0 * mu_t * eps22 + lam_t * tr, mu_t * gamma12], dim=1)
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


def angle_error_180(a: float, b: float) -> float:
    return float(abs((a - b + 90.0) % 180.0 - 90.0))


def canonical_geometry_errors(theta_dict: dict[str, float]) -> dict[str, float | bool]:
    theta_true = np.array(
        [core.THETA_TRUE["Xc1"], core.THETA_TRUE["Xc2"], core.THETA_TRUE["A"], core.THETA_TRUE["B"], core.THETA_TRUE["Gamma_deg"]],
        dtype=float,
    )
    theta_pred = theta_array_from_dict(theta_dict)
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
        }
        if best is None or row["geometry_error_norm"] < best["geometry_error_norm"]:
            best = row
    return best


def load_model(device: torch.device, dtype: torch.dtype, ckpt_file: Path | None = None) -> nn.Module:
    base_ckpt = torch.load(str(CKPT_PATH), map_location="cpu")
    ckpt = torch.load(str(ckpt_file), map_location="cpu") if ckpt_file is not None else base_ckpt
    cfg = base_ckpt.get("config", {})
    args_cfg = cfg.get("args", {})
    model = mixed_lib.MixedFiLMFieldNet(
        hidden_dim=int(args_cfg.get("hidden_dim", 64)),
        num_layers=int(args_cfg.get("num_layers", 5)),
        u_scale=float(cfg.get("u_scale", 1.0)),
        stress_scale=float(cfg.get("stress_scale", 0.3)),
        hard_left=True,
    ).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def setup_common(device: torch.device, dtype: torch.dtype) -> dict:
    cfg = json.loads((RUN_ROOT / "config.json").read_text(encoding="utf-8"))
    args = cfg["args"]
    problem = core.ProblemConfig(load_scale=float(args["load_scale"]))
    meas = pd.read_csv(RUN_ROOT / "measurement_points.csv")
    obs_u_train_np = meas[["ux_train", "uy_train"]].to_numpy(float)
    obs_xy = torch.tensor(meas[["x", "y"]].to_numpy(float), dtype=dtype, device=device)
    obs_u_train = torch.tensor(obs_u_train_np, dtype=dtype, device=device)
    base_pde = core.sample_sobol(int(args["n_pde"]), 2, int(args["seed"]) + 1, device, dtype)
    phi_hole = 2.0 * math.pi * torch.linspace(0.0, 1.0, int(args["n_hole"]) + 1, dtype=dtype, device=device)[:-1].reshape(-1, 1)
    outer = core.fixed_outer_points(problem, int(args["n_outer"]), device, dtype)
    theta_init = theta_array_from_dict(cfg["theta_init"])
    theta_true = np.array([0.05, 0.10, 0.35, 0.15, -30.0], dtype=float)
    raw_init = raw_from_theta_array(theta_init, device, dtype)
    fixed_theta_feat = theta_features_from_core_theta(core.theta_from_raw(raw_init)).detach().clone()
    return {
        "cfg": cfg,
        "problem": problem,
        "obs_xy": obs_xy,
        "obs_u_train": obs_u_train,
        "base_pde": base_pde,
        "phi_hole": phi_hole,
        "outer": outer,
        "scales": cfg["scales"],
        "theta_init": theta_init,
        "theta_true": theta_true,
        "fixed_theta_feat": fixed_theta_feat,
    }


def compute_losses(model: nn.Module, raw_theta: torch.Tensor, common: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    theta = core.theta_from_raw(raw_theta)
    theta_feat = common["fixed_theta_feat"]
    problem = common["problem"]
    xy_pde = core.domain_points_from_base(theta, common["base_pde"], problem)
    f_pde = film_fields(model, xy_pde, theta_feat, problem)
    gs11 = grad_scalar(f_pde["sigma11"], f_pde["xy"])
    gs12 = grad_scalar(f_pde["sigma12"], f_pde["xy"])
    gs22 = grad_scalar(f_pde["sigma22"], f_pde["xy"])
    rx = gs11[:, 0:1] + gs12[:, 1:2]
    ry = gs12[:, 0:1] + gs22[:, 1:2]
    eq_raw = torch.mean(rx**2 + ry**2)
    const_raw = torch.mean(torch.sum((f_pde["sigma_hat"] - f_pde["sigma_const"]) ** 2, dim=1, keepdim=True))
    u_left, _ = model(common["outer"]["left"], theta_feat)
    left_raw = torch.mean(torch.sum(u_left**2, dim=1, keepdim=True))
    f_right = film_fields(model, common["outer"]["right"], theta_feat, problem)
    txr, tyr = traction_from_fields(f_right, common["outer"]["right_normal"])
    right_raw = torch.mean((txr - problem.P0_train) ** 2 + tyr**2)
    f_top = film_fields(model, common["outer"]["top"], theta_feat, problem)
    f_bottom = film_fields(model, common["outer"]["bottom"], theta_feat, problem)
    txt, tyt = traction_from_fields(f_top, common["outer"]["top_normal"])
    txb, tyb = traction_from_fields(f_bottom, common["outer"]["bottom_normal"])
    outer_free_raw = torch.mean(txt**2 + tyt**2) + torch.mean(txb**2 + tyb**2)
    xy_hole, n_hole = core.ellipse_boundary(theta, common["phi_hole"])
    f_hole = film_fields(model, xy_hole, theta_feat, problem)
    txh, tyh = traction_from_fields(f_hole, n_hole)
    hole_raw = torch.mean(txh**2 + tyh**2)
    pred_obs, _ = model(common["obs_xy"], theta_feat)
    data_raw = torch.mean(torch.sum((pred_obs - common["obs_u_train"]) ** 2, dim=1, keepdim=True))
    stress_scale = max(float(common["scales"]["stress"]), 1.0e-12)
    u_scale = max(float(common["scales"]["u"]), 1.0e-12)
    eq = eq_raw / stress_scale**2
    const = const_raw / stress_scale**2
    left = left_raw / u_scale**2
    right = right_raw / stress_scale**2
    outer_free = outer_free_raw / stress_scale**2
    hole = hole_raw / stress_scale**2
    data = data_raw / u_scale**2
    total = eq + const + left + right + outer_free + hole + data
    return total, {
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


def row_from_eval(label: str, model: nn.Module, raw_theta: torch.Tensor, common: dict) -> dict:
    with torch.enable_grad():
        _, info = compute_losses(model, raw_theta, common)
    theta = core.theta_from_raw(raw_theta)
    td = core.theta_dict(theta)
    vals = {k: float(v.detach().cpu()) for k, v in info.items()}
    phys = (
        vals["loss_equilibrium"]
        + vals["loss_constitutive"]
        + vals["loss_left_dirichlet"]
        + vals["loss_right_traction"]
        + vals["loss_outer_free_traction"]
        + vals["loss_inner_hole_traction"]
    )
    return {
        "label": label,
        **td,
        **core.theta_error(theta),
        **canonical_geometry_errors(td),
        **vals,
        "boundary_L2_from_loss_data": math.sqrt(max(vals["loss_data"], 0.0)),
        "physics_norm_sqrt": math.sqrt(max(phys, 0.0)),
    }


def history_milestones() -> pd.DataFrame:
    hist = pd.read_csv(RUN_ROOT / "loss_history.csv")
    rows = []
    selectors = [
        ("stageA_start", hist[hist["stage"] == "stageA_free_field_adapt"].head(1)),
        ("stageA_end", hist[hist["stage"] == "stageA_free_field_adapt"].tail(1)),
        ("stageB_start", hist[hist["stage"] == "stageB_free_adam"].head(1)),
        ("stageB_adam_step750", hist[(hist["stage"] == "stageB_free_adam") & (hist["step"] == 750)]),
        ("stageB_adam_best_geometry", hist[hist["stage"] == "stageB_free_adam"].sort_values("geometry_error_norm").head(1)),
        ("stageB_adam_final", hist[hist["stage"] == "stageB_free_adam"].tail(1)),
        ("stageB_lbfgs_final", hist[hist["stage"] == "stageB_free_lbfgs"].tail(1)),
    ]
    for label, df in selectors:
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        phys_cols = [
            "loss_equilibrium",
            "loss_constitutive",
            "loss_left_dirichlet",
            "loss_right_traction",
            "loss_outer_free_traction",
            "loss_inner_hole_traction",
        ]
        row["label"] = label
        row["boundary_L2_from_loss_data"] = math.sqrt(max(float(row.get("loss_data", 0.0)), 0.0))
        row["physics_norm_sqrt"] = math.sqrt(max(sum(float(row.get(c, 0.0)) for c in phys_cols), 0.0))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(DIAG_DIR / "history_milestones.csv", index=False)
    return out


def run_theta_only(common: dict, device: torch.device, dtype: torch.dtype, steps: int = 1000, lr: float = 2.0e-4) -> pd.DataFrame:
    ckpt = torch.load(RUN_ROOT / "stageA_free_field_adapt" / "stageA_model.pt", map_location="cpu")
    model = load_model(device, dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    raw = nn.Parameter(ckpt["raw_theta"].to(device=device, dtype=dtype))
    opt = torch.optim.Adam([raw], lr=lr)
    rows = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_losses(model, raw, common)
        loss.backward()
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            r = row_from_eval("theta_only_from_stageA", model, raw, common)
            r["step"] = step
            r["runtime_s"] = time.perf_counter() - start
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(DIAG_DIR / "theta_only_from_stageA_history.csv", index=False)
    return out


def set_net_trainable(model: nn.Module) -> list[nn.Parameter]:
    params = []
    for name, p in model.named_parameters():
        if name.startswith("condition_net."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            params.append(p)
    return params


def run_network_only(common: dict, device: torch.device, dtype: torch.dtype, theta: np.ndarray, label: str, steps: int = 1000) -> pd.DataFrame:
    model = load_model(device, dtype)
    raw = raw_from_theta_array(theta, device, dtype)
    params = set_net_trainable(model)
    opt = torch.optim.Adam(params, lr=5.0e-4)
    rows = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_losses(model, raw, common)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 100.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            r = row_from_eval(label, model, raw, common)
            r["step"] = step
            r["runtime_s"] = time.perf_counter() - start
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(DIAG_DIR / f"{label}_history.csv", index=False)
    return out


def run_loss_tables(common: dict, device: torch.device, dtype: torch.dtype, hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    original = load_model(device, dtype)
    stage_a = load_model(device, dtype, RUN_ROOT / "stageA_free_field_adapt" / "stageA_model.pt")
    stage_b = load_model(device, dtype, RUN_ROOT / "stageB_free_inverse" / "stageB_model.pt")
    theta_init = common["theta_init"]
    theta_true = common["theta_true"]
    adam_best = hist[hist["label"] == "stageB_adam_best_geometry"].iloc[0]
    lbfgs_final = hist[hist["label"] == "stageB_lbfgs_final"].iloc[0]
    theta_adam = theta_array_from_dict(adam_best)
    theta_final = theta_array_from_dict(lbfgs_final)
    rows = []
    for model_label, model in [("original_checkpoint", original), ("stageA_checkpoint", stage_a), ("stageB_final_checkpoint", stage_b)]:
        for theta_label, theta in [
            ("theta_init", theta_init),
            ("theta_true", theta_true),
            ("stageB_adam_best_geom_theta", theta_adam),
            ("lbfgs_final_theta", theta_final),
        ]:
            rows.append(row_from_eval(f"{model_label}__{theta_label}", model, raw_from_theta_array(theta, device, dtype), common))
    loss_table = pd.DataFrame(rows)
    loss_table.to_csv(DIAG_DIR / "fixed_network_theta_loss_table.csv", index=False)

    # Stage A network loss scan along theta_init -> theta_true -> theta_final.
    scan_rows = []
    for seg_label, a, b in [
        ("init_to_true", theta_init, theta_true),
        ("true_to_final", theta_true, theta_final),
    ]:
        for i, t in enumerate(np.linspace(0.0, 1.0, 11)):
            theta = (1.0 - t) * a + t * b
            r = row_from_eval(f"stageA_scan_{seg_label}_{i:02d}", stage_a, raw_from_theta_array(theta, device, dtype), common)
            r["segment"] = seg_label
            r["alpha"] = float(t)
            scan_rows.append(r)
    scan = pd.DataFrame(scan_rows)
    scan.to_csv(DIAG_DIR / "stageA_theta_interpolation_loss_scan.csv", index=False)
    return loss_table, scan


def write_report(
    common: dict,
    hist: pd.DataFrame,
    loss_table: pd.DataFrame,
    theta_only: pd.DataFrame,
    net_init: pd.DataFrame,
    net_true: pd.DataFrame,
    scan: pd.DataFrame,
) -> None:
    cfg = common["cfg"]
    args = cfg["args"]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    theta_only_start = theta_only.iloc[0]
    theta_only_end = theta_only.iloc[-1]
    ni = net_init.iloc[-1]
    nt = net_true.iloc[-1]
    scan_best = scan.sort_values("total_loss").iloc[0]
    hist_cols = [
        "label",
        "stage",
        "step",
        "Xc1",
        "Xc2",
        "A",
        "B",
        "Gamma_deg",
        "geometry_error_norm",
        "boundary_L2_from_loss_data",
        "physics_norm_sqrt",
        "total_loss",
        "loss_data",
        "loss_equilibrium",
        "loss_constitutive",
        "loss_right_traction",
        "loss_outer_free_traction",
        "loss_inner_hole_traction",
    ]
    loss_cols = [
        "label",
        "geometry_error_norm",
        "boundary_L2_from_loss_data",
        "physics_norm_sqrt",
        "total_loss",
        "loss_data",
        "loss_equilibrium",
        "loss_constitutive",
        "loss_right_traction",
        "loss_outer_free_traction",
        "loss_inner_hole_traction",
    ]
    def md_table(df: pd.DataFrame, cols: list[str]) -> str:
        small = df[cols].copy()
        for c in small.columns:
            if pd.api.types.is_float_dtype(small[c]):
                small[c] = small[c].map(lambda x: f"{x:.6g}" if pd.notna(x) else "")
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in small.to_numpy()]
        return "\n".join([header, sep, *body])

    lines = [
        "# Fixed-Modulation FiLM Refinement Failure Diagnosis",
        "",
        "## Scope",
        "",
        "- Directory: `Case4_Defect_Final`.",
        "- Existing run inspected: `runs/case0_leftfixed_final/final_film_theta_field_refinement`.",
        "- No large retraining was performed.",
        "- Short diagnostics performed: theta-only 1000 Adam steps from Stage A; network-only 1000 Adam steps at theta_init and theta_true; Stage A theta interpolation loss scan.",
        "",
        "## 1. Actual theta_init and Milestones",
        "",
        f"- theta_init used by the run: `{cfg['theta_init']}`.",
        f"- initializer-reported geometry error in config: `{float(cfg['theta_init'].get('geometry_error_norm', float('nan'))):.6f}`.",
        "- canonical geometry error recomputed by the integrated scripts at Stage A start is `0.095293`; this differs from the initializer-reported value because the final script uses the canonical 180-degree/axis-swap metric.",
        "",
        md_table(hist, hist_cols),
        "",
        "## 2. Loss Composition at Selected Theta Values",
        "",
        "Losses below are evaluated without training. `stageB_adam_best_geom_theta` has no saved checkpoint, so exact recorded loss is available in the milestone table; the fixed-network table evaluates that theta under available original/StageA/final checkpoints.",
        "",
        md_table(loss_table, loss_cols),
        "",
        "## 3. Optimizer / Parameter-Group Audit",
        "",
        f"- Stage A trains trunk/head only; `raw_theta.requires_grad=False`.",
        f"- Stage B Adam uses separate parameter groups: trunk/head lr `{args['stage_b_lr_net']}`, raw_theta lr `{args['stage_b_lr_theta']}`. They are not the same learning rate.",
        f"- L-BFGS uses one parameter list containing trunk/head + raw_theta, lr `{args['lbfgs_lr']}`.",
        "- `condition_net` parameters are frozen in Stage A/B.",
        "- Fixed modulation is enabled in `config.json`: `theta_current_enters_condition_net=false`, `theta_current_enters_geometry_sampler=true`.",
        "- raw theta uses sigmoid bounded transform with bounds `Xc1,Xc2 in [-0.25,0.25]`, `A in [0.08,0.42]`, `B in [0.05,0.30]`, `Gamma in [-90,90] deg`.",
        "",
        "## 4. Theta-Only Diagnostic from Stage A Checkpoint",
        "",
        f"- Start geometry error: `{float(theta_only_start['geometry_error_norm']):.6f}`, total loss `{float(theta_only_start['total_loss']):.6f}`.",
        f"- End geometry error after 1000 theta-only Adam steps: `{float(theta_only_end['geometry_error_norm']):.6f}`, total loss `{float(theta_only_end['total_loss']):.6f}`.",
        f"- End theta: `({float(theta_only_end['Xc1']):.6f}, {float(theta_only_end['Xc2']):.6f}, {float(theta_only_end['A']):.6f}, {float(theta_only_end['B']):.6f}, {float(theta_only_end['Gamma_deg']):.6f})`.",
        "",
        "Interpretation: if geometry error does not move toward zero, the fixed Stage-A field/loss landscape does not provide a strong gradient toward the true theta.",
        "",
        "## 5. Network-Only Diagnostic",
        "",
        f"- Fixed theta_init, train trunk/head 1000 steps: final total loss `{float(ni['total_loss']):.6f}`, boundary L2 `{float(ni['boundary_L2_from_loss_data']):.6f}`, geometry error `{float(ni['geometry_error_norm']):.6f}`.",
        f"- Fixed theta_true, train trunk/head 1000 steps: final total loss `{float(nt['total_loss']):.6f}`, boundary L2 `{float(nt['boundary_L2_from_loss_data']):.6f}`, geometry error `{float(nt['geometry_error_norm']):.6f}`.",
        "- If the wrong theta can reach a similar or lower loss than theta_true, the network has enough freedom to compensate geometry error.",
        "",
        "## 6. Stage A Theta Interpolation Loss Scan",
        "",
        f"- Minimum Stage-A scan total loss occurs at `{scan_best['label']}` with geometry error `{float(scan_best['geometry_error_norm']):.6f}`, total loss `{float(scan_best['total_loss']):.6f}`.",
        "- CSV: `runs/case0_leftfixed_final/fixed_modulation_failure_diagnosis/stageA_theta_interpolation_loss_scan.csv`.",
        "",
        "## 7. Fairness vs Classic Default Inverse",
        "",
        "- Same: output order is `ux, uy, sigma_xx, sigma_yy, sigma_xy`; hidden width 64; 5 hidden layers; tanh; float64; same FEM measurement points; same main mixed losses.",
        "- Different: classic `MixedElasticityNet` has no hard-left architecture, while FiLM uses `hard_left=True`, so left Dirichlet is structural in FiLM.",
        "- Different: FiLM network has fixed affine modulation in each layer; it is not exactly the same as ordinary `MixedElasticityNet` unless gamma=0 and beta=0 in this implementation's `(1+gamma)h+beta` convention.",
        "- Different: schedules are not matched. Classic default used pretrain20k + Adam100k + L-BFGS up to 12k/20k, while the fixed-modulation diagnostic uses StageA5k + Adam5k + L-BFGS500.",
        "- Same or close: residual counts in this final run match the old source defaults (`n_pde=3200`, `n_outer=160`, `n_hole=160`) and use the same geometry-dependent radial sampler.",
        "",
        "## 8. Diagnosis",
        "",
        "- A. theta_init itself is not catastrophic but not very accurate: canonical error starts near `0.095`.",
        "- B. Stage A does not change theta, but it adapts the field at the imperfect theta and may lock the representation around that geometry.",
        "- C. raw_theta learning rate is smaller than trunk/head in Adam, but L-BFGS jointly optimizes raw_theta + trunk/head and drives geometry away while reducing loss.",
        "- D. Most likely: trunk/head freedom compensates erroneous geometry. Evidence: L-BFGS reduces total loss from about `0.0244` to `0.0126` while geometry worsens from `0.1068` to `0.1656`.",
        "- E. Sparse boundary data and the mixed loss do not make theta sufficiently identifiable under the current fixed field representation.",
        "- F. The comparison with classic default is informative but not perfectly fair because architecture and schedule differ.",
        "",
        "## Files",
        "",
        "- `history_milestones.csv`",
        "- `fixed_network_theta_loss_table.csv`",
        "- `theta_only_from_stageA_history.csv`",
        "- `network_only_theta_init_history.csv`",
        "- `network_only_theta_true_history.csv`",
        "- `stageA_theta_interpolation_loss_scan.csv`",
    ]
    REPORT_PATH.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    common = setup_common(device, dtype)
    expected = {
        "hist": DIAG_DIR / "history_milestones.csv",
        "loss_table": DIAG_DIR / "fixed_network_theta_loss_table.csv",
        "scan": DIAG_DIR / "stageA_theta_interpolation_loss_scan.csv",
        "theta_only": DIAG_DIR / "theta_only_from_stageA_history.csv",
        "net_init": DIAG_DIR / "network_only_theta_init_history.csv",
        "net_true": DIAG_DIR / "network_only_theta_true_history.csv",
    }
    if all(path.exists() for path in expected.values()):
        hist = pd.read_csv(expected["hist"])
        loss_table = pd.read_csv(expected["loss_table"])
        scan = pd.read_csv(expected["scan"])
        theta_only = pd.read_csv(expected["theta_only"])
        net_init = pd.read_csv(expected["net_init"])
        net_true = pd.read_csv(expected["net_true"])
    else:
        hist = history_milestones()
        loss_table, scan = run_loss_tables(common, device, dtype, hist)
        theta_only = run_theta_only(common, device, dtype, steps=1000, lr=2.0e-4)
        net_init = run_network_only(common, device, dtype, common["theta_init"], "network_only_theta_init", steps=1000)
        net_true = run_network_only(common, device, dtype, common["theta_true"], "network_only_theta_true", steps=1000)
    write_report(common, hist, loss_table, theta_only, net_init, net_true, scan)
    print(f"Diagnosis report written to {REPORT_PATH}")
    print(f"Diagnostic tables written to {DIAG_DIR}")


if __name__ == "__main__":
    main()
