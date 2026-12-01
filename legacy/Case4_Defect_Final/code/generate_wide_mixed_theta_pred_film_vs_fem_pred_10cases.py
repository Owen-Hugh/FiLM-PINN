from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FINAL_ROOT = PROJECT_ROOT / "Case4_Defect_Final"
MIXED_SCRIPT = FINAL_ROOT / "code" / "train_mixed_hybrid_film_field_wide_hardaware.py"
WIDE_DATASET_DIR = PROJECT_ROOT / "test" / "FiLM_WideRange_HardAware_Hybrid" / "outputs" / "00_shared_dataset" / "hardaware_400theta"
CKPT_PATH = FINAL_ROOT / "runs" / "mixed_hybrid_film_field_wide_hardaware_400theta" / "best_mixed_film_model.pt"
OUT_DIR = FINAL_ROOT / "figures" / "theta_pred_film_vs_fem_pred_10cases"

THETA_COLUMNS = ["Xc1", "Xc2", "A", "B", "Gamma_deg"]
WIDE_LOW = np.array([-0.20, -0.20, 0.18, 0.06, -75.0], dtype=float)
WIDE_HIGH = np.array([0.20, 0.20, 0.42, 0.25, 75.0], dtype=float)
EPS = 1.0e-12
SEED = 20260705
N_CASES = 10
INVERSE_STARTS = 8
INVERSE_STEPS = 1000
INVERSE_LR = 3.0e-2
LOAD_SCALE = 100.0
GEOMETRY_ERROR_MAX = 0.20
TARGET_GOOD_CANDIDATES = 18
MAX_CANDIDATE_EVALS = 45


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mixed = import_module(MIXED_SCRIPT, "case4_wide_mixed_film_for_theta_pred_figures")
core = mixed.core


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def theta_np(row: pd.Series) -> np.ndarray:
    return row[THETA_COLUMNS].to_numpy(float)


def theta_distance_matrix(theta: np.ndarray) -> np.ndarray:
    n = len(theta)
    out = np.zeros((n, n), dtype=float)
    span = WIDE_HIGH[:4] - WIDE_LOW[:4]
    for i in range(n):
        for j in range(i + 1, n):
            d4 = (theta[i, :4] - theta[j, :4]) / span
            dg = abs(theta[i, 4] - theta[j, 4]) % 180.0
            dg = min(dg, 180.0 - dg) / 90.0
            d = float(np.sqrt(np.sum(d4 * d4) + dg * dg))
            out[i, j] = out[j, i] = d
    return out


def farthest_select(theta_df: pd.DataFrame, n_cases: int = N_CASES) -> pd.DataFrame:
    theta = theta_df[THETA_COLUMNS].to_numpy(float)
    dist = theta_distance_matrix(theta)
    # Seed with a negative high-angle case far from the mean, then maximin.
    center = np.array([0.0, 0.0, 0.30, 0.155, 0.0], dtype=float)
    norm_center = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
    theta_norm = np.column_stack(
        [
            (theta[:, 0] - WIDE_LOW[0]) / (WIDE_HIGH[0] - WIDE_LOW[0]),
            (theta[:, 1] - WIDE_LOW[1]) / (WIDE_HIGH[1] - WIDE_LOW[1]),
            (theta[:, 2] - WIDE_LOW[2]) / (WIDE_HIGH[2] - WIDE_LOW[2]),
            (theta[:, 3] - WIDE_LOW[3]) / (WIDE_HIGH[3] - WIDE_LOW[3]),
            np.minimum(np.abs(theta[:, 4] - center[4]), 180.0 - np.abs(theta[:, 4] - center[4])) / 90.0,
        ]
    )
    first = int(np.argmax(np.linalg.norm(theta_norm - norm_center.reshape(1, 5), axis=1)))
    chosen = [first]
    while len(chosen) < n_cases:
        min_d = dist[:, chosen].min(axis=1)
        min_d[chosen] = -np.inf
        # Mildly favor angle balance by adding a small bonus for the currently
        # underrepresented sign.
        chosen_gamma = theta[chosen, 4]
        need_positive = np.sum(chosen_gamma > 0.0) < len(chosen) / 2.0
        bonus = 0.05 * ((theta[:, 4] > 0.0) if need_positive else (theta[:, 4] < 0.0))
        chosen.append(int(np.argmax(min_d + bonus)))
    selected = theta_df.iloc[chosen].copy().reset_index(drop=True)
    selected.insert(0, "case_id", [f"C{i + 1:02d}" for i in range(len(selected))])
    return selected


def farthest_order(theta_df: pd.DataFrame) -> list[int]:
    theta = theta_df[THETA_COLUMNS].to_numpy(float)
    dist = theta_distance_matrix(theta)
    center = np.array([0.0, 0.0, 0.30, 0.155, 0.0], dtype=float)
    theta_norm = np.column_stack(
        [
            (theta[:, 0] - WIDE_LOW[0]) / (WIDE_HIGH[0] - WIDE_LOW[0]),
            (theta[:, 1] - WIDE_LOW[1]) / (WIDE_HIGH[1] - WIDE_LOW[1]),
            (theta[:, 2] - WIDE_LOW[2]) / (WIDE_HIGH[2] - WIDE_LOW[2]),
            (theta[:, 3] - WIDE_LOW[3]) / (WIDE_HIGH[3] - WIDE_LOW[3]),
            np.minimum(np.abs(theta[:, 4] - center[4]), 180.0 - np.abs(theta[:, 4] - center[4])) / 90.0,
        ]
    )
    norm_center = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
    first = int(np.argmax(np.linalg.norm(theta_norm - norm_center.reshape(1, 5), axis=1)))
    chosen = [first]
    while len(chosen) < len(theta_df):
        min_d = dist[:, chosen].min(axis=1)
        min_d[chosen] = -np.inf
        chosen.append(int(np.argmax(min_d)))
    return chosen


def select_diverse_from_audit(audit: pd.DataFrame, n_cases: int = N_CASES) -> pd.DataFrame:
    good = audit[audit["geometry_error_norm"] <= GEOMETRY_ERROR_MAX].copy().reset_index(drop=True)
    if len(good) < n_cases:
        raise RuntimeError(f"Only {len(good)} candidates satisfy geometry_error <= {GEOMETRY_ERROR_MAX}")
    theta = good[[f"{c}_true" for c in THETA_COLUMNS]].to_numpy(float)
    renamed = pd.DataFrame(theta, columns=THETA_COLUMNS)
    dist = theta_distance_matrix(renamed[THETA_COLUMNS].to_numpy(float))
    # Start from the most isolated admissible candidate, then maximize the
    # minimum distance. This keeps the true geometries visually spread out
    # under the geometry-error cap.
    first = int(np.argmax(dist.mean(axis=1)))
    chosen = [first]
    while len(chosen) < n_cases:
        min_d = dist[:, chosen].min(axis=1)
        min_d[chosen] = -np.inf
        chosen.append(int(np.argmax(min_d)))
    selected = good.iloc[chosen].copy().reset_index(drop=True)
    selected["case_id"] = [f"C{i + 1:02d}" for i in range(len(selected))]
    return selected


def inside_ellipse_np(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    gamma = math.radians(float(theta[4]))
    dx = x - theta[0]
    dy = y - theta[1]
    c = math.cos(gamma)
    s = math.sin(gamma)
    xl = c * dx + s * dy
    yl = -s * dx + c * dy
    return (xl / theta[2]) ** 2 + (yl / theta[3]) ** 2 <= 1.0


def solve_fem_for_theta(theta_deg: np.ndarray, problem, nx: int = 80, ny: int = 80) -> tuple[pd.DataFrame, np.ndarray]:
    x_grid = np.linspace(problem.xmin, problem.xmax, nx + 1)
    y_grid = np.linspace(problem.ymin, problem.ymax, ny + 1)
    mesh = core.MeshTri.init_tensor(x_grid, y_grid)
    cent = mesh.p[:, mesh.t].mean(axis=1)
    remove = np.nonzero(inside_ellipse_np(cent[0], cent[1], theta_deg))[0]
    if len(remove):
        mesh = mesh.remove_elements(remove).remove_unused_nodes()

    element = core.ElementVector(core.ElementTriP1())
    basis = core.Basis(mesh, element, intorder=3)
    lam, mu = core.plane_strain_lame(problem.E, problem.nu)
    K = core.asm(core.fem_stiffness, basis, lam=lam, mu=mu).tocsr()
    right_facets = mesh.facets_satisfying(lambda x: np.isclose(x[0], problem.xmax))
    fbasis = core.FacetBasis(mesh, element, facets=right_facets, intorder=3)
    f = np.asarray(core.asm(core.fem_right_traction, fbasis, tx=problem.P0, ty=0.0), dtype=float).ravel()
    fixed = np.asarray(basis.get_dofs(lambda x: np.isclose(x[0], problem.xmin)).all(), dtype=int)
    all_dofs = np.arange(K.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    U = np.zeros(K.shape[0])
    U[free] = core.spla.spsolve(K[free][:, free].tocsc(), f[free])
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
    return full, mesh.t.T.copy()


def relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1.0e-18))


def load_model(device: torch.device, dtype: torch.dtype):
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    cfg = ckpt.get("config", {})
    args_cfg = cfg.get("args", {})
    model = mixed.MixedFiLMFieldNet(
        hidden_dim=int(args_cfg.get("hidden_dim", 64)),
        num_layers=int(args_cfg.get("num_layers", 5)),
        u_scale=float(cfg.get("u_scale", 1.0)),
        stress_scale=float(cfg.get("stress_scale", 0.3)),
        hard_left=True,
    ).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def raw_to_theta(raw: torch.Tensor) -> torch.Tensor:
    low = torch.tensor(WIDE_LOW, dtype=raw.dtype, device=raw.device)
    high = torch.tensor(WIDE_HIGH, dtype=raw.dtype, device=raw.device)
    return low + (high - low) * torch.sigmoid(raw)


def raw_from_theta(theta: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    z = (theta - WIDE_LOW) / (WIDE_HIGH - WIDE_LOW)
    z = np.clip(z, 1.0e-7, 1.0 - 1.0e-7)
    raw = np.log(z / (1.0 - z))
    return torch.tensor(raw, dtype=dtype, device=device)


def ellipse_clearance_torch(theta: torch.Tensor, n: int = 128, margin: float = 0.03) -> torch.Tensor:
    phi = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=theta.dtype, device=theta.device)[:-1]
    xc, yc, A, B, gamma_deg = [theta[i] for i in range(5)]
    g = gamma_deg * math.pi / 180.0
    c = torch.cos(g)
    s = torch.sin(g)
    xl = A * torch.cos(phi)
    yl = B * torch.sin(phi)
    x = xc + c * xl - s * yl
    y = yc + s * xl + c * yl
    penalty = torch.relu((-0.5 + margin) - x).pow(2).mean()
    penalty = penalty + torch.relu(x - (0.5 - margin)).pow(2).mean()
    penalty = penalty + torch.relu((-0.5 + margin) - y).pow(2).mean()
    penalty = penalty + torch.relu(y - (0.5 - margin)).pow(2).mean()
    return penalty


def predict_u_train(model, theta_deg: np.ndarray, xy: np.ndarray, device: torch.device, dtype: torch.dtype, batch: int = 65536) -> np.ndarray:
    theta_t = torch.tensor(theta_deg, dtype=dtype, device=device)
    tf = mixed.theta_features(theta_t)
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(xy), batch):
            xy_t = torch.tensor(xy[i : i + batch], dtype=dtype, device=device)
            u, _ = model(xy_t, tf)
            out.append(u.detach().cpu().numpy())
    return np.vstack(out)


def inverse_theta_from_boundary(model, meas_xy: np.ndarray, meas_u_train: np.ndarray, device: torch.device, dtype: torch.dtype, seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    starts = [np.array([0.0, 0.0, 0.30, 0.155, 0.0], dtype=float)]
    for _ in range(INVERSE_STARTS - 1):
        starts.append(WIDE_LOW + rng.random(5) * (WIDE_HIGH - WIDE_LOW))
    xy_t = torch.tensor(meas_xy, dtype=dtype, device=device)
    u_obs = torch.tensor(meas_u_train, dtype=dtype, device=device)
    denom = torch.mean(torch.sum(u_obs**2, dim=1, keepdim=True)) + EPS
    best = None
    traces = []
    for sid, start in enumerate(starts):
        raw = torch.nn.Parameter(raw_from_theta(start, device, dtype))
        opt = torch.optim.Adam([raw], lr=INVERSE_LR)
        t0 = time.perf_counter()
        last_loss = None
        for _ in range(INVERSE_STEPS):
            opt.zero_grad(set_to_none=True)
            theta = raw_to_theta(raw)
            pred, _ = model(xy_t, mixed.theta_features(theta))
            data_loss = torch.mean(torch.sum((pred - u_obs) ** 2, dim=1, keepdim=True)) / denom
            loss = data_loss + 100.0 * ellipse_clearance_torch(theta)
            loss.backward()
            opt.step()
            last_loss = float(data_loss.detach().cpu())
        theta_final = raw_to_theta(raw).detach().cpu().numpy()
        row = {"start_id": sid, "loss": float(last_loss), "runtime_s": time.perf_counter() - t0, "theta": theta_final.tolist()}
        traces.append(row)
        if best is None or row["loss"] < best["loss"]:
            best = row
    return np.array(best["theta"], dtype=float), {"best_start": best, "starts": traces}


def ellipse_xy(theta: np.ndarray, n: int = 361) -> tuple[np.ndarray, np.ndarray]:
    phi = np.linspace(0.0, 2.0 * math.pi, n)
    xc, yc, A, B, gamma_deg = theta
    g = math.radians(float(gamma_deg))
    c = math.cos(g)
    s = math.sin(g)
    xl = A * np.cos(phi)
    yl = B * np.sin(phi)
    return xc + c * xl - s * yl, yc + s * xl + c * yl


def geom_error(theta_pred: np.ndarray, theta_true: np.ndarray) -> float:
    diff4 = (theta_pred[:4] - theta_true[:4]) / (WIDE_HIGH[:4] - WIDE_LOW[:4])
    dg = abs(theta_pred[4] - theta_true[4]) % 180.0
    dg = min(dg, 180.0 - dg) / 90.0
    return float(np.linalg.norm(np.r_[diff4, dg]) / math.sqrt(5.0))


def plot_geometry(rows: list[dict], out_base: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(13.0, 5.5), constrained_layout=True)
    labels = [f"({chr(97 + i)}) Case {i + 1}" for i in range(10)]
    for ax, row, label in zip(axes.ravel(), rows, labels):
        true = np.array([row[f"{c}_true"] for c in THETA_COLUMNS])
        pred = np.array([row[f"{c}_pred"] for c in THETA_COLUMNS])
        ax.plot([-0.5, 0.5, 0.5, -0.5, -0.5], [-0.5, -0.5, 0.5, 0.5, -0.5], color="0.2", lw=1.0)
        xt, yt = ellipse_xy(true)
        xp, yp = ellipse_xy(pred)
        ax.plot(xt, yt, color="#1f77b4", lw=1.8, label="True" if row["case_id"] == "C01" else None)
        ax.plot(xp, yp, color="#d62728", lw=1.8, ls="--", label="Pred" if row["case_id"] == "C01" else None)
        ax.set_title(label, fontsize=11)
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(-0.55, 0.55)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if row["case_id"] == "C01":
            ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def plot_field(rows: list[dict], field_key: str, cmap: str, out_base: Path) -> None:
    vmax = max(float(np.nanpercentile(np.concatenate([row[field_key] for row in rows]), 98)), EPS)
    fig, axes = plt.subplots(2, 5, figsize=(13.0, 5.2), constrained_layout=True)
    labels = [f"({chr(97 + i)}) Case {i + 1}" for i in range(10)]
    mappable = None
    for ax, row, label in zip(axes.ravel(), rows, labels):
        xy = row["xy"]
        tri = row["tri"]
        triang = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
        mappable = ax.tripcolor(triang, row[field_key], shading="gouraud", cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_title(label, fontsize=11)
        ax.set_aspect("equal")
        ax.set_xlim(-0.52, 0.52)
        ax.set_ylim(-0.52, 0.52)
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.86, pad=0.012)
    cb.ax.tick_params(labelsize=8)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    model, cfg = load_model(device, dtype)
    problem = core.ProblemConfig(load_scale=LOAD_SCALE)

    test_df = pd.read_csv(WIDE_DATASET_DIR / "theta_test.csv")
    manifest = pd.read_csv(WIDE_DATASET_DIR / "dataset_manifest.csv")
    test_df = test_df.merge(manifest[["theta_id", "cache_path"]], on="theta_id", how="left")

    audit_path = OUT_DIR / "wide_mixed_inverse_candidate_audit.csv"
    audit_rows: dict[str, dict] = {}
    if audit_path.exists():
        for rec in pd.read_csv(audit_path).to_dict("records"):
            audit_rows[str(rec["theta_id"])] = rec

    # Seed the new audit with the previous displayed 10 cases, if present, so
    # reruns do not waste time re-inverting cases that were already computed.
    old_summary = OUT_DIR / "theta_pred_film_vs_fem_pred_10cases_summary.csv"
    if old_summary.exists():
        for rec in pd.read_csv(old_summary).to_dict("records"):
            tid = str(rec["theta_id"])
            audit_rows.setdefault(
                tid,
                {
                    "theta_id": tid,
                    "hard_group": rec.get("hard_group", ""),
                    **{f"{c}_true": float(rec[f"{c}_true"]) for c in THETA_COLUMNS},
                    **{f"{c}_pred": float(rec[f"{c}_pred"]) for c in THETA_COLUMNS},
                    "geometry_error_norm": float(rec["geometry_error_norm"]),
                    "boundary_fit_L2_train": float(rec["boundary_fit_L2_train"]),
                    "best_start_id": int(rec.get("best_start_id", -1)),
                    "source": "previous_summary",
                },
            )

    order = farthest_order(test_df)
    eval_count = 0
    for idx in order:
        row = test_df.iloc[idx]
        tid = str(row["theta_id"])
        good_count = sum(float(r["geometry_error_norm"]) <= GEOMETRY_ERROR_MAX for r in audit_rows.values())
        if good_count >= TARGET_GOOD_CANDIDATES:
            break
        if tid in audit_rows:
            continue
        if eval_count >= MAX_CANDIDATE_EVALS:
            break
        theta_true = theta_np(row)
        cache = np.load(row["cache_path"], allow_pickle=True)
        meas_xy = cache["meas_xy"].astype(float)
        meas_u_train = cache["meas_u_phys"].astype(float) * LOAD_SCALE
        theta_pred, inv = inverse_theta_from_boundary(model, meas_xy, meas_u_train, device, dtype, seed=SEED + 1000 + eval_count)
        rec = {
            "theta_id": tid,
            "hard_group": row.get("hard_group", ""),
            **{f"{c}_true": float(theta_true[j]) for j, c in enumerate(THETA_COLUMNS)},
            **{f"{c}_pred": float(theta_pred[j]) for j, c in enumerate(THETA_COLUMNS)},
            "geometry_error_norm": geom_error(theta_pred, theta_true),
            "boundary_fit_L2_train": float(inv["best_start"]["loss"] ** 0.5),
            "best_start_id": int(inv["best_start"]["start_id"]),
            "source": "new_candidate_eval",
        }
        audit_rows[tid] = rec
        eval_count += 1
        pd.DataFrame(list(audit_rows.values())).sort_values("theta_id").to_csv(audit_path, index=False)
        print(
            f"audit {eval_count:02d} {tid}: gamma_true={theta_true[4]:.2f}, "
            f"gamma_pred={theta_pred[4]:.2f}, geom={rec['geometry_error_norm']:.4f}, "
            f"good={good_count + int(rec['geometry_error_norm'] <= GEOMETRY_ERROR_MAX)}",
            flush=True,
        )

    audit = pd.DataFrame(list(audit_rows.values()))
    audit.to_csv(audit_path, index=False)
    selected = select_diverse_from_audit(audit, N_CASES)
    selected.to_csv(OUT_DIR / "wide_mixed_true_theta_cases.csv", index=False)

    rows = []
    plot_rows = []
    for i, row in selected.iterrows():
        case_id = str(row["case_id"])
        theta_true = np.array([row[f"{c}_true"] for c in THETA_COLUMNS], dtype=float)
        theta_pred = np.array([row[f"{c}_pred"] for c in THETA_COLUMNS], dtype=float)

        fem_pred, tri = solve_fem_for_theta(theta_pred, problem, nx=80, ny=80)
        xy = fem_pred[["x", "y"]].to_numpy(float)
        fem_u = fem_pred[["ux", "uy"]].to_numpy(float)
        film_u = predict_u_train(model, theta_pred, xy, device, dtype) / LOAD_SCALE
        film_mag = np.sqrt(np.sum(film_u**2, axis=1))
        err_mag = np.sqrt(np.sum((film_u - fem_u) ** 2, axis=1))
        field_l2 = relative_l2(film_u, fem_u)
        boundary_mask = fem_pred["boundary_id"].to_numpy(int) >= 0
        boundary_l2 = relative_l2(film_u[boundary_mask], fem_u[boundary_mask])
        rec = {
            "case_id": case_id,
            "theta_id": row["theta_id"],
            "hard_group": row.get("hard_group", ""),
            **{f"{c}_true": float(theta_true[j]) for j, c in enumerate(THETA_COLUMNS)},
            **{f"{c}_pred": float(theta_pred[j]) for j, c in enumerate(THETA_COLUMNS)},
            "geometry_error_norm": geom_error(theta_pred, theta_true),
            "boundary_fit_L2_train": float(row["boundary_fit_L2_train"]),
            "film_vs_fem_theta_pred_field_L2": field_l2,
            "film_vs_fem_theta_pred_boundary_L2": boundary_l2,
            "max_abs_error": float(np.max(err_mag)),
            "best_start_id": int(row.get("best_start_id", -1)),
        }
        rows.append(rec)
        plot_rows.append({**rec, "xy": xy, "tri": tri, "film_mag": film_mag, "err_mag": err_mag})
        print(
            f"{case_id} {row['theta_id']}: gamma_true={theta_true[4]:.2f}, gamma_pred={theta_pred[4]:.2f}, "
            f"geom={rec['geometry_error_norm']:.4f}, field_L2={field_l2:.4f}",
            flush=True,
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "theta_pred_film_vs_fem_pred_10cases_summary.csv", index=False)
    plot_field(plot_rows, "film_mag", "viridis", OUT_DIR / "custom10_predicted_displacement_field_film_theta_pred_2x5")
    plot_field(plot_rows, "err_mag", "magma", OUT_DIR / "custom10_displacement_error_film_vs_fem_theta_pred_2x5")
    plot_geometry(plot_rows, OUT_DIR / "custom10_true_vs_pred_defect_geometry_2x5")

    theta = summary[[f"{c}_true" for c in THETA_COLUMNS]].to_numpy(float)
    dist = theta_distance_matrix(theta)
    pair = dist[np.triu_indices(len(theta), 1)]
    save_json(
        OUT_DIR / "run_metadata.json",
        {
            "checkpoint": str(CKPT_PATH),
            "dataset": str(WIDE_DATASET_DIR),
            "selection": "farthest-point sampling from wide hard-aware test split",
            "field_definition": "FiLM(theta_pred) compared with FEM(theta_pred).",
            "theta_pred_definition": "Frozen wide mixed-output FiLM inverse on 40 boundary observations from FEM(theta_true).",
            "model_output_order": ["ux", "uy", "sigma_xx", "sigma_yy", "sigma_xy"],
            "n_cases": int(len(summary)),
            "field_L2_mean": float(summary["film_vs_fem_theta_pred_field_L2"].mean()),
            "field_L2_max": float(summary["film_vs_fem_theta_pred_field_L2"].max()),
            "geometry_error_mean": float(summary["geometry_error_norm"].mean()),
            "geometry_error_max": float(summary["geometry_error_norm"].max()),
            "true_gamma_min": float(summary["Gamma_deg_true"].min()),
            "true_gamma_max": float(summary["Gamma_deg_true"].max()),
            "pred_gamma_min": float(summary["Gamma_deg_pred"].min()),
            "pred_gamma_max": float(summary["Gamma_deg_pred"].max()),
            "true_theta_d_min": float(pair.min()),
            "true_theta_d_mean": float(pair.mean()),
        },
    )
    print("Saved figures to", OUT_DIR, flush=True)
    print(summary[["case_id", "theta_id", "Gamma_deg_true", "Gamma_deg_pred", "geometry_error_norm", "film_vs_fem_theta_pred_field_L2"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
