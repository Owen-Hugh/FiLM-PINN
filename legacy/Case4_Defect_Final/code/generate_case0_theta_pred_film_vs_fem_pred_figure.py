from __future__ import annotations

import importlib.util
import sys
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
SOURCE_SCRIPT = FINAL_ROOT / "code" / "generate_wide_mixed_theta_pred_film_vs_fem_pred_10cases.py"
OUT_DIR = FINAL_ROOT / "figures" / "theta_pred_film_vs_fem_pred_10cases"
THETA_TRUE = np.array([0.05, 0.10, 0.35, 0.15, -30.0], dtype=float)
THETA_COLUMNS = ["Xc1", "Xc2", "A", "B", "Gamma_deg"]


def import_source():
    spec = importlib.util.spec_from_file_location("theta_pred_case0_source", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["theta_pred_case0_source"] = module
    spec.loader.exec_module(module)
    return module


src = import_source()


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.8,
        }
    )


def boundary40_from_fem(fem: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    points = []
    values = []
    specs = [(0, "y"), (1, "y"), (2, "x"), (3, "x")]
    for bid, sort_col in specs:
        sub = fem[fem["boundary_id"] == bid].sort_values(sort_col)
        idx = np.linspace(0, len(sub) - 1, 10).round().astype(int)
        take = sub.iloc[idx]
        points.append(take[["x", "y"]].to_numpy(float))
        values.append(take[["ux", "uy"]].to_numpy(float))
    return np.vstack(points), np.vstack(values)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_publication_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    model, _ = src.load_model(device, dtype)
    problem = src.core.ProblemConfig(load_scale=src.LOAD_SCALE)

    fem_true, _ = src.solve_fem_for_theta(THETA_TRUE, problem, nx=80, ny=80)
    meas_xy, meas_u_phys = boundary40_from_fem(fem_true)
    theta_pred, inv = src.inverse_theta_from_boundary(
        model,
        meas_xy,
        meas_u_phys * src.LOAD_SCALE,
        device,
        dtype,
        seed=20260705 + 4000,
    )

    fem_pred, tri = src.solve_fem_for_theta(theta_pred, problem, nx=80, ny=80)
    xy = fem_pred[["x", "y"]].to_numpy(float)
    fem_u = fem_pred[["ux", "uy"]].to_numpy(float)
    film_u = src.predict_u_train(model, theta_pred, xy, device, dtype) / src.LOAD_SCALE
    film_mag = np.sqrt(np.sum(film_u**2, axis=1))
    err_mag = np.sqrt(np.sum((film_u - fem_u) ** 2, axis=1))
    field_l2 = src.relative_l2(film_u, fem_u)
    geom_err = src.geom_error(theta_pred, THETA_TRUE)

    tri_obj = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)

    ax = axes[0]
    ax.plot([-0.5, 0.5, 0.5, -0.5, -0.5], [-0.5, -0.5, 0.5, 0.5, -0.5], color="0.15", lw=1.0)
    xt, yt = src.ellipse_xy(THETA_TRUE)
    xp, yp = src.ellipse_xy(theta_pred)
    ax.plot(xt, yt, color="#1f77b4", lw=2.0, label="True")
    ax.plot(xp, yp, color="#d62728", lw=2.0, ls="--", label="Pred")
    ax.set_title("(a) Defect geometry")
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.90), borderaxespad=0.0, frameon=False, handlelength=2.3)

    ax = axes[1]
    im0 = ax.tripcolor(tri_obj, film_mag, shading="gouraud", cmap="viridis")
    ax.set_title("(b) FiLM displacement")
    ax.set_aspect("equal")
    ax.set_xlim(-0.52, 0.52)
    ax.set_ylim(-0.52, 0.52)
    ax.set_xticks([])
    ax.set_yticks([])
    cb0 = fig.colorbar(im0, ax=ax, shrink=0.86, pad=0.02)
    cb0.ax.tick_params(labelsize=8, length=2.5, width=0.6)
    cb0.outline.set_linewidth(0.6)

    ax = axes[2]
    im1 = ax.tripcolor(tri_obj, err_mag, shading="gouraud", cmap="viridis")
    ax.set_title("(c) Error vs FEM")
    ax.set_aspect("equal")
    ax.set_xlim(-0.52, 0.52)
    ax.set_ylim(-0.52, 0.52)
    ax.set_xticks([])
    ax.set_yticks([])
    cb1 = fig.colorbar(im1, ax=ax, shrink=0.86, pad=0.02)
    cb1.ax.tick_params(labelsize=8, length=2.5, width=0.6)
    cb1.outline.set_linewidth(0.6)

    png = OUT_DIR / "case0_theta_pred_film_vs_fem_pred_1x3.png"
    pdf = OUT_DIR / "case0_theta_pred_film_vs_fem_pred_1x3.pdf"
    fig.savefig(png, dpi=600)
    fig.savefig(pdf)
    plt.close(fig)

    summary = {
        "theta_true": {c: float(THETA_TRUE[i]) for i, c in enumerate(THETA_COLUMNS)},
        "theta_pred": {c: float(theta_pred[i]) for i, c in enumerate(THETA_COLUMNS)},
        "geometry_error_norm": float(geom_err),
        "boundary40_fit_L2_train": float(inv["best_start"]["loss"] ** 0.5),
        "film_vs_fem_theta_pred_field_L2": float(field_l2),
        "max_abs_error": float(np.max(err_mag)),
        "figure_png": str(png),
        "figure_pdf": str(pdf),
    }
    pd.DataFrame([summary]).to_json(OUT_DIR / "case0_theta_pred_film_vs_fem_pred_1x3_summary.json", orient="records", indent=2)
    print(summary)


if __name__ == "__main__":
    main()
