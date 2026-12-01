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
SUMMARY = OUT_DIR / "theta_pred_film_vs_fem_pred_10cases_summary.csv"
THETA_COLUMNS = ["Xc1", "Xc2", "A", "B", "Gamma_deg"]


def import_source():
    spec = importlib.util.spec_from_file_location("theta_pred_fig_source", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["theta_pred_fig_source"] = module
    spec.loader.exec_module(module)
    return module


src = import_source()


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.8,
        }
    )


def plot_geometry(rows: list[dict], out_base: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(13.0, 5.4), constrained_layout=True)
    labels = [f"({chr(97 + i)}) Case {i + 1}" for i in range(10)]
    for ax, row, label in zip(axes.ravel(), rows, labels):
        true = row["theta_true"]
        pred = row["theta_pred"]
        ax.plot([-0.5, 0.5, 0.5, -0.5, -0.5], [-0.5, -0.5, 0.5, 0.5, -0.5], color="0.15", lw=1.0)
        xt, yt = src.ellipse_xy(true)
        xp, yp = src.ellipse_xy(pred)
        ax.plot(xt, yt, color="#1f77b4", lw=1.8, label="True" if row["case_id"] == "C01" else None)
        ax.plot(xp, yp, color="#d62728", lw=1.8, ls="--", label="Pred" if row["case_id"] == "C01" else None)
        ax.set_title(label)
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(-0.55, 0.55)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if row["case_id"] == "C01":
            ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88), borderaxespad=0.0, frameon=False, handlelength=2.2)
    fig.savefig(out_base.with_suffix(".png"), dpi=600)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def plot_field(rows: list[dict], field_key: str, out_base: Path) -> None:
    values = np.concatenate([row[field_key] for row in rows])
    vmax = max(float(np.nanpercentile(values, 98.0)), src.EPS)
    fig, axes = plt.subplots(2, 5, figsize=(13.0, 5.2), constrained_layout=True)
    labels = [f"({chr(97 + i)}) Case {i + 1}" for i in range(10)]
    mappable = None
    for ax, row, label in zip(axes.ravel(), rows, labels):
        xy = row["xy"]
        tri = row["tri"]
        triang = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
        mappable = ax.tripcolor(triang, row[field_key], shading="gouraud", cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(label)
        ax.set_aspect("equal")
        ax.set_xlim(-0.52, 0.52)
        ax.set_ylim(-0.52, 0.52)
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.86, pad=0.012)
    cb.ax.tick_params(labelsize=8, length=2.5, width=0.6)
    cb.outline.set_linewidth(0.6)
    fig.savefig(out_base.with_suffix(".png"), dpi=600)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    if not SUMMARY.exists():
        raise FileNotFoundError(SUMMARY)

    set_publication_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SUMMARY)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    model, _ = src.load_model(device, dtype)
    problem = src.core.ProblemConfig(load_scale=src.LOAD_SCALE)

    rows: list[dict] = []
    for _, rec in df.iterrows():
        theta_true = np.array([rec[f"{c}_true"] for c in THETA_COLUMNS], dtype=float)
        theta_pred = np.array([rec[f"{c}_pred"] for c in THETA_COLUMNS], dtype=float)
        fem_pred, tri = src.solve_fem_for_theta(theta_pred, problem, nx=80, ny=80)
        xy = fem_pred[["x", "y"]].to_numpy(float)
        fem_u = fem_pred[["ux", "uy"]].to_numpy(float)
        film_u = src.predict_u_train(model, theta_pred, xy, device, dtype) / src.LOAD_SCALE
        rows.append(
            {
                "case_id": rec["case_id"],
                "theta_true": theta_true,
                "theta_pred": theta_pred,
                "xy": xy,
                "tri": tri,
                "film_mag": np.sqrt(np.sum(film_u**2, axis=1)),
                "err_mag": np.sqrt(np.sum((film_u - fem_u) ** 2, axis=1)),
            }
        )

    keep = {
        "custom10_predicted_displacement_field_film_theta_pred_2x5.png",
        "custom10_predicted_displacement_field_film_theta_pred_2x5.pdf",
        "custom10_displacement_error_film_vs_fem_theta_pred_2x5.png",
        "custom10_displacement_error_film_vs_fem_theta_pred_2x5.pdf",
        "custom10_true_vs_pred_defect_geometry_2x5.png",
        "custom10_true_vs_pred_defect_geometry_2x5.pdf",
    }

    plot_field(rows, "film_mag", OUT_DIR / "custom10_predicted_displacement_field_film_theta_pred_2x5")
    plot_field(rows, "err_mag", OUT_DIR / "custom10_displacement_error_film_vs_fem_theta_pred_2x5")
    plot_geometry(rows, OUT_DIR / "custom10_true_vs_pred_defect_geometry_2x5")

    for path in OUT_DIR.iterdir():
        if path.is_file() and path.name not in keep:
            path.unlink()

    print(f"Saved publication figures to {OUT_DIR}")
    for name in sorted(keep):
        print(OUT_DIR / name)


if __name__ == "__main__":
    main()
