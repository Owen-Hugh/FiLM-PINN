import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


def plot_case(root, tag, case, target=None, film_tag=None):
    root = Path(root)
    arrays, histories, metrics, configs = {}, {}, {}, {}
    names = ["source"] if target == "source" else ["full", "film"] if case == "transfer" else ["xpinn", "film"]
    case_path = Path(case)/target if target is not None else Path(case)
    out = root/"figures"/case_path/tag
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        selected_tag = film_tag if name == "film" and film_tag is not None else tag
        folder = root/"runs"/case_path/name/selected_tag
        with np.load(folder/"fields.npz") as z:
            arrays[name] = {key:z[key].copy() for key in z.files}
        with (folder/"history.csv").open(newline="") as f:
            histories[name] = list(csv.DictReader(f))
        metrics[name] = json.loads((folder/"metrics.json").read_text())
        configs[name] = json.loads((folder/"config.json").read_text())
    fields = [("T", 0), ("u", 1), ("sigma", 2)] if case == "thermoelastic" else [("ux", 0), ("uy", 1), ("von_mises", 5)] if case == "transfer" else [("ux", 0), ("uy", 1), ("sigma_xx", 2), ("von_mises", 5)]
    ordinate = "t" if case == "thermoelastic" else "y"
    ncols = 1+2*len(names)
    base = arrays[names[0]]
    labels_by_name = {"xpinn":"XPINN", "film":"FiLM-PINN", "full":"Full warm-start", "source":"Source PINN"}
    if configs.get("film", {}).get("adapter_tail_layers", 0):
        labels_by_name["film"] = "FiLM + tail tuning"
    field_labels = {"T":r"$T$", "u":r"$u$", "sigma":r"$\sigma$", "ux":r"$u_x$", "uy":r"$u_y$", "sigma_xx":r"$\sigma_{xx}$", "von_mises":r"$\sigma_{\mathrm{VM}}$"}
    fig, axes = plt.subplots(len(fields), ncols, figsize=(3.4*ncols, (2.5 if case == "transfer" else 3)*len(fields)), constrained_layout=case != "transfer")
    if case == "transfer":
        fig.subplots_adjust(left=.045, right=.95, top=.92, bottom=.08, wspace=.62, hspace=.7)
    for row, (name, index) in enumerate(fields):
        reference = base["reference"][:, index]
        predictions = [arrays[key]["prediction"][:, index] for key in names]
        errors = [np.abs(pred-reference) for pred in predictions]
        max_error = max(np.max(e) for e in errors)
        data = [reference]+[field for pair in zip(predictions, errors) for field in pair]
        labels = ["FEM"]+[label for key in names for label in [labels_by_name[key], labels_by_name[key]+" absolute error"]]
        if case == "transfer":
            errors_by_name = {"source":"Source absolute error", "full":"Full absolute error", "film":"FiLM + tail error" if configs.get("film", {}).get("adapter_tail_layers", 0) else "FiLM absolute error"}
            labels = ["FEM"]+[label for key in names for label in [labels_by_name[key], errors_by_name[key]]]
        for col, (field, label) in enumerate(zip(data, labels)):
            ax = axes[row, col]
            kwargs = dict(cmap="viridis", vmin=reference.min(), vmax=reference.max())
            if col in (2, 4):
                kwargs = dict(cmap="magma", norm=PowerNorm(.5, vmin=0, vmax=max(max_error, 1.e-16)))
            im = ax.pcolormesh(base["x"], base[ordinate], field.reshape(base["x"].shape), shading="auto", rasterized=True, **kwargs)
            if case != "transfer":
                ax.axvline(.5 if case == "thermoelastic" else .8, lw=.8, ls="--", color="white")
            if case == "elasticity":
                ax.axhline(.7, lw=.8, ls="--", color="white")
            if case != "thermoelastic":
                ax.set_aspect("equal")
            ax.set(xlabel="x", ylabel=ordinate)
            ax.set_title(f"{label}\n{field_labels[name]}", fontsize=10)
            if case == "transfer":
                color_axis = make_axes_locatable(ax).append_axes("right", size="5%", pad=.06)
                fig.colorbar(im, cax=color_axis, format="%.2g")
            else:
                fig.colorbar(im, ax=ax, shrink=.8, format="%.2g")
    fig.savefig(out/"fields.png", dpi=180, bbox_inches="tight", pad_inches=.1)
    fig.savefig(out/"fields.pdf", dpi=180, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for name, color in zip(names, ["#296c9b", "#b84a38"]):
        rows = histories[name]
        adam = max([int(r["step"]) for r in rows if r["stage"] == "adam"] or [0])
        steps = [int(r["step"])+(adam if r["stage"] == "lbfgs" else 0) for r in rows]
        loss = [float(r["loss"]) for r in rows]
        axes[0].semilogy(steps, loss, label=labels_by_name[name], color=color)
        axes[1].semilogy([float(r["seconds"]) for r in rows], loss, label=labels_by_name[name], color=color)
    for ax, xlabel in zip(axes, ["Optimizer step", "Training time (s)"]):
        ax.set(xlabel=xlabel, ylabel="Physics loss")
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(out/"convergence.png", dpi=180)
    fig.savefig(out/"convergence.pdf")
    plt.close(fig)
    metric_keys = [name for name, _ in fields]+["training_time_s"]
    rows = [{"model":name, **{key:m[key] for key in metric_keys}} for name,m in metrics.items()]
    with (out/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_transfer(root, tag, target, film_tag=None):
    return plot_case(root, tag, "transfer", target, film_tag)
