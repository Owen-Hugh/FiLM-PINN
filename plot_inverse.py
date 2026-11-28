import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.tri import Triangulation
import numpy as np
from src.geometry import ellipse_matrix

ROOT = Path(__file__).resolve().parent
COLORS = {"default":"#296c9b", "film":"#b84a38"}
LABELS = {"default":"Default", "film":"FiLM-initialized refinement"}


def ellipse(theta):
    phi = np.linspace(0, 2*np.pi, 401)
    return np.asarray(theta)[:2]+np.column_stack([np.cos(phi), np.sin(phi)])@ellipse_matrix(theta).T


def save(fig, folder, name):
    fig.savefig(folder/(name+".png"), dpi=180, bbox_inches="tight", pad_inches=.1)
    fig.savefig(folder/(name+".pdf"), bbox_inches="tight", pad_inches=.1)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="equilibrium")
    parser.add_argument("--case", default="case0")
    parser.add_argument("--default-tag")
    args = parser.parse_args()
    folder = ROOT/"figures"/"inverse"/args.tag/args.case
    folder.mkdir(parents=True, exist_ok=True)
    runs, histories, metrics, configs, validations = {}, {}, {}, {}, {}
    for method in ["default", "film"]:
        selected_tag = args.default_tag if method == "default" and args.default_tag else args.tag
        source = ROOT/"runs"/"inverse"/"refinement"/selected_tag/args.case/method
        with np.load(source/"fields.npz") as z:
            runs[method] = {k:z[k].copy() for k in z.files}
        with (source/"history.csv").open(newline="") as stream:
            histories[method] = list(csv.DictReader(stream))
        metrics[method] = json.loads((source/"metrics.json").read_text())
        configs[method] = json.loads((source/"config.json").read_text())
        validation_path = source/"validation.json"
        validations[method] = json.loads(validation_path.read_text()) if validation_path.exists() else []
    mechanics = configs["default"].get("solver") == "equilibrium_constrained"
    if mechanics != (configs["film"].get("solver") == "equilibrium_constrained"):
        raise ValueError("The two runs must use the same refinement solver")
    physics_key = "equilibrium_relative_residual" if mechanics else "physics"
    physics_label = "Normalized equilibrium residual" if mechanics else "Normalized physics loss"
    step_label = "Forward evaluation" if mechanics else "Optimizer step"
    truth = runs["default"]["true_theta"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), constrained_layout=True)
    for ax, method in zip(axes, ["default", "film"]):
        for theta, label, style, color in [(configs[method]["initial_theta"], "Initial", ":", "#777777"), (runs[method]["theta"], "Identified", "-", COLORS[method]), (truth, "True", "--", "black")]:
            xy = ellipse(theta)
            ax.plot(xy[:, 0], xy[:, 1], ls=style, color=color, label=label)
        ax.set(xlim=(-.5,.5), ylim=(-.5,.5), xlabel="x", ylabel="y", title=LABELS[method], aspect="equal")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=.15)
    save(fig, folder, "geometry")
    for horizontal, filename, label in [("total_step", "loss_history", step_label), ("seconds", "runtime_history", "Refinement time (s)")]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
        for method in ["default", "film"]:
            history = histories[method]
            x = [float(r[horizontal]) for r in history]
            axes[0].semilogy(x, [np.sqrt(float(r["observation"])) for r in history], color=COLORS[method], label=LABELS[method])
            training_label = LABELS[method]+(" (train)" if validations[method] else "")
            axes[1].semilogy(x, [float(r[physics_key]) for r in history], color=COLORS[method], label=training_label)
            if validations[method]:
                rows = validations[method]
                axes[1].semilogy([float(r[horizontal]) for r in rows], [float(r["physics"]) for r in rows],
                                 color=COLORS[method], ls="--", label=LABELS[method]+" (validation)")
            stage_names = list(dict.fromkeys(r["stage"] for r in history))[:-1] if mechanics else ["pretrain", "adam"]
            for stage in stage_names:
                subset = [float(r[horizontal]) for r in history if r["stage"].startswith(stage)]
                if subset:
                    for ax in axes:
                        ax.axvline(max(subset), color=COLORS[method], ls=":" if stage == "pretrain" else "--", lw=.8, alpha=.5)
        for ax, ylabel in zip(axes, ["Boundary displacement relative L2", physics_label]):
            ax.set(xlabel=label, ylabel=ylabel)
            ax.grid(alpha=.15)
            ax.legend(fontsize=8)
        save(fig, folder, filename)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for i, (ax, key) in enumerate(zip(axes.ravel(), ["xc", "yc", "a", "b", "angle_deg", "geometry_error"])):
        for method in ["default", "film"]:
            rows = histories[method]
            ax.plot([int(r["total_step"]) for r in rows], [float(r[key]) for r in rows], color=COLORS[method], label=LABELS[method])
        if i < 5:
            ax.axhline(truth[i], color="black", ls="--", lw=1)
        else:
            ax.set_yscale("log")
        ax.set(xlabel=step_label, ylabel=key)
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    save(fig, folder, "geometry_history")
    base = runs["default"]
    fig, axes = plt.subplots(3, 5, figsize=(17, 10), constrained_layout=True)
    field_labels = [r"$u_x$", r"$u_y$", r"$\|u\|$"]
    for row in range(3):
        truth_field = base["reference"][:, row] if row < 2 else np.linalg.norm(base["reference"], axis=1)
        predictions = [runs[m]["prediction"][:, row] if row < 2 else np.linalg.norm(runs[m]["prediction"], axis=1) for m in ["default", "film"]]
        errors = [np.abs(p-truth_field) for p in predictions]
        vmax = max(float(error[runs[m]["common_solid"]].max()) for error, m in zip(errors, ["default", "film"]))
        data = [truth_field, predictions[0], errors[0], predictions[1], errors[1]]
        labels = ["FEM", "Default", "Default absolute error", "FiLM-initialized refinement", "FiLM absolute error"]
        for column, (values, title) in enumerate(zip(data, labels)):
            ax = axes[row, column]
            tri = Triangulation(base["nodes"][:, 0], base["nodes"][:, 1], base["elements"])
            if column:
                method = "default" if column < 3 else "film"
                if column in [1, 3] and "prediction_nodes" in runs[method]:
                    candidate = runs[method]
                    tri = Triangulation(candidate["prediction_nodes"][:, 0], candidate["prediction_nodes"][:, 1], candidate["prediction_elements"])
                    values = candidate["prediction_u"][:, row] if row < 2 else np.linalg.norm(candidate["prediction_u"], axis=1)
                else:
                    tri.set_mask(~runs[method]["common_solid"][base["elements"]].all(axis=1))
            kwargs = dict(cmap="viridis", vmin=float(truth_field.min()), vmax=float(truth_field.max()))
            if column in [2, 4]:
                kwargs = dict(cmap="magma", norm=PowerNorm(.5, vmin=0, vmax=max(vmax, 1.e-16)))
            im = ax.tripcolor(tri, values, shading="gouraud", rasterized=True, **kwargs)
            ax.set(xlabel="x", ylabel="y", xlim=(-.5,.5), ylim=(-.5,.5), aspect="equal")
            ax.set_title(title+"\n"+field_labels[row], fontsize=10)
            fig.colorbar(im, ax=ax, shrink=.75, format="%.2g")
    save(fig, folder, "fields")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    vector_errors = {method:np.linalg.norm(runs[method]["prediction"]-runs[method]["reference"], axis=1) for method in ["default", "film"]}
    vmax = max(float(vector_errors[method][runs[method]["common_solid"]].max()) for method in ["default", "film"])
    for ax, method in zip(axes, ["default", "film"]):
        data = runs[method]
        tri = Triangulation(data["nodes"][:, 0], data["nodes"][:, 1], data["elements"])
        tri.set_mask(~data["common_solid"][data["elements"]].all(axis=1))
        im = ax.tripcolor(tri, vector_errors[method], shading="gouraud", rasterized=True, cmap="magma", vmin=0, vmax=vmax)
        ax.set(xlabel="x", ylabel="y", xlim=(-.5, .5), ylim=(-.5, .5), aspect="equal", title=LABELS[method])
    fig.colorbar(im, ax=list(axes), shrink=.8, label=r"$\|u_{\mathrm{pred}}-u_{\mathrm{FEM}}\|$")
    save(fig, folder, "displacement_error")
    rows = []
    for method in ["default", "film"]:
        m = metrics[method]
        rows.append(dict(method=method, solver=m.get("solver", "inverse_pinn"), **dict(zip(["xc", "yc", "a", "b", "angle_deg"], m["theta"])),
                         geometry_error=m["geometry_error"], boundary_relative_l2=m["boundary_relative_l2"],
                         fullfield_common_relative_l2=m["fullfield_common_relative_l2"],
                         initialization_time_s=m["initialization_time_s"], refinement_time_s=m["refinement_time_s"], online_time_s=m["online_time_s"]))
    with (folder/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
