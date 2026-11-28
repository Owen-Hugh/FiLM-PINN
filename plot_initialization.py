import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np
import torch
from src.geometry import ellipse_level
from src.metrics import relative_l2
from src.networks import FieldNetwork
from src.void_fem import make_mesh
from plot_inverse import ellipse, save

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def predict(model, points, scale, batch=4096):
    result = []
    for start in range(0, len(points), batch):
        x = torch.as_tensor(points[start:start+batch], dtype=torch.float64)
        raw = model(x[None]+.5)[0]
        result.append((scale*(x[:, :1]+.5)*raw[:, :2]).numpy())
    return np.vstack(result)


def read_case(tag, case, folder):
    source = ROOT/"runs"/"inverse"/"initialization"/tag/case
    metrics = json.loads((source/"metrics.json").read_text())
    state = torch.load(source/"field_init.pt", map_location="cpu")
    config = state["config"]
    model = FieldNetwork("plain", [[0.]], config["hidden_dim"], config["num_layers"], 5).double()
    model.load_state_dict(state["model"])
    model.eval()
    dataset = ROOT/"data"/"inverse"/metrics["dataset_tag"]
    with np.load(dataset/("case0_reference.npz" if case == "case0" else case+".npz")) as z:
        nodes, elements, truth = z["nodes"].copy(), z["elements"].copy(), z["nodal_u"].copy()
        true_theta = z["theta"].copy()
    theta = np.asarray(metrics["theta"])
    mesh = make_mesh(theta, radial=32, per_side=64)
    prediction = predict(model, mesh.p.T, state["u_scale"])
    on_reference = predict(model, nodes, state["u_scale"])
    common = ellipse_level(nodes, theta) >= 1-1.e-10
    error = np.linalg.norm(on_reference-truth, axis=1)
    row = dict(case=case, **dict(zip(["xc", "yc", "a", "b", "angle_deg"], theta.tolist())),
               geometry_error=metrics["geometry_error"], boundary_relative_l2=metrics["boundary_relative_l2"],
               fullfield_common_relative_l2=relative_l2(on_reference[common], truth[common]),
               initialization_time_s=metrics["initialization_time_s"])
    np.savez_compressed(folder/(case+"_fields.npz"), nodes=nodes, elements=elements, true_theta=true_theta,
                        reference=truth, prediction=on_reference, common_solid=common, theta=theta,
                        prediction_nodes=mesh.p.T, prediction_elements=mesh.t.T, prediction_u=prediction)
    return dict(row=row, nodes=nodes, elements=elements, error=error, common=common,
                true_theta=true_theta, theta=theta, mesh=mesh, prediction=prediction)


def axes_style(ax, title):
    ax.set(xlim=(-.5, .5), ylim=(-.5, .5), aspect="equal", xlabel="x", ylabel="y")
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)


def draw_geometry(ax, case):
    for theta, style, color, label in [(case["true_theta"], "--", "black", "True"),
                                      (case["theta"], "-", "#b84a38", "FiLM")]:
        xy = ellipse(theta)
        ax.plot(xy[:, 0], xy[:, 1], ls=style, color=color, label=label)


def draw_field(ax, case, error, vmax):
    if error:
        tri = Triangulation(case["nodes"][:, 0], case["nodes"][:, 1], case["elements"])
        tri.set_mask(~case["common"][case["elements"]].all(axis=1))
        values = case["error"]
    else:
        tri = Triangulation(case["mesh"].p[0], case["mesh"].p[1], case["mesh"].t.T)
        values = np.linalg.norm(case["prediction"], axis=1)
    return ax.tripcolor(tri, values, shading="gouraud", rasterized=True,
                       cmap="magma" if error else "viridis", vmin=0, vmax=vmax)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="main")
    parser.add_argument("--dataset-tag", default="main")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = ROOT/"figures"/"inverse"/"initialization"/args.tag
    folder.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT/"data"/"inverse"/args.dataset_tag/"split.json").read_text())
    cases = {name:read_case(args.tag, name, folder) for name in ["case0"]+split["test"]}
    tests = [cases[name] for name in split["test"]]
    columns = min(5, len(tests))
    rows = (len(tests)+columns-1)//columns
    for kind in ["geometry", "displacement", "absolute_error"]:
        fig, axes = plt.subplots(rows, columns, figsize=(3.1*columns, 3.1*rows), squeeze=False, constrained_layout=True)
        error = kind == "absolute_error"
        vmax = max(float(case["error"][case["common"]].max()) if error else
                   float(np.linalg.norm(case["prediction"], axis=1).max()) for case in tests)
        im = None
        for i, ax in enumerate(axes.ravel()):
            if i >= len(tests):
                ax.set_visible(False)
                continue
            case = tests[i]
            axes_style(ax, f"Case {i+1}: {case['row']['case']}")
            if kind == "geometry":
                draw_geometry(ax, case)
                if i == 0:
                    ax.legend(fontsize=8, loc="lower left")
            else:
                im = draw_field(ax, case, error, vmax)
        if im is not None:
            fig.colorbar(im, ax=list(axes.ravel()), shrink=.8, label="Absolute displacement error" if error else "Displacement magnitude")
        save(fig, folder, "test_"+kind)
    case = cases["case0"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, title in zip(axes, ["Defect geometry", "FiLM displacement", "Absolute error vs FEM"]):
        axes_style(ax, title)
    draw_geometry(axes[0], case)
    axes[0].legend(fontsize=8)
    for ax, error in zip(axes[1:], [False, True]):
        vmax = float(case["error"][case["common"]].max()) if error else float(np.linalg.norm(case["prediction"], axis=1).max())
        fig.colorbar(draw_field(ax, case, error, vmax), ax=ax, shrink=.8, format="%.2g")
    save(fig, folder, "case0")
    metrics = [case["row"] for case in cases.values()]
    with (folder/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    main()
