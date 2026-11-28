import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from scipy.optimize import least_squares
from src.fem_utils import sample_tri_p1
from src.geometry import ellipse_level
from src.metrics import relative_l2, geometry_error
from src.void_mechanics import EquilibriumSolver, bounded_raw_from_theta, theta_from_bounded_raw
from src.void_surrogate import make_model, theta_features

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["default", "film"], required=True)
    parser.add_argument("--dataset-tag", default="main")
    parser.add_argument("--initialization-tag", default="main")
    parser.add_argument("--tag", default="equilibrium")
    parser.add_argument("--case", default="case0")
    parser.add_argument("--levels", default="16:32,32:64,64:128")
    parser.add_argument("--max-evaluations", type=int, default=25)
    args = parser.parse_args()
    levels = [tuple(map(int, item.split(":"))) for item in args.levels.split(",")]
    if not levels or any(len(level) != 2 or min(level) < 2 for level in levels) or args.max_evaluations < 1:
        parser.error("Invalid mesh or evaluation budget")
    torch.set_num_threads(1)
    dataset = ROOT/"data"/"inverse"/args.dataset_tag
    config = json.loads((dataset/"config.json").read_text())
    with np.load(dataset/("case0_reference.npz" if args.case == "case0" else args.case+".npz")) as z:
        obs_x, observed, truth_theta = z["obs_x"].copy(), z["obs_u"].copy(), z["theta"].copy()
        nodes, elements, reference = z["nodes"].copy(), z["elements"].copy(), z["nodal_u"].copy()
    initial_theta, initialization_time, prior = config["default_theta"], 0., None
    if args.method == "film":
        initial = json.loads((ROOT/"runs"/"inverse"/"initialization"/args.initialization_tag/args.case/"metrics.json").read_text())
        initial_theta, initialization_time = initial["theta"], initial["initialization_time_s"]
        state = torch.load(ROOT/"runs"/"inverse"/"surrogate"/initial["surrogate_tag"]/"model_best.pt", map_location="cpu")
        model = make_model(state["config"]).double().eval()
        model.load_state_dict(state["model"])
        scale = state["config"]["normalization"]["u_scale"]

        @torch.no_grad()
        def prior(theta, points):
            condition = theta_features(torch.as_tensor(theta, dtype=torch.float64)[None], state["config"])
            values = []
            for start in range(0, len(points), 4096):
                coords = torch.as_tensor(points[start:start+4096], dtype=torch.float64)
                raw_field = model(coords[None]+.5, condition)[0]
                values.append((scale*(coords[:, :1]+.5)*raw_field[:, :2]).numpy())
            return np.vstack(values)
    output = ROOT/"runs"/"inverse"/"refinement"/args.tag/args.case/args.method
    if (output/"metrics.json").exists() or (output/"history.csv").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    actual = dict(config, solver="equilibrium_constrained", method=args.method, initial_theta=initial_theta,
                  dataset_tag=args.dataset_tag, initialization_tag=args.initialization_tag,
                  levels=levels, max_evaluations=args.max_evaluations, sensitivity_step=2.e-5,
                  ftol=1.e-9, xtol=1.e-9, gtol=1.e-9)
    (output/"config.json").write_text(json.dumps(actual, indent=2))
    raw = bounded_raw_from_theta(initial_theta)
    normalization = max(float(np.linalg.norm(observed)), 1.e-20)
    history, stages = [], []
    start_time = time.perf_counter()
    for level_index, (radial, per_side) in enumerate(levels):
        stage_start = time.perf_counter()
        solver = EquilibriumSolver(config["physics"], obs_x, radial, per_side)
        stage = f"mesh_{radial}_{per_side}"
        count = 0
        if prior is not None and level_index == 0:
            solver.solve(theta_from_bounded_raw(raw), prior)

        def objective(value):
            nonlocal count
            theta = theta_from_bounded_raw(value)
            prediction = solver.solve(theta)
            residual = (prediction-observed).ravel()/normalization
            count += 1
            score = float(np.dot(residual, residual))
            row = dict(stage=stage, step=count, total_step=len(history)+1,
                       seconds=time.perf_counter()-start_time, loss=score, observation=score,
                       equilibrium_relative_residual=solver.equilibrium_residual,
                       **dict(zip(["xc", "yc", "a", "b", "angle_deg"], theta.tolist())))
            history.append(row)
            print(f"{args.method} {stage} {count} boundary_L2={np.sqrt(score):.6g} equilibrium={solver.equilibrium_residual:.3g} seconds={row['seconds']:.2f}", flush=True)
            return residual

        def derivative(value):
            return solver.jacobian(value, theta_from_bounded_raw)/normalization

        result = least_squares(objective, raw, jac=derivative, bounds=(-6., 6.), method="trf", x_scale="jac",
                               ftol=actual["ftol"], xtol=actual["xtol"], gtol=actual["gtol"], max_nfev=args.max_evaluations)
        raw = result.x
        stages.append(dict(stage=stage, radial=radial, per_side=per_side, evaluations=int(result.nfev),
                           jacobian_evaluations=int(result.njev), success=bool(result.success), message=result.message,
                           optimality=float(result.optimality), seconds=time.perf_counter()-stage_start,
                           assemblies=solver.assemblies, factorizations=solver.factorizations))
    theta = theta_from_bounded_raw(raw)
    solver.solve(theta)
    if prior is not None:
        solver.project(prior)
    elapsed = time.perf_counter()-start_time
    nodal_prediction = solver.displacement[solver.basis.nodal_dofs].T
    common = ellipse_level(nodes, theta) >= 1-1.e-10
    prediction = np.zeros_like(reference)
    prediction[common], _ = sample_tri_p1(solver.mesh, nodal_prediction, nodes[common].T, batch=4096)
    for row in history:
        candidate = [row[key] for key in ["xc", "yc", "a", "b", "angle_deg"]]
        row["geometry_error"] = geometry_error(candidate, truth_theta)
    with (output/"history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    np.savez_compressed(output/"fields.npz", nodes=nodes, elements=elements, reference=reference, prediction=prediction,
                        common_solid=common, theta=theta, true_theta=truth_theta, obs_x=obs_x, obs_u=observed,
                        obs_prediction=solver.observed, prediction_nodes=solver.mesh.p.T,
                        prediction_elements=solver.mesh.t.T, prediction_u=nodal_prediction)
    np.savez_compressed(output/"solution.npz", nodes=solver.mesh.p.T, elements=solver.mesh.t.T, theta=theta, raw=raw,
                        u=nodal_prediction, initial_u=solver.initial[solver.basis.nodal_dofs].T,
                        correction_u=solver.correction[solver.basis.nodal_dofs].T)
    metrics = dict(solver="equilibrium_constrained", theta=theta.tolist(), geometry_error=geometry_error(theta, truth_theta),
                   boundary_relative_l2=relative_l2(solver.observed, observed),
                   fullfield_common_relative_l2=relative_l2(prediction[common], reference[common]),
                   common_solid_nodes=int(common.sum()), reference_solid_nodes=len(nodes),
                   equilibrium_relative_residual=solver.equilibrium_residual, reaction_force=solver.reaction_force,
                   refinement_time_s=elapsed, initialization_time_s=initialization_time, online_time_s=elapsed+initialization_time,
                   stage_times_s={stage["stage"]:stage["seconds"] for stage in stages},
                   stage_steps={stage["stage"]:stage["evaluations"] for stage in stages}, stages=stages,
                   prior_correction_relative_norm=float(np.linalg.norm(solver.correction)/np.linalg.norm(solver.displacement)))
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
