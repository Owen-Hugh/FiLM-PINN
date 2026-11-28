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
from src.geometry import theta_from_raw, ellipse_level
from src.metrics import geometry_error, relative_l2
from src.networks import FieldNetwork
from src.optimization import CapturedLoss, CachedClosure
from src.training import synchronize
from src.void_inverse import InverseModel, InverseProblem
from src.void_fem import make_mesh

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["default", "film"], required=True)
    parser.add_argument("--dataset-tag", default="main")
    parser.add_argument("--initialization-tag", default="main")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--case", default="case0")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--pretrain-steps", type=int)
    parser.add_argument("--pretrain-lbfgs-steps", type=int, default=0)
    parser.add_argument("--adam-steps", type=int)
    parser.add_argument("--lbfgs-steps", type=int)
    parser.add_argument("--data-weight", type=float, default=10.)
    parser.add_argument("--weak-weight", type=float, default=0.)
    parser.add_argument("--quadrature-order", type=int, default=0)
    parser.add_argument("--cache-closure", action="store_true")
    parser.add_argument("--boundary-consistency", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = ROOT/"data"/"inverse"/args.dataset_tag
    config = json.loads((dataset/"config.json").read_text())
    if args.data_weight <= 0 or args.weak_weight < 0 or args.quadrature_order < 0:
        parser.error("Invalid loss or quadrature setting")
    config["refinement"].update(data_weight=args.data_weight, weak_weight=args.weak_weight,
                                quadrature_order=args.quadrature_order, cache_closure=args.cache_closure,
                                boundary_consistency=args.boundary_consistency)
    if args.quadrature_order:
        config["refinement"]["pde_points"] = 4*args.quadrature_order**2
    for name in ["pretrain_steps", "pretrain_lbfgs_steps", "adam_steps", "lbfgs_steps"]:
        value = getattr(args, name)
        if value is not None:
            if value < 0:
                parser.error("Training steps cannot be negative")
            config["refinement"][name] = value
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config["seed"])
    reference_path = dataset/("case0_reference.npz" if args.case == "case0" else args.case+".npz")
    with np.load(reference_path) as z:
        obs_x, obs_u, truth_theta = z["obs_x"].copy(), z["obs_u"].copy(), z["theta"].copy()
        nodes, triangles, truth_u = z["nodes"].copy(), z["elements"].copy(), z["nodal_u"].copy()
    initialization_time = 0.
    field = None
    theta = config["default_theta"]
    if args.method == "film":
        init_dir = ROOT/"runs"/"inverse"/"initialization"/args.initialization_tag/args.case
        initial = torch.load(init_dir/"field_init.pt", map_location="cpu")
        theta = initial["theta"]
        field = FieldNetwork("plain", [[0.]], config["hidden_dim"], config["num_layers"], 5).double()
        field.load_state_dict(initial["model"])
        initialization_time = json.loads((init_dir/"metrics.json").read_text())["initialization_time_s"]
    model = InverseModel(config, theta, field).to(device=device, dtype=torch.float64)
    problem = InverseProblem(config, obs_x, obs_u, device)
    output = ROOT/"runs"/"inverse"/"refinement"/args.tag/args.case/args.method
    if (output/"history.csv").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    actual = dict(config, method=args.method, dataset_tag=args.dataset_tag, initialization_tag=args.initialization_tag,
                  device=str(device), cuda_graph=device.type == "cuda" and not args.no_cuda_graph,
                  initial_theta=theta, u_scale=problem.u_scale, stress_scale=problem.s_scale)
    (output/"config.json").write_text(json.dumps(actual, indent=2))
    settings = config["refinement"]
    stages = [("pretrain", settings["pretrain_steps"]), ("pretrain_lbfgs", settings["pretrain_lbfgs_steps"]),
              ("adam", settings["adam_steps"]), ("lbfgs", settings["lbfgs_steps"])]
    columns = ["stage", "step", "total_step", "seconds", "closure_calls", "loss", "equilibrium", "constitutive", "boundary", "hole", "observation", "admissibility", "weak_equilibrium", "physics", "xc", "yc", "a", "b", "angle_deg", "geometry_error"]
    synchronize(device)
    start = time.perf_counter()
    total_step, calls, cache_hits = 0, 0, 0
    times, completed = {}, {}
    with (output/"history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for stage, budget in stages:
            if not budget:
                continue
            stage_start = time.perf_counter()
            fixed_geometry = stage.startswith("pretrain")
            use_lbfgs = stage.endswith("lbfgs")
            model.raw.requires_grad_(not fixed_geometry)
            problem.data_weight = 0. if fixed_geometry else settings["data_weight"]
            parameters = [p for p in model.parameters() if p.requires_grad]
            if use_lbfgs:
                optimizer = torch.optim.LBFGS(parameters, lr=1., max_iter=1, history_size=50,
                                              line_search_fn="strong_wolfe", tolerance_grad=1.e-12, tolerance_change=1.e-14)
                scheduler = None
            else:
                groups = [dict(params=list(model.field.parameters()), lr=settings["lr_field"])]
                if not fixed_geometry:
                    groups.append(dict(params=[model.raw], lr=settings["lr_geometry"]))
                optimizer = torch.optim.Adam(groups)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, budget, eta_min=1.e-5)
            captured = CapturedLoss(model, problem) if actual["cuda_graph"] else None
            satisfied = 0
            cached_closure = None
            for step in range(1, budget+1):
                def closure():
                    nonlocal calls
                    if captured is None:
                        optimizer.zero_grad(set_to_none=True)
                        loss = problem.loss(model)[0]
                        loss.backward()
                    else:
                        loss = captured()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite inverse objective")
                    calls += 1
                    return loss
                if use_lbfgs:
                    if args.cache_closure and cached_closure is None:
                        cached_closure = CachedClosure(parameters, closure)
                    optimizer.step(cached_closure if cached_closure is not None else closure)
                else:
                    closure()
                    optimizer.step()
                    scheduler.step()
                total_step += 1
                if step == 1 or step % 200 == 0 or step == budget:
                    with torch.no_grad():
                        loss, terms = problem.loss(model)
                    theta_now = theta_from_raw(model.raw)
                    synchronize(device)
                    row = dict(stage=stage, step=step, total_step=total_step, seconds=time.perf_counter()-start,
                               closure_calls=calls, loss=float(loss), **{k:float(v) for k,v in terms.items()},
                               **dict(zip(["xc", "yc", "a", "b", "angle_deg"], theta_now.tolist())),
                               geometry_error=geometry_error(theta_now, truth_theta))
                    writer.writerow(row)
                    stream.flush()
                    print(f"{args.method} {stage} {step}/{budget} physics={row['physics']:.4g} boundary_L2={np.sqrt(row['observation']):.5g} seconds={row['seconds']:.1f}", flush=True)
                    if stage == "lbfgs":
                        satisfied = satisfied+1 if row["observation"] <= .002**2 and row["physics"] <= 3.e-5 else 0
                        if satisfied >= 3:
                            break
            synchronize(device)
            times[stage] = time.perf_counter()-stage_start
            completed[stage] = step
            cache_hits += cached_closure.hits if cached_closure is not None else 0
            torch.save(dict(model=model.state_dict(), config=actual, stage=stage, step=step), output/(stage+".pt"))
            del captured
    synchronize(device)
    elapsed = time.perf_counter()-start
    theta = theta_from_raw(model.raw)
    predictions = problem.predict(model, nodes)
    obs_prediction = problem.predict(model, obs_x)
    common = ellipse_level(nodes, theta) >= 1-1.e-10
    prediction_mesh = make_mesh(theta, radial=64, per_side=128)
    prediction_u = problem.predict(model, prediction_mesh.p.T)
    torch.save(dict(model=model.state_dict(), config=actual, theta=theta.tolist()), output/"model.pt")
    np.savez_compressed(output/"fields.npz", nodes=nodes, elements=triangles, reference=truth_u, prediction=predictions,
                        common_solid=common, theta=theta, true_theta=truth_theta, obs_x=obs_x, obs_u=obs_u, obs_prediction=obs_prediction,
                        prediction_nodes=prediction_mesh.p.T, prediction_elements=prediction_mesh.t.T, prediction_u=prediction_u)
    metrics = dict(theta=theta.tolist(), geometry_error=geometry_error(theta, truth_theta),
                   boundary_relative_l2=relative_l2(obs_prediction, obs_u),
                   fullfield_common_relative_l2=relative_l2(predictions[common], truth_u[common]),
                   common_solid_nodes=int(common.sum()), reference_solid_nodes=len(nodes),
                   refinement_time_s=elapsed, initialization_time_s=initialization_time,
                   online_time_s=elapsed+initialization_time, stage_times_s=times, stage_steps=completed, closure_calls=calls,
                   closure_cache_hits=cache_hits)
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
