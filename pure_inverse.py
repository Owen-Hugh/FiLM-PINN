import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from skfem import MeshTri
from src import pure_inverse_core as core
from src.geometry import ellipse_level
from src.metrics import geometry_error, relative_l2
from src.pure_inverse_initialization import import_field
from src.void_initializer import initialize_geometry
from src.void_surrogate import make_model
from src.void_fem import make_mesh
from src.optimization import CapturedLoss, CachedClosure
from src.pure_inverse_variational import PureInverseModel, PureVariationalProblem

ROOT = Path(__file__).resolve().parent


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def prepare_reference(config):
    folder = ROOT/"data/inverse/pure"
    path = folder/"reference.npz"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    problem = core.ProblemConfig(load_scale=config["load_scale"])
    full, measured, meta = core.solve_fem_reference(problem, config["fem_nx"], config["fem_ny"])
    mesh = MeshTri.init_tensor(np.linspace(-.5, .5, config["fem_nx"]+1), np.linspace(-.5, .5, config["fem_ny"]+1))
    center = mesh.p[:, mesh.t].mean(axis=1)
    removed = np.nonzero(core.inside_ellipse_np(center[0], center[1], core.THETA_TRUE))[0]
    mesh = mesh.remove_elements(removed).remove_unused_nodes()
    np.testing.assert_allclose(mesh.p.T, full[["x", "y"]].to_numpy(), rtol=0, atol=0)
    np.savez_compressed(path, nodes=mesh.p.T, elements=mesh.t.T,
                        nodal_u=full[["ux", "uy"]].to_numpy(), obs_x=measured[["x", "y"]].to_numpy(),
                        obs_u=measured[["ux", "uy"]].to_numpy(), theta=np.array(list(core.THETA_TRUE.values())))
    full.to_csv(folder/"fem_reference.csv", index=False)
    measured.to_csv(folder/"measurement_points.csv", index=False)
    save_json(folder/"checks.json", meta)
    return path


def theta_array(raw):
    result = core.theta_from_raw(raw).detach().cpu().numpy().copy()
    result[4] *= 180/np.pi
    return result


def initial_raw(theta, device):
    arguments = SimpleNamespace(**dict(zip(["init_Xc1", "init_Xc2", "init_A", "init_B", "init_Gamma"], theta)))
    return torch.nn.Parameter(core.init_raw_theta(arguments, device, torch.float64))


@torch.no_grad()
def predict(model, coords, device, scale, batch=4096):
    return np.vstack([model(torch.as_tensor(coords[start:start+batch], dtype=torch.float64, device=device))[0].cpu().numpy()/scale
                      for start in range(0, len(coords), batch)])


def train(args):
    config = json.loads((ROOT/"configs/inverse_pure.json").read_text())
    advanced = args.film_refinement != "original"
    if advanced and args.method != "film":
        raise ValueError("Variational refinement requires FiLM initialization")
    if advanced:
        settings_path = "inverse_pure_film_strong.json" if args.film_refinement == "strong" else "inverse_pure_film.json"
        settings = json.loads((ROOT/"configs"/settings_path).read_text())
        config["film"] = {key:settings[key] for key in ["pretrain", "adam", "lbfgs"]}
        config["film_refinement"] = settings
    if args.smoke:
        config["default"] = dict(pretrain=20, adam=20, lbfgs=5)
        config["film"] = dict(pretrain=20, adam=0, lbfgs=5)
        config.update(record_every=10, validation_every=20)
    output = ROOT/"runs/inverse/refinement"/args.tag/"case0"/args.method
    if output.exists():
        raise FileExistsError(output)
    reference = prepare_reference(config)
    with np.load(reference) as z:
        data = {key:z[key].copy() for key in z.files}
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    problem = core.ProblemConfig(load_scale=config["load_scale"])
    obs_xy = torch.as_tensor(data["obs_x"], dtype=torch.float64, device=device)
    obs_u = torch.as_tensor(data["obs_u"]*config["load_scale"], dtype=torch.float64, device=device)
    scales = dict(u=max(core.rmse_u(data["obs_u"]*config["load_scale"], np.zeros_like(data["obs_u"])), 1.e-6), stress=abs(problem.P0_train))
    initialization_time = 0.
    theta = [0., 0., .25, .25, 0.]
    if args.method == "default":
        model = core.MixedElasticityNet(config["hidden_dim"], config["num_layers"], scales["u"], scales["stress"]).to(device)
    else:
        sync(device)
        initialization_start = time.perf_counter()
        dataset = ROOT/"data/inverse/main"
        surrogate_config = json.loads((dataset/"config.json").read_text())
        normalization = json.loads((dataset/"normalization.json").read_text())
        field = make_model(surrogate_config).double().to(device)
        checkpoint = ROOT/"runs/inverse/surrogate"/config["surrogate_tag"]/"model_best.pt"
        field.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
        folded, initialized = initialize_geometry(field, data["obs_x"], data["obs_u"], surrogate_config,
                                                  normalization["u_scale"], surrogate_config["seed"]+1000)
        theta = initialized["theta"]
        model = import_field(folded, normalization["u_scale"]*config["load_scale"], normalization["stress_scale"]*config["load_scale"])
        sync(device)
        initialization_time = time.perf_counter()-initialization_start
        initialized["initialization_time_s"] = initialization_time
        save_json(output/"initialization.json", initialized)
        del field, folded
    raw = initial_raw(theta, device)
    base = core.sample_sobol(config["n_pde"], 2, config["seed"]+1, device, torch.float64)
    validation_base = core.sample_sobol(config["validation_points"], 2, config["seed"]+103, device, torch.float64)
    phi = 2*np.pi*torch.linspace(0., 1., config["n_hole"]+1, device=device)[:-1].reshape(-1, 1)
    outer = core.fixed_outer_points(problem, config["n_outer"], device, torch.float64)
    wrapped = PureInverseModel(model, raw)
    variational = PureVariationalProblem(problem, base, phi, outer, obs_xy, obs_u, scales, settings) if advanced else None
    actual = dict(config, method=args.method, solver="pure_inverse_pinn", initial_theta=theta,
                  hard_left_dirichlet=args.method == "film", model_u_scale=model.u_scale,
                  model_stress_scale=model.stress_scale, loss_scales=scales, device=str(device),
                  reference=str(reference.relative_to(ROOT)), reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                  core_sha256=hashlib.sha256((ROOT/"src/pure_inverse_core.py").read_bytes()).hexdigest())
    save_json(output/"config.json", actual)
    save_json(output/"environment.json", dict(torch=torch.__version__, device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                                              threads=1, dtype="float64", parameters=sum(p.numel() for p in model.parameters())+5))
    torch.save(dict(model=model.state_dict(), raw=raw.detach().cpu(), config=actual), output/"initial.pt")
    columns = ["stage", "step", "total_step", "seconds", "closure_calls", "loss", "objective", "physics", "observation",
               "xc", "yc", "a", "b", "angle_deg", "geometry_error"]
    calls, total_step = 0, 0
    times, completed, evaluations = {}, {}, []
    best_loss = float("inf")
    sync(device)
    start = time.perf_counter()
    print(json.dumps(dict(method=args.method, tag=args.tag, device=str(device), schedule=config[args.method], initial_theta=theta)), flush=True)
    with (output/"history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for stage, budget in config[args.method].items():
            if not budget:
                continue
            stage_start = time.perf_counter()
            satisfied = 0
            raw.requires_grad_(stage != "pretrain")
            parameters = list(model.parameters())+([raw] if raw.requires_grad else [])
            accelerated_adam = advanced and stage == "pretrain" and settings.get("pretrain_optimizer") == "adam"
            if accelerated_adam:
                optimizer = torch.optim.Adam(parameters, lr=config["lr_net"])
            elif advanced:
                optimizer = torch.optim.LBFGS(parameters, lr=settings["lbfgs_lr"], max_iter=1, history_size=50, line_search_fn="strong_wolfe",
                                              tolerance_grad=settings["tolerance_grad"], tolerance_change=settings["tolerance_change"])
            elif stage == "lbfgs":
                optimizer = torch.optim.LBFGS(parameters, lr=config["lbfgs_lr"], max_iter=1, history_size=50, line_search_fn="strong_wolfe")
            elif stage == "adam":
                optimizer = torch.optim.Adam([dict(params=model.parameters(), lr=config["lr_net"]), dict(params=[raw], lr=config["lr_theta"])])
            else:
                optimizer = torch.optim.Adam(parameters, lr=config["lr_net"])
            captured, cached = None, None
            if advanced:
                variational.data_weight = settings.get("pretrain_data_weight", 0.) if stage == "pretrain" else 1.
                captured = CapturedLoss(wrapped, variational) if device.type == "cuda" else None
            for step in range(1, budget+1):
                if advanced and not accelerated_adam and step > 1 and (step-1) % settings["block_steps"] == 0:
                    base.copy_(core.sample_sobol(config["n_pde"], 2, config["seed"]+1000+total_step, device, torch.float64))
                    optimizer = torch.optim.LBFGS(parameters, lr=settings["lbfgs_lr"], max_iter=1, history_size=50, line_search_fn="strong_wolfe",
                                                  tolerance_grad=settings["tolerance_grad"], tolerance_change=settings["tolerance_change"])
                    cached = None
                def closure():
                    nonlocal calls
                    if captured is not None:
                        value = captured()
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        value = variational.loss(wrapped)[0] if advanced else core.compute_losses(model, raw, problem, base, phi, outer, obs_xy, obs_u, scales)[0]
                        value.backward()
                    calls += 1
                    return value
                if accelerated_adam:
                    closure()
                    torch.nn.utils.clip_grad_norm_(parameters, 100.)
                    optimizer.step()
                elif advanced:
                    if cached is None:
                        cached = CachedClosure(parameters, closure)
                    optimizer.step(cached)
                elif stage == "lbfgs":
                    optimizer.step(closure)
                else:
                    loss = closure()
                    torch.nn.utils.clip_grad_norm_(parameters, 100.)
                    optimizer.step()
                    if stage == "adam":
                        loss_value = float(loss.detach())
                        if loss_value < best_loss:
                            best_loss = loss_value
                            torch.save(dict(model=model.state_dict(), raw=raw.detach().cpu(), config=actual), output/"best_loss.pt")
                total_step += 1
                if step == 1 or step % config["record_every"] == 0 or step == budget:
                    value, info = core.compute_losses(model, raw, problem, base, phi, outer, obs_xy, obs_u, scales)
                    if not torch.isfinite(value):
                        raise FloatingPointError("Non-finite inverse loss")
                    current = theta_array(raw)
                    boundary = relative_l2(predict(model, data["obs_x"], device, config["load_scale"]), data["obs_u"])
                    objective = float(variational.loss(wrapped)[0].detach()) if advanced else float(value.detach())
                    sync(device)
                    row = dict(stage=stage, step=step, total_step=total_step, seconds=time.perf_counter()-start,
                               closure_calls=calls, loss=float(value.detach()), objective=objective, physics=float((value-info["loss_data"]).detach()),
                               observation=boundary**2, geometry_error=geometry_error(current, data["theta"]),
                               **dict(zip(["xc", "yc", "a", "b", "angle_deg"], current.tolist())))
                    writer.writerow(row)
                    stream.flush()
                    del value, info
                validation_every = min(config["validation_every"], 1000) if stage == "lbfgs" else config["validation_every"]
                if step % validation_every == 0 or step == budget:
                    val, terms = core.compute_losses(model, raw, problem, validation_base, phi, outer, obs_xy, obs_u, scales)
                    physics = float((val-terms["loss_data"]).detach())
                    boundary = relative_l2(predict(model, data["obs_x"], device, config["load_scale"]), data["obs_u"])
                    sync(device)
                    evaluations.append(dict(stage=stage, step=step, total_step=total_step,
                                            seconds=time.perf_counter()-start, boundary_relative_l2=boundary,
                                            physics=physics, passed=boundary <= config["boundary_tolerance"] and physics <= config["physics_tolerance"]))
                    save_json(output/"validation.json", evaluations)
                    del val, terms
                    if args.method == "film":
                        early = config["film_early_stopping"]
                        passed = boundary <= early["pretrain_boundary"] and physics <= early["pretrain_physics"] if stage == "pretrain" else evaluations[-1]["passed"]
                        satisfied = satisfied+1 if passed else 0
                        if satisfied >= early["patience"]:
                            break
            sync(device)
            times[stage] = time.perf_counter()-stage_start
            completed[stage] = step
            torch.save(dict(model=model.state_dict(), raw=raw.detach().cpu(), config=actual), output/(stage+".pt"))
            print(json.dumps(dict(method=args.method, stage=stage, steps=step, seconds=times[stage])), flush=True)
            del captured, cached
    sync(device)
    elapsed = time.perf_counter()-start
    theta = theta_array(raw)
    predicted = predict(model, data["nodes"], device, config["load_scale"])
    obs_pred = predict(model, data["obs_x"], device, config["load_scale"])
    common = ellipse_level(data["nodes"], theta) >= 1-1.e-10
    mesh = make_mesh(theta, radial=64, per_side=128)
    np.savez_compressed(output/"fields.npz", nodes=data["nodes"], elements=data["elements"], reference=data["nodal_u"],
                        prediction=predicted, obs_x=data["obs_x"], obs_u=data["obs_u"], obs_prediction=obs_pred,
                        common_solid=common, theta=theta, true_theta=data["theta"], prediction_nodes=mesh.p.T,
                        prediction_elements=mesh.t.T, prediction_u=predict(model, mesh.p.T, device, config["load_scale"]))
    torch.save(dict(model=model.state_dict(), raw=raw.detach().cpu(), theta=theta.tolist(), config=actual), output/"model.pt")
    passes = [row for row in evaluations if row["passed"] and row["stage"] != "pretrain"]
    metrics = dict(solver="pure_inverse_pinn", theta=theta.tolist(), geometry_error=geometry_error(theta, data["theta"]),
                   boundary_relative_l2=relative_l2(obs_pred, data["obs_u"]),
                   fullfield_common_relative_l2=relative_l2(predicted[common], data["nodal_u"][common]),
                   fullfield_reference_nodes_relative_l2=relative_l2(predicted, data["nodal_u"]),
                   common_solid_nodes=int(common.sum()), reference_solid_nodes=len(common),
                   refinement_time_s=elapsed, initialization_time_s=initialization_time, online_time_s=elapsed+initialization_time,
                   stage_times_s=times, stage_steps=completed, closure_calls=calls, validation_physics=evaluations[-1]["physics"],
                   accuracy_criteria_passed=evaluations[-1]["passed"],
                   first_recorded_accuracy_time_s=passes[0]["seconds"]+initialization_time if passes else None,
                   reference_sha256=actual["reference_sha256"])
    fine = ROOT/"data/inverse/main/case0_reference.npz"
    if fine.exists():
        with np.load(fine) as z:
            mask = ellipse_level(z["nodes"], theta) >= 1-1.e-10
            high_pred = predict(model, z["nodes"][mask], device, config["load_scale"])
            metrics["fine_reference_common_relative_l2"] = relative_l2(high_pred, z["nodal_u"][mask])
            metrics["fine_reference_boundary_relative_l2"] = relative_l2(predict(model, z["obs_x"], device, config["load_scale"]), z["obs_u"])
    save_json(output/"metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["default", "film"], required=True)
    parser.add_argument("--tag", default="pure_strong")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--film-refinement", choices=["original", "variational", "strong"], default="strong")
    train(parser.parse_args())
