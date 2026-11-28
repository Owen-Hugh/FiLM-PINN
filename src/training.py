import csv
import json
import platform
import time
from pathlib import Path
import torch
from . import thermoelastic, elasticity, transfer
from .optimization import CapturedLoss, CachedClosure


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def train(config, model_name, case, root, tag, device_name):
    module = {"thermoelastic":thermoelastic, "elasticity":elasticity, "transfer":transfer}[case]
    root = Path(root)
    case_path = Path(case)/config["target"] if case == "transfer" else Path(case)
    out = root/"runs"/case_path/model_name/tag
    history_exists = (out/"history.csv").exists() and len((out/"history.csv").read_text().splitlines()) > 1
    if (out/"model.pt").exists() or history_exists:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    device = torch.device(device_name if device_name != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    model = (module.make_model(config, model_name, root) if case == "transfer" else module.make_model(config, model_name)).to(device=device, dtype=torch.float64)
    problem_class = {"thermoelastic":thermoelastic.ThermalProblem, "elasticity":elasticity.ElasticProblem, "transfer":transfer.TransferProblem}[case]
    problem = problem_class(config, device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    config = dict(config, device=str(device), model=model_name)
    (out/"config.json").write_text(json.dumps(config, indent=2))
    info = dict(torch=torch.__version__, python=platform.python_version(), processor=platform.processor(),
                device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu", threads=1,
                parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=sum(p.numel() for p in parameters))
    (out/"environment.json").write_text(json.dumps(info, indent=2))
    columns = ["stage", "step", "closure_calls", "seconds", "loss", *problem.loss(model)[1].keys()]
    history_file = (out/"history.csv").open("w", newline="")
    writer = csv.DictWriter(history_file, fieldnames=columns)
    writer.writeheader()
    calls, cache_hits = 0, 0
    history = []
    synchronize(device)
    start = time.perf_counter()
    captured = CapturedLoss(model, problem) if config.get("cuda_graph", True) and device.type == "cuda" else None
    synchronize(device)
    setup_time = time.perf_counter()-start
    info["cuda_graph"] = captured is not None
    (out/"environment.json").write_text(json.dumps(info, indent=2))
    stage_times = {}
    for stage, budget in [("adam", config["adam_steps"]), ("lbfgs", config["lbfgs_steps"])]:
        if not budget:
            continue
        optimizer = (torch.optim.Adam(parameters, lr=config["adam_lr"]) if stage == "adam" else
                     torch.optim.LBFGS(parameters, lr=config["lbfgs_lr"], max_iter=1,
                                       history_size=50, line_search_fn="strong_wolfe", tolerance_grad=1.e-12,
                                       tolerance_change=1.e-14))
        stage_start = time.perf_counter()
        previous = None
        stale = 0
        best_window = float("inf")
        cached_closure = None
        for step in range(1, budget+1):
            def closure():
                nonlocal calls
                if captured is None:
                    optimizer.zero_grad(set_to_none=True)
                    problem.coords.grad = None
                    loss, terms = problem.loss(model)
                    loss.backward()
                else:
                    loss = captured()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                calls += 1
                return loss
            if stage == "adam":
                closure()
                optimizer.step()
            else:
                if config.get("cache_closure", False) and cached_closure is None:
                    cached_closure = CachedClosure(parameters, closure)
                optimizer.step(cached_closure if cached_closure is not None else closure)
            log = step == 1 or step % config["log_every"] == 0 or step == budget
            if log:
                loss, terms = problem.loss(model)
                current = float(loss.detach())
                synchronize(device)
                row = dict(stage=stage, step=step, closure_calls=calls, seconds=time.perf_counter()-start,
                           loss=current, **{k:float(v.detach()) for k, v in terms.items()})
                writer.writerow(row)
                history_file.flush()
                history.append(row)
                print(f"{model_name} {stage} {step}/{budget} loss={current:.4g} seconds={row['seconds']:.1f}", flush=True)
                early = config["early_stopping"]
                if step % early["window"] == 0:
                    improved = (best_window-current)/max(abs(best_window), 1.e-30) if previous is not None else float("inf")
                    stale = stale+1 if improved < early[stage+"_rtol"] else 0
                    best_window = min(best_window, current)
                    previous = current
                    if step >= early["min_steps"] and stale >= early["patience"]:
                        break
        synchronize(device)
        stage_times[stage] = time.perf_counter()-stage_start
        cache_hits += cached_closure.hits if cached_closure is not None else 0
        torch.save(dict(model=model.state_dict(), config=config, stage=stage, step=step), out/(stage+".pt"))
    synchronize(device)
    total = time.perf_counter()-start
    history_file.close()
    torch.save(dict(model=model.state_dict(), config=config), out/"model.pt")
    metrics = module.evaluate(problem, model, root/"data"/case_path/"reference.npz", out)
    metrics.update(training_time_s=total, stage_times_s=stage_times, setup_time_s=setup_time, closure_calls=calls,
                   final_loss=history[-1]["loss"] if history else None, environment=info, closure_cache_hits=cache_hits)
    (out/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics
