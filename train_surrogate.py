import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from src.void_surrogate import make_model, load_dataset, SurrogateProblem
from src.optimization import CapturedLoss
from src.training import synchronize

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-tag", default="main")
    parser.add_argument("--tag", default="weighted")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--data-normalization", choices=["global", "relative"], default="relative")
    parser.add_argument("--data-weight", type=float, default=100.)
    args = parser.parse_args()
    folder = ROOT/"data"/"inverse"/args.dataset_tag
    config = json.loads((folder/"config.json").read_text())
    config["surrogate"].update(data_normalization=args.data_normalization, data_weight=args.data_weight)
    normalization = json.loads((folder/"normalization.json").read_text())
    steps = args.steps if args.steps is not None else config["surrogate"]["steps"]
    if steps < 1:
        parser.error("Training steps must be positive")
    config["surrogate"]["steps"] = steps
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    output = ROOT/"runs"/"inverse"/"surrogate"/args.tag
    if (output/"history.csv").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    train = load_dataset(folder, config, "train", device)
    validation = load_dataset(folder, config, "validation", device)
    model = make_model(config).to(device=device, dtype=torch.float64)
    problem = SurrogateProblem(config, normalization, train)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["surrogate"]["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=config["surrogate"]["lr"]*.1)
    actual = dict(config, dataset_tag=args.dataset_tag, steps=steps, normalization=normalization,
                  device=str(device), cuda_graph=device.type == "cuda" and not args.no_cuda_graph)
    (output/"config.json").write_text(json.dumps(actual, indent=2))
    environment = dict(torch=torch.__version__, python=platform.python_version(), device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu", parameters=sum(p.numel() for p in model.parameters()))
    (output/"environment.json").write_text(json.dumps(environment, indent=2))
    synchronize(device)
    start = time.perf_counter()
    captured = CapturedLoss(model, problem) if actual["cuda_graph"] else None
    best = float("inf")
    with (output/"history.csv").open("w", newline="") as history:
        writer = csv.DictWriter(history, fieldnames=["step", "seconds", "lr", "loss", "data", "potential", "constitutive", "boundary", "hole", "validation_sampled_u", "validation_boundary"])
        writer.writeheader()
        for step in range(1, steps+1):
            indices = torch.randint(len(train["names"]), (config["surrogate"]["batch_geometries"],), device=device)
            problem.batch(indices)
            if captured is None:
                optimizer.zero_grad(set_to_none=True)
                loss, _ = problem.loss(model)
                loss.backward()
            else:
                loss = captured()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite surrogate objective")
            optimizer.step()
            scheduler.step()
            if step == 1 or step % 500 == 0 or step == steps:
                with torch.no_grad():
                    loss, terms = problem.loss(model)
                    rows = problem.evaluate(model, validation)
                error = float(np.mean([r["u"] for r in rows]))
                boundary = float(np.mean([r["boundary"] for r in rows]))
                synchronize(device)
                elapsed = time.perf_counter()-start
                record = dict(step=step, seconds=elapsed, lr=scheduler.get_last_lr()[0], loss=float(loss),
                              validation_sampled_u=error, validation_boundary=boundary, **{k:float(v) for k,v in terms.items()})
                writer.writerow(record)
                history.flush()
                if error+boundary < best:
                    best = error+boundary
                    torch.save(dict(model=model.state_dict(), config=actual, step=step), output/"model_best.pt")
                print(f"surrogate {step}/{steps} validation_u={error:.5f} boundary={boundary:.5f} seconds={elapsed:.1f}", flush=True)
    synchronize(device)
    elapsed = time.perf_counter()-start
    torch.save(dict(model=model.state_dict(), config=actual, step=steps), output/"model_final.pt")
    metrics = dict(training_time_s=elapsed, validation_sampled_u=error, validation_boundary=boundary, best_validation_score=best, environment=environment)
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
