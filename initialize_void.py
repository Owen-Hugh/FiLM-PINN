import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from src.void_surrogate import make_model
from src.void_initializer import initialize_geometry
from src.metrics import geometry_error

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-tag", default="main")
    parser.add_argument("--surrogate-tag", default="weighted")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--case", default="case0")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    dataset = ROOT/"data"/"inverse"/args.dataset_tag
    config = json.loads((dataset/"config.json").read_text())
    if args.steps is not None:
        config["initializer"]["steps"] = args.steps
    normalization = json.loads((dataset/"normalization.json").read_text())
    checkpoint = ROOT/"runs"/"inverse"/"surrogate"/args.surrogate_tag/"model_best.pt"
    source = torch.load(checkpoint, map_location=device)
    field = make_model(config).double().to(device)
    field.load_state_dict(source["model"])
    cases = ["case0"]+json.loads((dataset/"split.json").read_text())["test"] if args.case == "all" else [args.case]
    for index, case in enumerate(cases):
        output = ROOT/"runs"/"inverse"/"initialization"/args.tag/case
        if (output/"field_init.pt").exists():
            raise FileExistsError(output)
        reference = dataset/("case0_reference.npz" if case == "case0" else case+".npz")
        with np.load(reference) as z:
            obs_x, obs_u, truth = z["obs_x"].copy(), z["obs_u"].copy(), z["theta"].copy()
        case_index = 0 if case == "case0" else int(case.rsplit("_", 1)[-1])+1
        plain, result = initialize_geometry(field, obs_x, obs_u, config, normalization["u_scale"], config["seed"]+case_index+1000)
        with torch.no_grad():
            plain.output.weight[:2].mul_(normalization["u_scale"]/.01)
            plain.output.bias[:2].mul_(normalization["u_scale"]/.01)
        output.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=plain.state_dict(), theta=result["theta"], raw=result["raw"], u_scale=.01,
                        stress_scale=normalization["stress_scale"], config=config), output/"field_init.pt")
        result.update(geometry_error=geometry_error(result["theta"], truth), dataset_tag=args.dataset_tag,
                      surrogate_tag=args.surrogate_tag, config=config)
        (output/"metrics.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(dict(case=case, theta=result["theta"], boundary_relative_l2=result["boundary_relative_l2"],
                              geometry_error=result["geometry_error"], initialization_time_s=result["initialization_time_s"])), flush=True)


if __name__ == "__main__":
    main()
