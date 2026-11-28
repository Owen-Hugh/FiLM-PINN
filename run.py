import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["reference", "train", "plot"])
    parser.add_argument("--case", choices=["thermoelastic", "elasticity", "transfer"], required=True)
    parser.add_argument("--model", choices=["xpinn", "film", "full", "source"], default="film")
    parser.add_argument("--target", choices=["source", "A", "B", "C", "D"], default="source")
    parser.add_argument("--source-tag", default="main")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--film-tag")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--adam-steps", type=int)
    parser.add_argument("--lbfgs-steps", type=int)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = json.loads((args.config if args.config is not None else ROOT/"configs"/(args.case+".json")).read_text())
    config["cuda_graph"] = not args.no_cuda_graph
    if args.case == "transfer":
        config.update(target=args.target, source_tag=args.source_tag)
        if args.target == "source":
            args.model = "source"
            config.update(adam_steps=config["source_adam_steps"], lbfgs_steps=config["source_lbfgs_steps"])
        elif args.model not in {"full", "film"}:
            parser.error("Transfer targets require --model full or film")
    elif args.model not in {"xpinn", "film"}:
        parser.error("This case requires --model xpinn or film")
    for key in ["adam_steps", "lbfgs_steps"]:
        value = getattr(args, key)
        if value is not None:
            if value < 0:
                parser.error("Training steps cannot be negative")
            config[key] = value
    if args.action == "reference":
        if args.case == "thermoelastic":
            from src.thermoelastic import make_reference
        elif args.case == "elasticity":
            from src.elasticity import make_reference
        else:
            from src.transfer import make_reference
        destination = ROOT/"data"/args.case
        if args.case == "transfer":
            destination = destination/args.target
        print(json.dumps(make_reference(config, destination), indent=2))
    elif args.action == "train":
        from src.training import train
        train(config, args.model, args.case, ROOT, args.tag, args.device)
    else:
        if args.case == "transfer":
            from src.plotting import plot_transfer
            plot_transfer(ROOT, args.tag, args.target, args.film_tag)
        else:
            from src.plotting import plot_case
            plot_case(ROOT, args.tag, args.case)


if __name__ == "__main__":
    main()
