import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def execute(arguments, marker=None):
    if marker is not None and (ROOT/marker).exists():
        print(f"Completed: {marker}", flush=True)
        return
    subprocess.run([sys.executable, "-B", "-u", *arguments], cwd=ROOT, check=True)


def heterogeneous():
    for case, tag in [("thermoelastic", "standard"), ("elasticity", "quadrature")]:
        execute(["run.py", "reference", "--case", case], f"data/{case}/reference.npz")
        for model in ["xpinn", "film"]:
            command = ["run.py", "train", "--case", case, "--model", model, "--tag", tag]
            if case == "elasticity":
                command += ["--config", "configs/elasticity_quadrature.json"]
            else:
                command += ["--adam-steps", "7000", "--lbfgs-steps", "3000"]
            execute(command, f"runs/{case}/{model}/{tag}/metrics.json")
        execute(["run.py", "plot", "--case", case, "--tag", tag])


def transfer():
    for target in ["source", "A", "B", "C", "D"]:
        execute(["run.py", "reference", "--case", "transfer", "--target", target], f"data/transfer/{target}/reference.npz")
        tag = "dense" if target == "B" else "main"
        for model in (["source"] if target == "source" else ["full", "film"]):
            model_tag = "tail" if target == "B" and model == "film" else tag
            command = ["run.py", "train", "--case", "transfer", "--target", target, "--model", model, "--tag", model_tag]
            if target == "B":
                command += ["--config", f"configs/transfer_{model_tag}.json"]
            execute(command, f"runs/transfer/{target}/{model}/{model_tag}/metrics.json")
        plot = ["run.py", "plot", "--case", "transfer", "--target", target, "--tag", tag]
        if target == "B":
            plot += ["--film-tag", "tail"]
        execute(plot)


def inverse():
    execute(["generate_inverse_dataset.py"], "data/inverse/main/generation.json")
    execute(["train_surrogate.py"], "runs/inverse/surrogate/weighted/metrics.json")
    split = json.loads((ROOT/"data/inverse/main/split.json").read_text())
    for case in ["case0"]+split["test"]:
        execute(["initialize_void.py", "--case", case], f"runs/inverse/initialization/main/{case}/metrics.json")
    execute(["plot_initialization.py"])
    execute(["run_pure_inverse_comparison.py", "--tag", "pure_strong", "--default-tag", "pure_pinn", "--film-refinement", "strong"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["all", "heterogeneous", "transfer", "inverse"], default="all")
    args = parser.parse_args()
    for name, action in [("heterogeneous", heterogeneous), ("transfer", transfer), ("inverse", inverse)]:
        if args.suite in ["all", name]:
            action()


if __name__ == "__main__":
    main()
