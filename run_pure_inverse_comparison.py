import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="pure_pinn")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--default-tag")
    parser.add_argument("--film-refinement", choices=["original", "variational", "strong"], default="original")
    args = parser.parse_args()
    folder = ROOT/"runs/inverse/refinement"/args.tag
    folder.mkdir(parents=True, exist_ok=True)
    for method in ["default", "film"]:
        source_tag = args.default_tag if method == "default" and args.default_tag else args.tag
        complete = ROOT/"runs/inverse/refinement"/source_tag/"case0"/method/"metrics.json"
        if complete.exists():
            print("Completed: "+method, flush=True)
            continue
        command = [sys.executable, "-B", "-u", "run_pure_inverse.py", "--method", method, "--tag", source_tag]
        if method == "film":
            command += ["--film-refinement", args.film_refinement]
        if args.smoke:
            command.append("--smoke")
        with (folder/(method+".log")).open("x") as log:
            start = time.perf_counter()
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"{method} exited with {process.returncode}; see {folder/(method+'.log')}")
        print(json.dumps(dict(method=method, process_wall_time_s=time.perf_counter()-start,
                              metrics=json.loads(complete.read_text()))), flush=True)
    suffix = ["--default-tag", args.default_tag] if args.default_tag else []
    subprocess.run([sys.executable, "-B", "plot_inverse.py", "--tag", args.tag, *suffix], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
