"""Time independent Case0 predictions, then score their saved outputs."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def score(folder):
    import numpy as np
    from experiment import geometry_error, observe, reference
    from neural_field import Grid
    m = json.loads((folder/"prediction.json").read_text())
    truth, xy, u = reference("case0")
    sensors, obs = observe("case0")
    grid = Grid()
    with np.load(folder/"prediction.npz") as z:
        field = np.full_like(grid.xy, np.nan)
        field[grid.ids(z["xy"])] = z["u"]
        sensor_u = field[grid.ids(sensors)]
        probe = field[grid.ids(xy)]
        common = np.isfinite(probe).all(axis=1)
    return dict(initial_geometry=geometry_error(np.array(m["initial"]), truth),
                geometry=geometry_error(np.array(m["theta"]), truth),
                theta=m["theta"], initial=m["initial"], common_nodes=int(common.sum()),
                reference_nodes=len(xy),
                boundary_l2=np.linalg.norm(sensor_u-obs)/np.linalg.norm(obs),
                field_l2=np.linalg.norm(probe[common]-u[common])/np.linalg.norm(u[common]),
                geometry_fit_s=m["film_geometry_fit_s"], refine_s=m["solver_s"], online_s=m["online_s"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT/"results/case0_initialization_comparison")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    methods = ["zhang-default", "film-boundary"]
    cases = []
    for i in range(args.repeats):
        for method in (methods[::-1] if i%2 else methods):
            folder = args.out/method/str(i+1)
            tic = perf_counter()
            subprocess.run([sys.executable, str(ROOT/"predict.py"), str(ROOT/"results/case0_sensors.csv"),
                            str(folder), "--initialization", method], env=env, check=True,
                           stdout=subprocess.DEVNULL)
            wall = perf_counter()-tic
            cases.append((method,folder,wall))
            print(f"{method} #{i+1} process wall {wall:.2f}s", flush=True)
    # Neither the reference geometry nor the FEM field is passed to predict.py.
    rows = {m:[] for m in methods}
    for method, folder, wall in cases:
        rows[method].append(dict(wall_s=wall,**score(folder)))
    medians = {key:{metric:median(row[metric] for row in values)
                    for metric in ("wall_s","geometry_fit_s","refine_s","online_s","initial_geometry",
                                   "geometry","boundary_l2","field_l2")} for key,values in rows.items()}
    (args.out/"comparison.json").write_text(json.dumps(dict(runs=rows,medians=medians),indent=2))
    print(json.dumps(medians,indent=2))


if __name__=="__main__":
    main()
