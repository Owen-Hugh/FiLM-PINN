import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from src.geometry import sample_geometries, ellipse_level, ellipse_matrix, outer_points
from src.void_fem import solve_reference
from src.fem_utils import sample_tri_p1

ROOT = Path(__file__).resolve().parent


def data_points(theta, config, seed):
    rng = np.random.default_rng(seed)
    n = config["data_interior"]
    accepted = []
    count = 0
    while count < n:
        candidates = rng.uniform(-.5, .5, (max(2*n, 256), 2))
        keep = candidates[ellipse_level(candidates, theta) > 1]
        accepted.append(keep)
        count += len(keep)
    interior = np.vstack(accepted)[:n]
    phi = rng.uniform(0, 2*np.pi, config["data_near_hole"])
    unit = np.column_stack([np.cos(phi), np.sin(phi)])
    matrix = ellipse_matrix(theta)
    near = np.asarray(theta)[:2]+unit@matrix.T
    normal = np.linalg.solve(matrix, unit.T).T
    normal = normal/np.linalg.norm(normal, axis=1, keepdims=True)
    near = near+normal*rng.uniform(.001, .02, (len(phi), 1))
    return np.vstack([interior, near, outer_points(config["data_outer_per_side"])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="main")
    parser.add_argument("--train", type=int)
    parser.add_argument("--validation", type=int)
    parser.add_argument("--test", type=int)
    args = parser.parse_args()
    config = json.loads((ROOT/"configs/inverse.json").read_text())
    for name in ["train", "validation", "test"]:
        value = getattr(args, name)
        if value is not None:
            if value < 1:
                parser.error("Each split must contain at least one geometry")
            config["dataset"][name] = value
    folder = ROOT/"data"/"inverse"/args.tag
    folder.mkdir(parents=True, exist_ok=True)
    saved_config = folder/"config.json"
    if saved_config.exists() and json.loads(saved_config.read_text()) != config:
        raise ValueError("Dataset tag already has different settings")
    saved_config.write_text(json.dumps(config, indent=2))
    counts = config["dataset"]
    geometries = sample_geometries(sum(counts[name] for name in ["train", "validation", "test"]),
                                  config["seed"], config["theta_low"], config["theta_high"], config["clearance"])
    split, cases = {}, []
    start = time.perf_counter()
    u_scale = 0.
    index = 0
    for split_name in ["train", "validation", "test"]:
        split[split_name] = []
        for _ in range(counts[split_name]):
            name = f"case_{index:04d}"
            theta = geometries[index]
            path = folder/(name+".npz")
            if not path.exists():
                mesh, nodal_u, obs_x, obs_u, checks = solve_reference(theta, config["physics"], counts["radial"], counts["per_side"])
                points = data_points(theta, counts, config["seed"]+index+1)
                values, _ = sample_tri_p1(mesh, nodal_u, points.T)
                points, values = np.vstack([points, obs_x]), np.vstack([values, obs_u])
                np.savez_compressed(path, theta=theta, X=points, U=values, obs_x=obs_x, obs_u=obs_u,
                                    nodes=mesh.p.T, elements=mesh.t.T, nodal_u=nodal_u)
                (folder/(name+"_checks.json")).write_text(json.dumps(checks, indent=2))
            with np.load(path) as z:
                np.testing.assert_allclose(z["theta"], theta, rtol=0, atol=0)
                if split_name == "train":
                    u_scale = max(u_scale, float(np.abs(z["U"]).max()))
            split[split_name].append(name)
            cases.append(dict(case=name, split=split_name, theta=theta.tolist()))
            index += 1
            if index % 10 == 0 or index == len(geometries):
                print(f"FEM {index}/{len(geometries)} seconds={time.perf_counter()-start:.1f}", flush=True)
    split["cases"] = cases
    (folder/"split.json").write_text(json.dumps(split, indent=2))
    (folder/"normalization.json").write_text(json.dumps(dict(u_scale=u_scale, stress_scale=config["physics"]["traction"],
                                                           theta_low=config["theta_low"], theta_high=config["theta_high"]), indent=2))
    case0 = folder/"case0_reference.npz"
    if not case0.exists():
        mesh, u, obs_x, obs_u, checks = solve_reference(config["true_theta"], config["physics"], **config["reference"])
        np.savez_compressed(case0, theta=config["true_theta"], nodes=mesh.p.T, elements=mesh.t.T, nodal_u=u, obs_x=obs_x, obs_u=obs_u)
        (folder/"case0_checks.json").write_text(json.dumps(checks, indent=2))
    (folder/"generation.json").write_text(json.dumps(dict(geometries=len(geometries), execution_time_s=time.perf_counter()-start), indent=2))


if __name__ == "__main__":
    main()
