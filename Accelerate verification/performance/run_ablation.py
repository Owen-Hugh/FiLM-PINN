"""Independent Case0 ablations; production source and results are read-only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def worker(variant, output):
    import numpy as np
    import torch
    import experiment as ex
    from neural_field import FieldPrior, Grid, RitzField, local_coords
    from trace_field import NeuralTrace
    torch.set_num_threads(1)
    setup_start = perf_counter()
    xy, obs = ex.observe('case0')
    grid, prior = Grid(), FieldPrior()
    profile = {'coarse_field_s': 0., 'trace_setup_s': 0., 'trace_solve_s': 0.,
               'flip_s': 0., 'coarse_calls': 0, 'trace_solves': 0, 'flip_calls': 0}
    anchors = []
    original_shape, original_ellipse = ex.shape, ex.ellipse

    class TimedRitz(RitzField):
        def __call__(self, theta):
            tic = perf_counter()
            if variant == 'rebuild_operators':
                self.solid_reduced = (self.P.T @ grid.solid @ self.P).tocsr()
            u = super().__call__(theta)
            profile['coarse_field_s'] += perf_counter() - tic
            profile['coarse_calls'] += 1
            return u

    class TimedTrace(NeuralTrace):
        def __init__(self, *args, **kwargs):
            tic = perf_counter()
            super().__init__(*args, **kwargs)
            self.rebuild_args, self.rebuild_kwargs = args, kwargs
            anchors.append(self.anchor.tolist())
            profile['trace_setup_s'] += perf_counter() - tic

        def solve(self, mask):
            tic = perf_counter()
            if variant == 'rebuild_operators':
                # Same basis, mask, and solve, but recompute the invariant lift
                # and Schur complement on every uncached field evaluation.
                fresh = NeuralTrace(*self.rebuild_args, **self.rebuild_kwargs)
                w = fresh.solve(mask)
                self.calls += 1
            else:
                w = super().solve(mask)
            profile['trace_solve_s'] += perf_counter() - tic
            profile['trace_solves'] += 1
            return w

        def flip_responses(self, mask, selected):
            tic = perf_counter()
            out = super().flip_responses(mask, selected)
            profile['flip_s'] += perf_counter() - tic
            profile['flip_calls'] += 1
            return out

    ex.RitzField, ex.NeuralTrace = TimedRitz, TimedTrace
    if variant == 'polar_parameters':
        # Angle is scaled in radians to avoid a gratuitous degrees-vs-length
        # conditioning penalty. The unavoidable circular-angle degeneracy stays.
        ex.shape = lambda t: np.r_[np.asarray(t)[:4], np.deg2rad(t[4]) * .25]
        ex.ellipse = lambda p: np.r_[np.asarray(p)[:4], np.rad2deg(p[4] / .25)]
    if variant == 'no_local_search':
        def field_only(grid, prior, xy, observed, p, rng, multiscale=False):
            sensor = (grid.ids(xy)[:, None] * 2 + [0, 1]).ravel()
            chart = TimedTrace(grid, prior, ex.ellipse(p), sensor, multiscale=multiscale)
            return p, chart.field(ex.ellipse(p)), chart.calls, chart.rank
        ex.polish = field_only
    setup_s = perf_counter() - setup_start
    result = ex.invert(xy, obs, grid, prior, None, 4, seed=4401,
                       trace=True, multiscale=True, initial_theta=ex.ZHANG_DEFAULT)
    solver_s = result['seconds']
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'prediction.npz', theta=result['theta'], u=result['u'])
    prediction_export_s = perf_counter() - setup_start
    # Ground truth is loaded only after the inverse solve and prediction export.
    truth, coords, ref = ex.reference('case0')
    ids = grid.ids(coords)
    xi, eta = local_coords(grid.cent, result['theta'])
    material = np.unique(grid.tri[xi * xi + eta * eta > 1])
    common = np.isin(ids, material)
    boundary = float(np.linalg.norm(result['u'][grid.ids(xy)]-obs)/np.linalg.norm(obs))
    metrics = dict(variant=variant, initial=list(ex.ZHANG_DEFAULT), theta=result['theta'].tolist(),
                   geometry=ex.geometry_error(result['theta'], truth), boundary_l2=boundary,
                   field_l2=float(np.linalg.norm(result['u'][ids[common]]-ref[common])/np.linalg.norm(ref[common])),
                   common_nodes=int(common.sum()), reference_nodes=len(ref),
                   solver_s=solver_s, setup_s=setup_s, setup_solve_export_s=prediction_export_s,
                   history=result['history'], anchors=anchors, profile=profile,
                   seed=4401, grid_n=100, boundary_threshold=.002,
                   boundary_pass=boundary <= .002)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k:metrics[k] for k in ('variant','solver_s','geometry','boundary_l2','field_l2')}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=['full','rebuild_operators','polar_parameters','no_local_search'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.output)
        return
    files = [ROOT / name for name in ('experiment.py','neural_field.py','trace_field.py','predict.py')]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    metadata = dict(source_hashes=hashes, python=sys.version, platform=platform.platform(),
                    cpu=platform.processor(), threads=1, note='Case0 only; historical pure PINN not retrained.')
    (HERE / 'protocol.json').write_text(json.dumps(metadata, indent=2))
    variants = ['full','rebuild_operators','polar_parameters','no_local_search']
    rows = []
    for repeat in range(1, args.repeats + 1):
        order = variants if repeat % 2 else variants[::-1]
        for variant in order:
            folder = HERE / 'runs' / variant / str(repeat)
            tic = perf_counter()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',variant,
                            '--output',str(folder)],check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
            row = json.loads((folder / 'metrics.json').read_text())
            row.update(repeat=repeat, process_including_scoring_s=perf_counter()-tic)
            (folder / 'metrics.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
            (HERE / 'all_runs.json').write_text(json.dumps(rows,indent=2))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)] for p in files)
    print('Completed all runs; production source hashes unchanged.', flush=True)


if __name__ == '__main__':
    main()
