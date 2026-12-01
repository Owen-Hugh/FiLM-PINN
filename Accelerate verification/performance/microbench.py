"""Matched candidate replays: exact condensation and rank-three updates."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import torch
from scipy import sparse, linalg
from scipy.sparse.linalg import splu
from neural_field import Grid, FieldPrior, local_coords
from trace_field import NeuralTrace, radius_offset
from experiment import observe


def main():
    torch.set_num_threads(1)
    result = json.loads((HERE/'runs/full/1/metrics.json').read_text())
    anchor = np.array(result['anchors'][0])
    xy, _ = observe('case0')
    grid, prior = Grid(), FieldPrior()
    sensor = (grid.ids(xy)[:,None]*2+[0,1]).ravel()
    chart = NeuralTrace(grid, prior, anchor, sensor, multiscale=True)
    offset = radius_offset(grid.cent, anchor)
    uncertain = np.flatnonzero(np.abs(offset)<=chart.band)
    var = np.unique(grid.dofs[uncertain])
    shell = offset < max(.048,3*chart.band)
    port = np.intersect1d(np.unique(grid.tri[~shell]), np.unique(grid.tri[shell]))
    port = port[grid.xy[port,0]>-.5]
    ix = np.r_[var,(2*port[:,None]+[0,1]).ravel()]
    K0 = grid.assemble(offset>=-chart.band)
    active = (K0.diagonal()>1.e-9)&np.repeat(grid.xy[:,0]>-.5,2)
    active[ix] = False
    stable = np.flatnonzero(active)
    dim = len(grid.force)
    identity = sparse.csr_matrix((np.ones(len(stable)),(stable,np.arange(len(stable)))),shape=(dim,len(stable)))
    nodal = sparse.coo_matrix(chart.lift[ix])
    P = sparse.csr_matrix((nodal.data,(ix[nodal.row],nodal.col)),shape=(dim,chart.nred))
    W = sparse.hstack([identity,P],format='csr')
    loads = np.asarray(W.T@grid.force).ravel()
    def uncondensed(mask):
        # Identical trial space and active material cells. All far-field
        # unknowns remain in the matrix and are refactorized per candidate.
        keep = offset>=-chart.band
        keep[uncertain] = ~mask
        K = W.T@grid.assemble(keep)@W
        free = K.diagonal()>1.e-8
        v = np.zeros(W.shape[1])
        v[free] = splu(K[free][:,free].tocsc()).solve(loads[free])
        return np.asarray(W@v)
    def condensed(mask):
        return chart.u0+chart.lift@chart.solve(mask)
    candidates = [anchor, np.asarray(result['theta'])]
    for direction in (-1,1):
        for component in (0,1,2,3):
            t = anchor.copy()
            t[component] += direction*.0004
            if chart.valid(t):
                candidates.append(t)
    masks = [chart.mask(t) for t in candidates]
    measurements = []
    # Warm both implementations without including their warm-up in timings.
    condensed(masks[0]); uncondensed(masks[0])
    outputs = {}
    for rep in range(7):
        order = [('condensed',condensed),('uncondensed',uncondensed)]
        if rep%2: order.reverse()
        for name, fn in order:
            tic = perf_counter()
            outputs[name] = [fn(m) for m in masks]
            measurements.append(dict(repeat=rep+1,method=name,seconds=perf_counter()-tic,candidates=len(masks)))
    rel = [float(np.linalg.norm(a-b)/np.linalg.norm(a)) for a,b in zip(outputs['condensed'],outputs['uncondensed'])]

    mask = masks[0]
    selected = np.argsort(np.abs(radius_offset(chart.xy,anchor)))[:35]
    def rank_update():
        return chart.flip_responses(mask,selected)
    def refactor_each():
        K = chart.matrix(mask)
        K.flat[::len(K)+1] += 1.e-7
        base = chart.meas@linalg.cho_solve(linalg.cho_factor(K,check_finite=False),chart.f,check_finite=False)
        values = []
        for pos in selected:
            trial = K.copy()
            d = chart.dofs[pos]
            sign = 1 if mask[pos] else -1
            trial[np.ix_(d,d)] += sign*grid.ke[chart.element_type[pos]]
            w = linalg.cho_solve(linalg.cho_factor(trial,check_finite=False),chart.f,check_finite=False)
            values.append(chart.meas@w-base)
        return np.array(values)
    flip_times, responses = [], {}
    rank_update(); refactor_each()
    for rep in range(7):
        order = [('rank3',rank_update),('refactor_each',refactor_each)]
        if rep%2: order.reverse()
        for name, fn in order:
            tic=perf_counter(); responses[name]=fn()
            flip_times.append(dict(repeat=rep+1,method=name,seconds=perf_counter()-tic,proposals=len(selected)))
    discrepancy = np.linalg.norm(responses['rank3']-responses['refactor_each'])/np.linalg.norm(responses['refactor_each'])
    data = dict(condensation=measurements,full_field_relative_difference=rel,
                max_full_field_relative_difference=max(rel),condensed_dofs=chart.nred,
                uncondensed_dofs=W.shape[1],flip_updates=flip_times,
                flip_relative_difference=float(discrepancy),anchor=anchor.tolist(),
                notes=['Forward replay excludes basis/condensation setup and search; no cache hits.',
                       'Both use identical trial space, not a full FEM versus reduced approximation comparison.',
                       'Rank replay uses the same 35 flips and same 1e-7 regularization in both solvers.'])
    (HERE/'microbench.json').write_text(json.dumps(data,indent=2))
    assert max(rel)<1.e-7, max(rel)
    assert discrepancy<1.e-5, discrepancy
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
