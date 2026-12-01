"""Standalone forward-field refinement/inversion for the aligned 40 sensors."""
import argparse
import csv
import json
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from experiment import ZHANG_DEFAULT, film_boundary_initializer, invert, setup_library
from neural_field import FieldPrior, Grid, local_coords


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("observations",type=Path,help="physical x,y,ux,uy CSV in archived sensor order")
    parser.add_argument("output",type=Path)
    parser.add_argument("--initialization", choices=("library", "zhang-default", "film-boundary"), default="zhang-default")
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument("--control",action="store_true",help="zero prior and trigonometric trace readout")
    choice.add_argument("--mlp",action="store_true",help="use the trained concat displacement MLP")
    args=parser.parse_args()
    if args.initialization=="film-boundary" and (args.control or args.mlp):
        parser.error("film-boundary requires the FiLM field")
    start=perf_counter()
    torch.set_num_threads(1)
    with args.observations.open(encoding="utf-8-sig",newline="") as f:
        values=np.asarray([[float(row[k]) for k in ("x","y","ux","uy")] for row in csv.DictReader(f)])
    if values.shape!=(40,4) or not np.isfinite(values).all() or np.linalg.norm(values[:,2:])==0:
        raise ValueError("Expected 40 finite x,y,ux,uy rows with a nonzero displacement norm.")
    xy,u=values[:,:2],values[:,2:]
    grid=Grid()
    if args.mlp:
        from mlp_prior import MLPPrior
        prior=MLPPrior()
    else:
        prior=None if args.control else FieldPrior()
    library = setup_library() if args.initialization == "library" else None
    if library is not None:
        sensor_layout = library[2]
    else:
        # The aligned protocol assigns the four corners to bottom/top.
        mesh = grid.xy.reshape(grid.n + 1, grid.n + 1, 2)
        vertical = np.rint(np.linspace(1, grid.n - 1, 10)).astype(int)
        horizontal = np.rint(np.linspace(0, grid.n, 10)).astype(int)
        sensor_layout = np.vstack([mesh[0, vertical], mesh[-1, vertical],
                                   mesh[horizontal, 0], mesh[horizontal, -1]])
    # Also accept a permutation of the canonical sensor layout.
    order=grid.ids(xy)
    if len(order)!=40 or set(order)!=set(grid.ids(sensor_layout)) or not np.isfinite(u).all():
        raise ValueError("Expected the 40 distinct finite measurements of the aligned Case0 protocol.")
    perm=[np.flatnonzero(order==k)[0] for k in grid.ids(sensor_layout)]
    xy,u=xy[perm],u[perm]
    theta0=ZHANG_DEFAULT if args.initialization=="zhang-default" else None
    fit,init_s=None,0.
    if args.initialization=="film-boundary":
        tic=perf_counter()
        theta0,fit=film_boundary_initializer(prior,xy,u)
        init_s=perf_counter()-tic
    result=invert(xy,u,grid,prior,library,4,trace=True,multiscale=True,
                  initial_theta=theta0)
    theta=result["theta"]
    g,h=local_coords(grid.cent,theta)
    tri=grid.tri[g*g+h*h>1.]
    active,indices=np.unique(tri,return_inverse=True)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/"prediction.npz",theta=theta,xy=grid.xy[active],
                        triangles=indices.reshape(-1,3),u=result["u"][active],
                        raw_prior_at_final=prior(theta,grid.xy[active]) if prior else np.zeros((len(active),2)))
    summary=dict(initialization=args.initialization,theta=theta.tolist(),initial=result["start"].tolist(),
                 film_geometry_fit=fit,film_geometry_fit_s=init_s,solver_s=result["seconds"],online_s=init_s+result["seconds"],
                 elapsed_including_setup_export_s=perf_counter()-start,history=result["history"])
    (args.output/"prediction.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!="history"}),flush=True)


if __name__=="__main__":
    main()
