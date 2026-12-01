"""Independent synthetic measurements; labels kept separate from the inverse."""
import argparse
import sys
import numpy as np
from scipy.stats import qmc
from experiment import CASE0,COLS,observe
from neural_field import ROOT,OLD


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--locked",action="store_true")
    args=parser.parse_args()
    original=OLD.parent/"Case4_Defect_Identification/Case0_Default_vs_FiLM_AlignedSchedule/scripts/source_original"
    sys.path.insert(0,str(original))
    import run_case0_linear_elastic_elliptic_void_inverse as fem
    xy,_=observe("case0")
    designs=qmc.LatinHypercube(5,seed=11062026).random(12)
    params=qmc.scale(designs,[-.17,-.17,.20,.075,-70],[.17,.17,.38,.195,70])
    cases=[(f"fresh_{i:02d}",t,100) for i,t in enumerate(params)]
    cases.append(("case0_grid200",np.asarray(CASE0),200))
    if args.locked:
        design=qmc.LatinHypercube(5,seed=126031).random(40)
        pool=qmc.scale(design,[-.20,-.20,.18,.06,-75],[.20,.20,.42,.25,75])
        cases=[]
        for t in pool:
            c,s=np.cos(np.deg2rad(t[4])),np.sin(np.deg2rad(t[4]))
            gap=.5-max(abs(t[0])+np.hypot(t[2]*c,t[3]*s),abs(t[1])+np.hypot(t[2]*s,t[3]*c))
            if gap>=.03:
                cases.append((f"locked_{len(cases):02d}",t,100))
            if len(cases)==12:
                break
    for name,t,n in cases:
        f=ROOT/"blind"/name
        f.mkdir(parents=True,exist_ok=True)
        fem.THETA_TRUE=dict(zip(COLS,t))
        field,_,_=fem.solve_fem_reference(fem.ProblemConfig(),n,n)
        coords=field[["x","y"]].to_numpy()
        u=field[["ux","uy"]].to_numpy()
        ids=np.rint((coords+.5)*n).astype(int)
        lookup={tuple(key):i for i,key in enumerate(ids)}
        rows=[lookup[tuple(k)] for k in np.rint((xy+.5)*n).astype(int)]
        np.savetxt(f/"observations.csv",np.column_stack([xy,u[rows]]),delimiter=",",header="x,y,ux,uy",comments="",fmt="%.17g")
        np.savez_compressed(f/"reference.npz",theta=t,xy=coords,u=u,resolution=n)
        print(name,flush=True)


if __name__=="__main__":
    main()
