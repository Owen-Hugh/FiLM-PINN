"""Independently score saved fields, reproduce the legacy metric and plot results."""
import csv
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiment import COLS,CASE0,observe,reference,geometry_error
from neural_field import ROOT,BASE,DATA,OLD,Grid,local_coords


def stats(x):
    x=np.array(x)
    return {k:float(f(x)) for k,f in [("mean",np.mean),("median",np.median),("max",np.max),("min",np.min)]}


def ids(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def curve(t):
    s=np.linspace(0,2*np.pi,241)
    c,d=np.cos(np.deg2rad(t[4])),np.sin(np.deg2rad(t[4]))
    a,b=t[2]*np.cos(s),t[3]*np.sin(s)
    return t[0]+c*a-d*b,t[1]+d*a+c*b


def figure_field(grid,case,out):
    import matplotlib.tri as mtri
    d=ROOT/"runs/neural_final"/case
    m=json.loads((d/"metrics.json").read_text())
    t,xy,truth=reference(case)
    pred=np.array(m["theta_pred"])
    with np.load(d/"field.npz") as z:
        pp,raw,u=z["xy"],z["raw_prior_final" if "raw_prior_final" in z else "raw_film_final"],z["u"]
    ix=grid.ids(pp)
    full=np.full((len(grid.xy),2),np.nan)
    full[grid.ids(xy)]=truth
    truth=full[ix]
    xi,eta=local_coords(grid.cent,pred)
    tri=grid.tri[xi*xi+eta*eta>1.]
    index=np.full(len(grid.xy),-1)
    index[ix]=np.arange(len(ix))
    tri=index[tri]
    tri=tri[np.isfinite(truth[tri]).all(axis=(1,2))]
    mesh=mtri.Triangulation(pp[:,0],pp[:,1],tri)
    fig,axs=plt.subplots(2,3,figsize=(11,6.6),layout="constrained")
    for j,label in enumerate(("ux","uy")):
        for k,(title,values) in enumerate([("FEM",truth),("Raw FiLM",raw),("Refined field",u)]):
            ax=axs[j,k]
            im=ax.tripcolor(mesh,np.nan_to_num(values[:,j]),shading="gouraud",cmap="viridis",
                            vmin=np.nanmin(truth[:,j]),vmax=np.nanmax(truth[:,j]))
            ax.set(title=f"{title}  |  {label}",aspect="equal",xticks=[],yticks=[])
            fig.colorbar(im,ax=ax,shrink=.78,format="%.3g")
    fig.savefig(out/"case0_field.png",dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9.5,4),layout="constrained")
    ax=axs[0]
    for title,v,color,ls in [("Initial",m["initial_theta"],"#777777",":"),("Recovered",pred,"#ad4c00","-"),("Reference",t,"#086879","--")]:
        ax.plot(*curve(v),label=title,color=color,ls=ls)
    s,_=observe(case)
    ax.scatter(*s.T,s=6,c="k",label="40 sensors")
    ax.set(xlim=(-.53,.53),ylim=(-.53,.53),aspect="equal",xlabel="x",ylabel="y",title="Case0 geometry")
    ax.legend(fontsize=8)
    h=m["history"]
    ax=axs[1]
    ax.semilogy([a["seconds"] for a in h],[geometry_error(np.array(a["theta"]),t) for a in h],".-",label="Geometry")
    ax.semilogy([a["seconds"] for a in h],[a["boundary_l2"] for a in h],".-",label="Boundary displacement")
    ax.axhline(.01,color="#777777",ls=":",label="Geometry limit")
    ax.set(xlabel="Online time (s)",ylabel="Error",title="Refinement history")
    ax.legend(fontsize=8)
    fig.savefig(out/"case0_geometry.png",dpi=180)
    plt.close(fig)


def main():
    sys.path.insert(0,str(OLD.parent/"Case4_Defect_Identification/Case0_Default_vs_FiLM_AlignedSchedule/scripts"))
    from run_aligned_schedule_compare import canonical_geometry_errors
    base=json.loads((BASE/"final_metrics.json").read_text())
    assert abs(geometry_error(np.array([base[k] for k in COLS]),np.array(CASE0))-base["geometry_error_norm"])<1.e-12
    grid=Grid()
    train=np.array([[float(r[k]) for k in COLS] for r in ids("theta_train.csv")])
    groups={"case0":["case0"],"archive":[r["theta_id"] for r in ids("theta_test.csv")],
            "locked":[f"locked_{i:02d}" for i in range(12)],"grid200":["case0_grid200"]}
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    rows=[]
    truths={}
    for group,names in groups.items():
        for name in names:
            d=ROOT/"runs/neural_final"/name
            m=json.loads((d/"metrics.json").read_text())
            theta,xy,u=reference(name)
            sensors,obs=observe(name)
            assert np.isfinite(u).all() and obs.shape==(40,2)
            assert not np.any(np.all(np.isclose(train,theta,rtol=0,atol=1.e-8),axis=1))
            if group!="grid200":
                assert tuple(theta) not in truths
                truths[tuple(theta)]=name
            p=np.array(m["theta_pred"])
            g=canonical_geometry_errors(p,theta)
            assert abs(m["geometry"]-g["geometry_error_norm"])<1.e-10
            with np.load(d/"field.npz") as z:
                ix=grid.ids(z["xy"])
                full=np.full((len(grid.xy),2),np.nan)
                full[ix]=z["u"]
                raw=full.copy()
                raw[ix]=z["raw_prior_final" if "raw_prior_final" in z else "raw_film_final"]
            probe=full[grid.ids(xy)]
            valid=np.isfinite(probe).all(axis=1)
            sensor_error=np.linalg.norm(full[grid.ids(sensors)]-obs)/np.linalg.norm(obs)
            field_error=np.linalg.norm(probe[valid]-u[valid])/np.linalg.norm(u[valid])
            assert abs(m["boundary"]-sensor_error)<1.e-11 and abs(m["fullfield"]-field_error)<1.e-11
            rows.append(dict(group=group,case=name,geometry=m["geometry"],boundary=sensor_error,
                             fullfield=field_error,raw_field=np.linalg.norm(raw[grid.ids(xy)][valid]-u[valid])/np.linalg.norm(u[valid]),
                             online_s=m["online_s"],angle_error_deg=g["angle_error_deg"],
                             common_nodes=sum(valid),ref_nodes=len(valid),initial_geometry=m["initial_geometry"],
                             rank=m["history"][-1]["trace_rank"],**dict(zip(COLS,p))))
    with (out/"per_case.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary={}
    for group in groups:
        records=[r for r in rows if r["group"]==group]
        summary[group]={key:stats([r[key] for r in records]) for key in ("geometry","boundary","fullfield","raw_field","online_s","initial_geometry")}
        summary[group].update(count=len(records),over_limit=sum(r["geometry"]>.01 for r in records),
                              worst_case=max(records,key=lambda r:r["geometry"])["case"])
    summary["baseline"]={k:base[k] for k in ("geometry_error_norm","runtime_seconds","boundary_relative_l2","fullfield_relative_l2")}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    figure_field(grid,"case0",out)
    fig,ax=plt.subplots(figsize=(8.4,4),layout="constrained")
    for group,color in [("archive","#246c84"),("locked","#ad4c00")]:
        vals=np.sort([r["geometry"] for r in rows if r["group"]==group])
        ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where="pre",label=f"{group} (n={len(vals)})",color=color)
    ax.axvline(.008,ls=":",color="0.4",label="Target 0.008")
    ax.axvline(.01,ls="--",color="0.25",label="Limit 0.01")
    ax.set(xlabel="Canonical geometry error",ylabel="Fraction at or below error",xlim=(0,max(.011,max(r["geometry"] for r in rows)*1.02)),ylim=(0,1.04))
    ax.legend()
    fig.savefig(out/"geometry_distribution.png",dpi=180)
    plt.close(fig)
    print(json.dumps({k:(summary[k]["count"],summary[k]["geometry"]) for k in groups},indent=2))


if __name__=="__main__":
    main()
