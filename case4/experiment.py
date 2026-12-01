"""Run blind inversion using only the measured coordinates and displacements."""
import argparse
import csv
import json
from time import perf_counter
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.special import expit
from neural_field import BASE, DATA, ROOT, FieldPrior, Grid, RitzField, local_coords
from trace_field import NeuralTrace, central_ellipse, conic, conic_features, from_conic, feasible_center

COLS = ["Xc1","Xc2","A","B","Gamma_deg"]
CASE0 = [.05,.10,.35,.15,-30.]
ZHANG_DEFAULT = (0., 0., .25, .25, 0.)


def shape(theta):
    x,y,a,b,angle = theta
    g = np.deg2rad(2*angle)
    return np.array([x,y,(a+b)/2,(a-b)*np.cos(g)/2,(a-b)*np.sin(g)/2])


def ellipse(p):
    x,y,mean,c,s = p
    delta = np.hypot(c,s)
    return np.array([x,y,mean+delta,mean-delta,np.rad2deg(np.arctan2(s,c))/2])


def geometry_error(pred,true):
    values = []
    for a,b,g in [(pred[2],pred[3],pred[4]),(pred[3],pred[2],pred[4]+90)]:
        delta = np.r_[(pred[:2]-true[:2])/np.hypot(.5,.5),
                      (np.array([a,b])-true[2:4])/np.hypot(.34,.25),
                      ((g-true[4]+90)%180-90)/180]
        values.append(float(np.linalg.norm(delta)))
    return min(values)


def setup_library():
    with (DATA/"theta_train.csv").open() as f:
        rows = list(csv.DictReader(f))
    fields, shapes = [], []
    for row in rows:
        with np.load(DATA/"cache"/(row["theta_id"]+".npz")) as z:
            fields.append(z["meas_u_phys"].ravel())
            shapes.append(shape(z["theta"]))
            sensor = z["meas_xy"]
    return np.array(fields),np.array(shapes),sensor


def initializer(library, observed, xy):
    fields, shapes, sensor = library
    if not np.allclose(xy,sensor):
        raise ValueError("Training and query sensor protocols differ")
    u = observed.ravel()
    diff = (fields-u)/.003
    nearest = np.argsort(np.linalg.norm(diff,axis=1))[:35]
    x = np.column_stack([np.ones(len(nearest)),diff[nearest]])
    # Local affine inverse with a small ridge on slopes; labels are train-only.
    reg = np.diag(np.r_[0.,np.full(x.shape[1]-1,1.e-4)])
    p = np.linalg.solve(x.T@x+reg,x.T@shapes[nearest])[0]
    return p if admissible(p) else shapes[nearest[0]]


def admissible(p):
    x,y,a,b,g = ellipse(p)
    c,s = np.cos(np.deg2rad(g)),np.sin(np.deg2rad(g))
    return (b>.035 and a<.48 and abs(x)+np.hypot(a*c,b*s)<.496
            and abs(y)+np.hypot(a*s,b*c)<.496)


def film_boundary_initializer(prior, xy, observed, seed=4401):
    """Fit five parameters using only frozen FiLM sensor predictions."""
    low = np.array([-.20, -.20, .18, .06, -75.])
    span = np.array([.4, .4, .24, .19, 150.])
    norm = np.linalg.norm(observed)
    def residual(z):
        theta = low + span*z
        x,y,a,b,deg = theta
        c,s = np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
        gap = [.47-abs(x)-np.hypot(a*c,b*s), .47-abs(y)-np.hypot(a*s,b*c)]
        return np.r_[((prior(theta,xy)-observed)/norm).ravel(),10*np.minimum(gap,0)]
    def jacobian(z):
        # Fixed finite differences resolve the frozen float32 network's output.
        dz = .0005
        return np.column_stack([(residual(z+d)-residual(z-d))/(2*dz) for d in dz*np.eye(5)])
    rng = np.random.default_rng(seed)
    best = None
    trials = []
    for z in [np.full(5,.5), *rng.random((7,5))]:
        fit = least_squares(residual,z,jac=jacobian,bounds=(0.,1.),max_nfev=60)
        theta = low+span*fit.x
        err = float(np.linalg.norm(fit.fun[:-2]))
        valid = admissible(shape(theta)) and np.max(np.abs(fit.fun[-2:]))<=1.e-5
        trials.append(dict(theta=theta.tolist(),boundary_l2=err,feasible=bool(valid),nfev=fit.nfev))
        if valid and (best is None or err<best[0]):
            best = (err,theta,len(trials)-1)
    if best is None:
        raise ValueError("No feasible FiLM boundary fit among the eight starts.")
    return best[1],dict(seed=seed,best_start=best[2],boundary_l2=best[0],trials=trials)


def polish(grid,prior,xy,observed,p,rng,multiscale=False):
    sensors=(grid.ids(xy)[:,None]*2+[0,1]).ravel()
    chart=NeuralTrace(grid,prior,ellipse(p),sensors,multiscale=multiscale)
    target=observed.ravel()
    scale=np.linalg.norm(target)
    def resid(mask):
        return (chart.observe(mask)-target)/scale
    mask=chart.mask(ellipse(p))
    rr=resid(mask)
    # Coarse shape derivatives drive the first correction. A second model
    # below resolves the discontinuous response of individual cut triangles.
    for h in (.0017,.001,.00065,.00045):
        J=np.column_stack([(resid(chart.mask(ellipse(p+h*v)))-rr)/h for v in np.eye(5)])
        step=np.linalg.lstsq(J,-rr,rcond=1.e-4)[0]
        for factor in (1.,.65,1.3,.35):
            q=p+factor*step
            if not chart.valid(ellipse(q)):
                continue
            new=chart.mask(ellipse(q))
            v=resid(new)
            if np.linalg.norm(v)<np.linalg.norm(rr):
                p,mask,rr=q,new,v
                break
    origin=chart.anchor[:2]
    X=conic_features(chart.xy,origin)
    for radius in (.0022,.0014,.0009,.00065,.0005,.00035,.00025):
        q0=conic(ellipse(p),origin)
        # Gaussian perturbations in center & shape-tensor space correspond
        # locally to linear perturbations of the five conic coefficients.
        dq=np.column_stack([(conic(ellipse(p+.00001*v),origin)-q0)/.00001 for v in np.eye(5)])
        samples=q0[:,None]+radius*dq@rng.normal(size=(5,2400))
        cand=(X@samples<=1).T
        change=cand!=mask
        # Single triangle flips provide local displacement sensitivities.
        close=np.abs(X@q0-1) < np.linalg.norm(X@dq,axis=1)*radius*2.6
        use=~change[:,~close].any(axis=1)
        ids=np.flatnonzero(use & change.any(axis=1))
        if not len(ids):
            continue
        responses=chart.flip_responses(mask,close)/scale
        predicted=rr+change[ids][:,close]@responses
        best=np.linalg.norm(rr)
        checked=set()
        for pos in ids[np.argsort(np.linalg.norm(predicted,axis=1))]:
            key=np.packbits(cand[pos]).tobytes()
            if key in checked:
                continue
            checked.add(key)
            q=from_conic(samples[:,pos],origin)
            if chart.valid(q):
                v=resid(cand[pos])
                if np.linalg.norm(v)<best:
                    best=np.linalg.norm(v)
                    p,mask,rr=shape(q),cand[pos].copy(),v
            if len(checked)>=9:
                break
        if best<2.e-7:
            break
    theta=central_ellipse(chart,ellipse(p))
    # Adjacent conic classification cells can be narrower than a random step.
    # Enumerate one- and two-flip proposals, certify ellipse feasibility by LP.
    for _ in range(9):
        old=np.linalg.norm(rr)
        if old<1.e-7:
            break
        selected=np.argsort(np.abs(X@conic(theta,origin)-1))[:35]
        responses=chart.flip_responses(mask,selected)/scale
        ii,jj=np.triu_indices(len(selected),1)
        scores=np.r_[np.linalg.norm(rr+responses,axis=1),
                     np.linalg.norm(rr+responses[ii]+responses[jj],axis=1)]
        improvement=False
        for k in np.argsort(scores)[:20]:
            if scores[k]>=old*1.02:
                break
            k=int(k)
            ix=selected[[k]] if k<len(selected) else selected[[ii[k-len(selected)],jj[k-len(selected)]]]
            trial=mask.copy()
            trial[ix]=~trial[ix]
            candidate=feasible_center(chart,trial)
            if candidate is not None:
                v=resid(trial)
                if np.linalg.norm(v)<old:
                    mask,theta,rr=trial,candidate,v
                    improvement=True
                    break
        if not improvement:
            break
    # A discontinuous objective may trap a greedy search several cells from
    # a better fit. Relax the local mask and successively sharpen its interface.
    for attempt in range(5):
        old=np.linalg.norm(rr)
        if old<2.e-5:
            break
        p=shape(theta)
        q0=conic(theta,origin)
        dq=np.column_stack([(conic(ellipse(p+1.e-5*v),origin)-q0)*100 for v in np.eye(5)])
        V=X@dq
        f=X@q0-1
        unit=np.maximum(np.linalg.norm(V,axis=1),1.e-8)
        close=np.abs(f)<4.5*unit
        kernel=chart.flip_responses(mask,close)*(1.-2*mask[close,None])/scale
        A=V[close]/unit[close,None]
        offset=f[close]/unit[close]
        base=rr-mask[close].astype(float)@kernel
        proposals=[]
        for st in range(4):
            z=np.zeros(5) if st==0 else rng.normal(0,.6,5)
            for width in (.65,.24,.09,.035):
                def fun(z):
                    return base+expit(-(offset+A@z)/width)@kernel
                def jac(z):
                    s=expit(-(offset+A@z)/width)
                    return kernel.T@((-s*(1-s)/width)[:,None]*A)
                z=least_squares(fun,np.clip(z,-2.99,2.99),jac=jac,bounds=(-3.,3.),max_nfev=35).x
                proposals.append(z.copy())
        proposals=np.array(proposals)
        jitter=rng.normal(0,.14,(len(proposals),100,5))
        samples=q0[:,None]+dq@np.concatenate((proposals,(proposals[:,None]+jitter).reshape(-1,5))).T
        cand=(X@samples<=1).T
        ids=np.flatnonzero(~(cand[:,~close]!=mask[~close]).any(axis=1))
        scores=np.linalg.norm(base+cand[ids][:,close]@kernel,axis=1)
        seen=set()
        for j in ids[np.argsort(scores)]:
            key=np.packbits(cand[j]).tobytes()
            if key in seen:
                continue
            seen.add(key)
            trial=from_conic(samples[:,j],origin)
            if chart.valid(trial):
                v=resid(cand[j])
                if np.linalg.norm(v)<np.linalg.norm(rr):
                    theta,mask,rr=trial,cand[j],v
            if len(seen)>=16:
                break
        if np.linalg.norm(rr)>=old-1.e-11 and attempt>=1:
            break
        theta=central_ellipse(chart,theta)
    theta=central_ellipse(chart,theta)
    return shape(theta),chart.field(theta),chart.calls,chart.rank


def invert(xy, observed, grid, prior, library, stride, seed=4401, trace=False,multiscale=False,
           initial_theta=None):
    tic = perf_counter()
    p = initializer(library,observed,xy) if initial_theta is None else shape(initial_theta)
    start = ellipse(p)
    field = RitzField(grid,prior,start,stride)
    sensors = grid.ids(xy)
    norm = np.linalg.norm(observed)
    def evaluate(p):
        u = field(ellipse(p))
        return ((u[sensors]-observed)/norm).ravel(),u
    residual, u = evaluate(p)
    raw_field = prior(start,grid.xy) if prior else np.zeros_like(u)
    history = []
    def record(stage):
        history.append(dict(stage=stage,theta=ellipse(p).tolist(),calls=field.calls,
                            seconds=perf_counter()-tic,boundary_l2=float(np.linalg.norm(residual))))
    record("initial corrected field")
    rng = np.random.default_rng(seed)
    J = None
    for outer in range(12):
        h = max(.0013,.010*(.68**outer))
        if J is None or outer in (2,5,8):
            samples = []
            for axis in np.eye(5):
                q = p+h*axis
                if not admissible(q):
                    q = p-h*axis
                if not admissible(q):
                    raise ValueError("No admissible geometry secant")
                samples.append((evaluate(q)[0]-residual)/np.dot(q-p,axis))
            J = np.stack(samples,axis=1)
        step = np.linalg.lstsq(J,-residual,rcond=1.e-5)[0]
        step *= min(1.,.05/max(1.e-12,np.linalg.norm(step)))
        before = np.linalg.norm(residual)
        trials = [p+scale*step for scale in (1,.5,1.45,.25)]
        if outer>=3:
            trials.extend(p+rng.normal(size=5)*max(.00018,min(.0012,np.linalg.norm(step)/2))
                          for _ in range(4))
        best = None
        for q in trials:
            if not admissible(q):
                continue
            rr, uu = evaluate(q)
            err = np.linalg.norm(rr)
            if err < before and (best is None or err<best[0]):
                best = err,q,rr,uu
            if err < .64*before:
                break
        if best is not None:
            _,q,rr,u = best
            d = q-p
            J += np.outer(rr-residual-J@d,d)/max(d@d,1.e-18)
            p,residual=q,rr
        record("geometry update")
        if np.linalg.norm(residual)<2.e-5:
            break
    extra_calls=0
    rank=0
    if trace:
        p,u,extra_calls,rank=polish(grid,prior,xy,observed,p,rng,multiscale)
        residual=((u[sensors]-observed)/norm).ravel()
        record("refit neural trace and geometry")
        history[-1].update(calls=field.calls+extra_calls,trace_rank=rank)
    return dict(theta=ellipse(p), start=start, u=u, raw_initial=raw_field,
                seconds=perf_counter()-tic, calls=field.calls+extra_calls, history=history)


def observe(name):
    if name.startswith(("fresh_","locked_")) or name=="case0_grid200":
        a=np.loadtxt(ROOT/"blind"/name/"observations.csv",delimiter=",",skiprows=1)
        return a[:,:2],a[:,2:]
    if name=="case0":
        df = np.genfromtxt(BASE/"measurement_points.csv",delimiter=",",names=True,dtype=None,encoding="utf8")
        return np.column_stack([df["x"],df["y"]]),np.column_stack([df["ux"],df["uy"]])
    with np.load(DATA/"cache"/(name+".npz")) as z:
        return z["meas_xy"],z["meas_u_phys"]


def reference(name):
    if name.startswith(("fresh_","locked_")) or name=="case0_grid200":
        with np.load(ROOT/"blind"/name/"reference.npz") as z:
            xy=z["xy"]
            on_grid=np.all(np.abs(np.rint((xy+.5)*100)-(xy+.5)*100)<1.e-7,axis=1)
            return z["theta"],xy[on_grid],z["u"][on_grid]
    if name=="case0":
        df = np.genfromtxt(BASE/"fem_reference.csv",delimiter=",",names=True)
        return np.array(CASE0),np.column_stack([df["x"],df["y"]]),np.column_stack([df["ux"],df["uy"]])
    with np.load(DATA/"cache"/(name+".npz")) as z:
        return z["theta"],z["full_xy"],z["full_u_phys"]


def run(name, prior, library, grid, args):
    xy,obs = observe(name)
    result = invert(xy,obs,grid,prior,library,args.stride,trace=args.trace or args.multiscale,multiscale=args.multiscale)
    # The reference geometry and material-node mask first enter here, after inversion.
    truth,coords,ref = reference(name)
    ids = grid.ids(coords)
    theta = result["theta"]
    xi,eta = local_coords(grid.cent,theta)
    material = np.unique(grid.tri[xi*xi+eta*eta>1])
    common = np.isin(ids,material)
    field = result["u"][ids[common]]
    d = ROOT/"runs"/args.tag/name
    d.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(d/"field.npz",xy=grid.xy[material],u=result["u"][material],
                        theta=theta,raw_prior_initial=result["raw_initial"][material],
                        raw_prior_final=prior(theta,grid.xy[material]) if prior else np.zeros((len(material),2)))
    report = dict(case=name,theta_true=truth.tolist(),theta_pred=theta.tolist(),
                  initial_theta=result["start"].tolist(), geometry=geometry_error(theta,truth),
                  initial_geometry=geometry_error(result["start"],truth),
                  boundary=result["history"][-1]["boundary_l2"],
                  fullfield=float(np.linalg.norm(field-ref[common])/np.linalg.norm(ref[common])),
                  evaluated_nodes=int(common.sum()),reference_nodes=len(ref),
                  online_s=result["seconds"],field_calls=result["calls"],history=result["history"])
    (d/"metrics.json").write_text(json.dumps(report,indent=2))
    print(f"{name} geom={report['geometry']:.6g} boundary={report['boundary']:.5g} field={report['fullfield']:.5g} seconds={report['online_s']:.2f}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases",nargs="+")
    parser.add_argument("--tag",default="development")
    parser.add_argument("--stride",type=int,default=4)
    parser.add_argument("--zero-prior",action="store_true")
    parser.add_argument("--mlp",action="store_true")
    parser.add_argument("--trace",action="store_true")
    parser.add_argument("--multiscale",action="store_true")
    args=parser.parse_args()
    tic=perf_counter()
    torch.set_num_threads(1)
    if args.mlp:
        from mlp_prior import MLPPrior
        prior=MLPPrior()
    else:
        prior=None if args.zero_prior else FieldPrior()
    library=setup_library()
    grid=Grid()
    print(f"Shared setup {perf_counter()-tic:.2f}s",flush=True)
    for name in args.cases:
        run(name,prior,library,grid,args)
