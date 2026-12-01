"""Parallel, approximate-cost Case0 ladder. Production files stay unchanged."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu
import experiment as ex
from neural_field import Grid, FieldPrior, local_coords
from trace_field import NeuralTrace, radius_offset

VARIANTS={
    'M1_only':dict(local_reuse=False,shape_search=False),
    'M1_M2':dict(local_reuse=True,shape_search=False),
    'M1_M3':dict(local_reuse=False,shape_search=True),
    'M1_M2_M3':dict(local_reuse=True,shape_search=True),
}


class GlobalField:
    """No reduced basis or invariant stiffness reuse; solve full correction."""
    def __init__(self,grid,prior,theta,stride=4):
        self.grid,self.prior,self.calls=grid,prior,0

    def __call__(self,theta):
        self.calls+=1
        g=self.grid
        a,b=local_coords(g.cent,theta)
        K=g.assemble(a*a+b*b>1)
        free=(K.diagonal()>1.e-8)&np.repeat(g.xy[:,0]>-.5,2)
        initial=self.prior(theta,g.xy).ravel()
        corrected=np.zeros_like(g.force)
        # Full-space correction eliminates the initial field up to roundoff.
        delta=splu(K[free][:,free].tocsc()).solve((g.force-K@initial)[free])
        corrected[free]=initial[free]+delta
        return corrected.reshape(-1,2)


class GlobalTrace:
    """Same local shape proposals, without neural ports or condensation.

Each response assembles/factorizes the global stiffness. Rank-three proposal
responses are method 3 and remain enabled; method 2 spatial reuse is absent.
"""
    def __init__(self,grid,prior,theta,sensors,band=.008,multiscale=True):
        self.grid,self.anchor,self.band=grid,theta,band
        self.offset=radius_offset(grid.cent,theta)
        self.uncertain=np.flatnonzero(np.abs(self.offset)<=band)
        self.xy=grid.cent[self.uncertain]
        outer=np.abs(self.offset)>band
        self.outer_xy=grid.cent[outer]; self.outer_keep=self.offset[outer]>0
        self.sensor=sensors; self.calls=0; self.rank=0
        self.free_ids=np.flatnonzero(np.repeat(grid.xy[:,0]>-.5,2))
        self.local_ids=np.full(len(grid.force),-1,dtype=int)
        self.local_ids[self.free_ids]=np.arange(len(self.free_ids))
        self.type=self.uncertain//grid.n**2
        self.dofs=grid.dofs[self.uncertain]
        self.factors=[]
        for ke in grid.ke:
            eig,v=np.linalg.eigh(ke)
            self.factors.append((np.sqrt(eig[-3:])*v[:,-3:]).T)

    mask=NeuralTrace.mask
    valid=NeuralTrace.valid

    def matrix(self,mask):
        keep=self.offset>=-self.band
        keep[self.uncertain]=~mask
        return self.grid.assemble(keep)

    def solve(self,mask):
        K=self.matrix(mask)
        free=(K.diagonal()>1.e-8)&np.repeat(self.grid.xy[:,0]>-.5,2)
        u=np.zeros(len(self.grid.force))
        u[free]=splu(K[free][:,free].tocsc()).solve(self.grid.force[free])
        self.calls+=1
        return u

    def observe(self,mask):
        return self.solve(mask)[self.sensor]

    def field(self,theta):
        return self.solve(self.mask(theta)).reshape(-1,2)

    def flip_responses(self,mask,selected):
        # Global sparse Woodbury responses, no Schur complement or far-field
        # lift. Regularization is on global free DOFs, not reduced coordinates.
        K=self.matrix(mask)[self.free_ids][:,self.free_ids].tocsc()
        K=K+sparse.eye(K.shape[0],format='csc')*1.e-7
        factor=splu(K)
        w=factor.solve(self.grid.force[self.free_ids])
        idx=self.local_ids[self.dofs[selected]]
        if np.any(idx<0): raise ValueError('Local shape band touched fixed boundary.')
        unique,inverse=np.unique(idx,return_inverse=True)
        rhs=np.zeros((K.shape[0],len(unique)))
        rhs[unique,np.arange(len(unique))]=1
        H=factor.solve(rhs)
        pos=inverse.reshape(idx.shape)
        blocks=H[idx[:,:,None],pos[:,None,:]]
        B=np.asarray(self.factors)[self.type[selected]]
        sign=np.where(mask[selected],1.,-1.)
        middle=np.eye(3)+sign[:,None,None]*(B@blocks@B.transpose(0,2,1))
        amp=np.linalg.solve(middle,B@w[idx][...,None])
        adj=np.zeros((len(self.sensor),len(unique)))
        sensor=self.local_ids[self.sensor]
        valid=sensor>=0
        adj[valid]=H[sensor[valid]]
        obs=np.einsum('mni,nij,njk->nm',adj[:,pos],B.transpose(0,2,1),amp)
        return -sign[:,None]*obs


def score(grid,theta,u,xy,observed):
    truth,coords,reference=ex.reference('case0')
    ids=grid.ids(coords)
    a,b=local_coords(grid.cent,theta)
    keep=a*a+b*b>1
    material=np.unique(grid.tri[keep])
    common=np.isin(ids,material)
    outer=(np.abs(coords[:,0])>=.5-1.e-10)|(np.abs(coords[:,1])>=.5-1.e-10)
    withheld=outer&~np.isin(ids,grid.ids(xy))
    K=grid.assemble(keep)
    free=(K.diagonal()>1.e-8)&np.repeat(grid.xy[:,0]>-.5,2)
    residual=(K@u.ravel()-grid.force)[free]
    return dict(theta=theta.tolist(),geometry=ex.geometry_error(theta,truth),
                boundary_l2=float(np.linalg.norm(u[grid.ids(xy)]-observed)/np.linalg.norm(observed)),
                withheld_boundary_l2=float(np.linalg.norm(u[ids[withheld]]-reference[withheld])/np.linalg.norm(reference[withheld])),
                withheld_boundary_nodes=int(withheld.sum()),
                field_l2=float(np.linalg.norm(u[ids[common]]-reference[common])/np.linalg.norm(reference[common])),
                common_nodes=int(common.sum()),reference_nodes=len(reference),
                discrete_equilibrium_relative_residual=float(np.linalg.norm(residual)/np.linalg.norm(grid.force[free])))


def worker(name):
    flags=VARIANTS[name]
    torch.set_num_threads(1)
    start=perf_counter()
    grid,prior=Grid(),FieldPrior()
    xy,obs=ex.observe('case0')
    if not flags['local_reuse']:
        ex.RitzField=GlobalField
        ex.NeuralTrace=GlobalTrace
    if not flags['shape_search']:
        ex.shape=lambda t: np.r_[np.asarray(t)[:4],np.deg2rad(t[4])*.25]
        ex.ellipse=lambda p: np.r_[np.asarray(p)[:4],np.rad2deg(p[4]/.25)]
        if flags['local_reuse']:
            def no_shape_refinement(grid,prior,xy,observed,p,rng,multiscale=True):
                sensors=(grid.ids(xy)[:,None]*2+[0,1]).ravel()
                chart=NeuralTrace(grid,prior,ex.ellipse(p),sensors,multiscale=True)
                return p,chart.field(ex.ellipse(p)),chart.calls,chart.rank
            ex.polish=no_shape_refinement
    result=ex.invert(xy,obs,grid,prior,None,4,seed=4401,
                     trace=flags['shape_search'] or flags['local_reuse'],multiscale=True,
                     initial_theta=ex.ZHANG_DEFAULT)
    folder=HERE/'runs'/name
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'prediction.npz',theta=result['theta'],u=result['u'])
    setup_solve_export_s=perf_counter()-start
    metrics=score(grid,result['theta'],result['u'],xy,obs)
    metrics.update(variant=name,flags=flags,solver_s=result['seconds'],
                   setup_solve_export_s=setup_solve_export_s,field_calls=result['calls'],
                   history=result['history'],timing_context='parallel; approximate; not dedicated timing',
                   initial=list(ex.ZHANG_DEFAULT),seed=4401)
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:metrics[k] for k in ('variant','solver_s','geometry','boundary_l2','withheld_boundary_l2')}),flush=True)


def baseline():
    # Re-score the completed PINN with the identical measurement/domain rules.
    source=ROOT/'pure_inverse_timing_20261130/full'
    old=json.loads((source/'metrics.json').read_text())
    sys.path.insert(0,str(ROOT.parent))
    from src.pure_inverse_core import MixedElasticityNet
    from src.pure_inverse_variational import PureInverseModel
    grid=Grid(); xy,obs=ex.observe('case0')
    scale=np.sqrt(np.mean(np.sum((obs*100)**2,axis=1)))
    field=MixedElasticityNet(64,5,scale,.3).double()
    model=PureInverseModel(field,torch.nn.Parameter(torch.zeros(5,dtype=torch.float64)))
    ck=torch.load(source/'model_final.pt',map_location='cpu')
    model.load_state_dict(ck['model']); model.eval()
    torch.set_num_threads(1)
    with torch.no_grad():
        u=field(torch.as_tensor(grid.xy,dtype=torch.float64))[0].numpy()/100
    metrics=score(grid,np.array(old['theta']),u,xy,obs)
    np.testing.assert_allclose(metrics['boundary_l2'],old['boundary_relative_l2'],rtol=1.e-8)
    metrics.update(variant='pure_PINN',solver_s=old['online_time_s'],
                   setup_solve_export_s=old['setup_solve_prediction_export_s'],
                   timing_context='previous completed standalone GPU run; reused, not retrained',
                   strong_physics=old['validation_physics'],strong_accuracy_passed=old['accuracy_criteria_passed'])
    (HERE/'baseline.json').write_text(json.dumps(metrics,indent=2))


def check():
    torch.set_num_threads(1)
    grid=Grid(); xy,obs=ex.observe('case0')
    theta=np.array([.04,.08,.33,.16,-25.])
    chart=GlobalTrace(grid,None,theta,(grid.ids(xy)[:,None]*2+[0,1]).ravel())
    mask=chart.mask(theta)
    u=chart.field(theta)
    a,b=local_coords(grid.cent,theta)
    K=grid.assemble(a*a+b*b>1)
    free=(K.diagonal()>1.e-8)&np.repeat(grid.xy[:,0]>-.5,2)
    np.testing.assert_allclose((K@u.ravel())[free],grid.force[free],atol=1.e-12)
    selected=np.argsort(np.abs(radius_offset(chart.xy,theta)))[:3]
    got=chart.flip_responses(mask,selected)
    def regularized_observation(m):
        kk=chart.matrix(m)[chart.free_ids][:,chart.free_ids]+sparse.eye(len(chart.free_ids))*1.e-7
        v=np.zeros(len(grid.force)); v[chart.free_ids]=splu(kk.tocsc()).solve(grid.force[chart.free_ids])
        return v[chart.sensor]
    base=regularized_observation(mask)
    expected=[]
    for i in selected:
        other=mask.copy(); other[i]=~other[i]
        expected.append(regularized_observation(other)-base)
    error=float(np.linalg.norm(got-expected)/np.linalg.norm(expected))
    assert error<1.e-5,error
    (HERE/'tests.json').write_text(json.dumps(dict(passed=True,flip_relative_difference=error),indent=2))
    print('Global equilibrium and rank-three update tests passed.',flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--worker',choices=VARIANTS)
    parser.add_argument('--check',action='store_true'); args=parser.parse_args()
    if args.worker: worker(args.worker); return
    if args.check: check(); return
    files=[ROOT/f for f in ('experiment.py','neural_field.py','trace_field.py')]
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (HERE/'protocol.json').write_text(json.dumps(dict(source_hashes=hashes,variants=VARIANTS,
        n=100,initial=list(ex.ZHANG_DEFAULT),observations=40,seed=4401,repeats=1,workers=4,
        warning='Parallel approximate costs. M1 changes framework and implies reduced geometry search; M3 means reparameterization and local discrete search, not all five-dimensional optimization.'),indent=2))
    check(); baseline()
    (HERE/'logs').mkdir(exist_ok=True)
    def launch(name):
        with (HERE/'logs'/(name+'.log')).open('w') as log:
            r=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',name],
                             stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        return dict(variant=name,returncode=r.returncode)
    # Wait on process completion, never poll status or tail training logs.
    with ThreadPoolExecutor(max_workers=4) as executor:
        outcomes=list(executor.map(launch,VARIANTS))
    (HERE/'completion.json').write_text(json.dumps(outcomes,indent=2))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    print(json.dumps(outcomes),flush=True)
    if any(o['returncode'] for o in outcomes): raise RuntimeError('See failed worker log; no failed run is discarded.')


if __name__=='__main__': main()
