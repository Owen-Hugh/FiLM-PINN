"""Only geometry representation changes; retain accelerated pure-PINN loop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'pure_inverse_timing_20261130'))
import benchmark as bench
import numpy as np
import torch
from geometry import shape,samples,decode
BASE_DECODE=bench.core.theta_from_raw
BASE_SETUP=bench.setup
BASE_SAVE=bench.save
CONTEXT={}


class ShapeProblem:
    def __init__(self,source,mode,original=False):
        self.base,self.phi,self.outer=source.base,source.phi,source.outer
        self.coords,self.obs_u,self.scales=source.coords,source.obs_u,source.scales
        self.source,self.mode,self.original=source,mode,original
        self.decode_polar=lambda raw:source.low+source.span*raw.sigmoid()

    def loss(self,model,points=None):
        pde,hole,normal,_=samples(model.raw,self.mode,self.decode_polar,self.base if points is None else points,self.phi)
        n,m,h=len(pde),len(self.outer['right']),len(hole)
        count=n+3*m+h
        all_points=torch.cat([pde,self.outer['right'],self.outer['top'],self.outer['bottom'],hole,self.outer['left'],self.coords])
        if self.original:
            f=bench.core.fields(model.field,all_points,self.source.problem)
            u,stress,constitutive=f['u'],f['sigma_hat'],f['sigma_const'][:count]
            ds=torch.stack([bench.core.grad(stress[:,i:i+1],f['xy']) for i in range(3)],dim=1)[:count]
        else:
            u,stress,ds,constitutive=self.source.fields(model.field,all_points,count)
        mse=lambda z:z.square().sum(dim=-1).mean()
        s=self.scales['stress']; us=self.scales['u']
        eq=((ds[:n,0,0]+ds[:n,2,1]).square()+(ds[:n,2,0]+ds[:n,1,1]).square()).mean()/s**2
        const=mse((stress[:n]-constitutive[:n])/s)
        left=mse(u[count:count+m])/us**2
        right=((stress[n:n+m,0]-self.source.problem.P0_train).square()+stress[n:n+m,2].square()).mean()/s**2
        free=(mse(stress[n+m:n+2*m,1:])+mse(stress[n+2*m:n+3*m,1:]))/s**2
        sh=stress[n+3*m:count]
        traction=((sh[:,0]*normal[:,0]+sh[:,2]*normal[:,1]).square()
                  +(sh[:,2]*normal[:,0]+sh[:,1]*normal[:,1]).square()).mean()/s**2
        data=mse(u[count+m:]-self.obs_u)/us**2
        total=eq+const+left+right+free+traction+data
        return total,dict(loss_equilibrium=eq,loss_constitutive=const,loss_left=left,
                          loss_right=right,loss_free=free,loss_hole=traction,loss_data=data)


def setup(mode):
    cfg,model,source,original,validation,xy,u=BASE_SETUP()
    if mode=='tensor': model.raw=torch.nn.Parameter(torch.zeros(5,device='cuda',dtype=torch.float64))
    fast=ShapeProblem(source,mode)
    reference=ShapeProblem(source,mode,original=True)
    def exact(points=source.base): return reference.loss(model,points)
    CONTEXT.update(mode=mode,model=model,projection_checks=[])
    return cfg,model,fast,exact,validation,xy,u


def save(path,value):
    mode=CONTEXT['mode']
    if path.name=='config.json':
        value.update(geometry_parameterization=('symmetric semiaxis tensor, angle-free loss' if mode=='tensor' else 'original polar parameters, matched symmetric-map hole sampling'),
                     geometry_mode=mode,hole_sampling='center + S*[cos(phi),sin(phi)] for both modes',
                     tensor_physical_scale=.0625,canonical_bounds=dict(major=[.08,.42],minor=[.05,.30]),
                     bounds_enforcement=('inactive-near-circle spectral clipping' if mode=='tensor' else 'original sigmoid bounds'),
                     excluded_methods=['linear equilibrium correction','static condensation','rank-three shape search','FiLM initialization'],
                     timing_context='two full GPU training runs concurrent; approximate costs')
        for p in (Path(__file__),HERE/'geometry.py'):
            value['source_hashes'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    if path.name=='progress.json':
        active=bool(shape(CONTEXT['model'].raw,mode,BASE_DECODE)[2].detach())
        CONTEXT['projection_checks'].append(dict(stage=value['stage'],step=value['step'],active=active))
    if path.name=='metrics.json':
        value.update(geometry_mode=mode,projection_active_at_recorded_steps=sum(r['active'] for r in CONTEXT['projection_checks']),
                     projection_recorded_steps=len(CONTEXT['projection_checks']),timing_context='concurrent GPU runs; approximate')
        BASE_SAVE(path.parent/'projection_checks.json',CONTEXT['projection_checks'])
    BASE_SAVE(path,value)


def worker(mode,smoke=False):
    bench.setup=lambda:setup(mode)
    bench.core.theta_from_raw=lambda raw:decode(raw,mode,BASE_DECODE)
    bench.save=save
    bench.train(HERE/('smoke' if smoke else 'runs')/mode,smoke=smoke)


def checks():
    torch.set_num_threads(1)
    results=[]
    for mode in ('polar_matched','tensor'):
        cfg,model,fast,original,validation,xy,u=setup(mode)
        params=list(model.parameters())
        capture=bench.CapturedLoss(model,fast)
        for perturb in (False,True):
            if perturb:
                with torch.no_grad(): model.raw.add_(model.raw.new_tensor([.05,-.03,.03,.2,-.3]))
            ref=original()[0]
            grad=torch.autograd.grad(ref,params)
            actual=capture()
            torch.testing.assert_close(actual,ref,rtol=1.e-10,atol=1.e-11)
            for p,g in zip(params,grad):
                torch.testing.assert_close(p.grad,g,rtol=1.e-8,atol=1.e-10)
            # Finite differences test the actual tensor objective at a circle,
            # including shape gradients, without an angle conversion in loss.
            numerical=[]
            for i in range(5):
                eps=1.e-5
                with torch.no_grad(): model.raw[i]+=eps
                plus=float(fast.loss(model)[0].detach())
                with torch.no_grad(): model.raw[i]-=2*eps
                minus=float(fast.loss(model)[0].detach())
                with torch.no_grad(): model.raw[i]+=eps
                numerical.append((plus-minus)/(2*eps))
            expected=grad[0] if list(model.named_parameters())[0][0]=='raw' else torch.autograd.grad(original()[0],model.raw)[0]
            np.testing.assert_allclose(numerical,expected.detach().cpu().numpy(),rtol=2.e-4,atol=2.e-8)
            results.append(dict(mode=mode,perturbed=perturb,loss=float(ref),geometry_gradient=expected.detach().cpu().tolist(),
                                finite_difference=numerical))
        del capture
    # Compare geometric sets and samplers at the same noncircular ellipse.
    cfg,model,source,_,_,_,_=BASE_SETUP()
    rawp=model.raw.detach().clone()
    theta=rawp.new_tensor([.04,.07,.35,.15,-.4])
    bounds=rawp.new_tensor(bench.core.theta_bounds())
    rawp=torch.logit((theta-bounds[:,0])/(bounds[:,1]-bounds[:,0]))
    m=(theta[2]+theta[3])/2; d=(theta[2]-theta[3])/2
    rawt=rawp.new_zeros(5)
    rawt[:2]=torch.logit((theta[:2]+.25)/.5)
    rawt[2]=(m-.25)/.0625; rawt[3]=d*torch.cos(2*theta[4])/.0625; rawt[4]=d*torch.sin(2*theta[4])/.0625
    p=samples(rawp,'polar_matched',BASE_DECODE,source.base,source.phi)
    t=samples(rawt,'tensor',BASE_DECODE,source.base,source.phi)
    for a,b in zip(p[:3],t[:3]): torch.testing.assert_close(a,b,rtol=1.e-11,atol=1.e-12)
    BASE_SAVE(HERE/'checks.json',dict(passed=True,checks=results,same_shape_samples_match=True))
    print('Loss, autograd, CUDA graph, finite-difference shape gradients and matched samples passed.',flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['check','smoke','full','parallel'])
    parser.add_argument('--mode',choices=['polar_matched','tensor']); args=parser.parse_args()
    if args.action=='check': checks(); return
    if args.action in ('smoke','full'): worker(args.mode,smoke=args.action=='smoke'); return
    if not json.loads((HERE/'checks.json').read_text())['passed']: raise RuntimeError('Checks must pass first.')
    (HERE/'logs').mkdir(exist_ok=True)
    def launch(mode):
        with (HERE/'logs'/(mode+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'full','--mode',mode],
                                  stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        return dict(mode=mode,returncode=result.returncode)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(launch,['polar_matched','tensor']))
    BASE_SAVE(HERE/'completion.json',results)
    print(json.dumps(results),flush=True)
    if any(r['returncode'] for r in results): raise RuntimeError('A run failed; logs preserved.')


if __name__=='__main__': main()
