"""Accelerated default-circle pure inverse PINN. No online FEM or FiLM.

The equations, points, scales, Adam learning rates and iteration caps come
from Github_Version/configs/inverse_pure.json. Only field derivative evaluation,
CUDA execution and duplicate L-BFGS closure evaluation are accelerated.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
CASE4=HERE.parent
CODE=CASE4.parent
OLD=CODE/'legacy/Case4_Defect_Final/data/classic_default_baseline_from_aligned_schedule'
sys.path.insert(0,str(CODE))
import numpy as np
import torch
from src import pure_inverse_core as core
from src.pure_inverse_variational import PureInverseModel, PureVariationalProblem
from src.optimization import CapturedLoss, CachedClosure


def sync():
    torch.cuda.synchronize()


def save(path, value):
    path.write_text(json.dumps(value,indent=2),encoding='utf8')


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError('This timing protocol requires CUDA; do not silently use CPU.')
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    cfg=json.loads((CODE/'configs/inverse_pure.json').read_text())
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    np.random.seed(cfg['seed'])
    device=torch.device('cuda')
    obs=np.genfromtxt(OLD/'measurement_points.csv',delimiter=',',names=True)
    xy=np.column_stack([obs['x'],obs['y']])
    u=np.column_stack([obs['ux'],obs['uy']])
    # Read only observations from the later reference to verify the same case.
    with np.load(CODE/'data/inverse/pure/reference.npz') as z:
        np.testing.assert_allclose(xy,z['obs_x'],rtol=0,atol=1.e-14)
        np.testing.assert_allclose(u,z['obs_u'],rtol=1.e-10,atol=1.e-14)
    physics=core.ProblemConfig(load_scale=cfg['load_scale'])
    scales=dict(u=core.rmse_u(u*cfg['load_scale'],np.zeros_like(u)),stress=abs(physics.P0_train))
    net=core.MixedElasticityNet(cfg['hidden_dim'],cfg['num_layers'],scales['u'],scales['stress']).to(device)
    args=SimpleNamespace(init_Xc1=0.,init_Xc2=0.,init_A=.25,init_B=.25,init_Gamma=0.)
    raw=torch.nn.Parameter(core.init_raw_theta(args,device,torch.float64))
    model=PureInverseModel(net,raw)
    base=core.sample_sobol(cfg['n_pde'],2,cfg['seed']+1,device,torch.float64)
    validation=core.sample_sobol(cfg['validation_points'],2,cfg['seed']+103,device,torch.float64)
    phi=2*torch.pi*torch.linspace(0,1,cfg['n_hole']+1,device=device)[:-1,None]
    outer=core.fixed_outer_points(physics,cfg['n_outer'],device,torch.float64)
    obs_xy=torch.as_tensor(xy,device=device); obs_u=torch.as_tensor(u*cfg['load_scale'],device=device)
    fast=PureVariationalProblem(physics,base,phi,outer,obs_xy,obs_u,scales,
                               dict(quadrature_order=4,weak_weight=0.,consistency_weight=0.))
    def original(points=base):
        return core.compute_losses(net,raw,physics,points,phi,outer,obs_xy,obs_u,scales)
    return cfg,model,fast,original,validation,xy,u


@torch.no_grad()
def predict(net,xy,scale):
    return np.vstack([net(torch.as_tensor(a,device='cuda'))[0].cpu().numpy()/scale
                      for a in np.array_split(xy,max(1,int(np.ceil(len(xy)/4096))))])


def check(output):
    cfg,model,fast,original,validation,xy,u=setup()
    output.mkdir(parents=True,exist_ok=False)
    parameters=list(model.parameters())
    records=[]
    capture=CapturedLoss(model,fast)
    for offset in (0.,.017):
        with torch.no_grad():
            model.raw.add_(offset*model.raw.new_tensor([1.,-2.,.7,-.8,2.]))
        reference=original()[0]
        grad=torch.autograd.grad(reference,parameters)
        direct=fast.loss(model)[0]
        direct_grad=torch.autograd.grad(direct,parameters)
        actual=capture()
        torch.testing.assert_close(actual,reference,rtol=1.e-10,atol=1.e-11)
        max_diff=0.
        for p,a,b in zip(parameters,direct_grad,grad):
            torch.testing.assert_close(a,b,rtol=1.e-8,atol=1.e-10)
            torch.testing.assert_close(p.grad,b,rtol=1.e-8,atol=1.e-10)
            max_diff=max(max_diff,float((p.grad-b).abs().max()))
        records.append(dict(offset=offset,reference_loss=float(reference),fast_loss=float(actual),max_gradient_abs_difference=max_diff))
    for p in parameters:
        p.grad=None
    def eager():
        model.zero_grad(set_to_none=True)
        value=original()[0]; value.backward()
    def analytic():
        model.zero_grad(set_to_none=True)
        value=fast.loss(model)[0]; value.backward()
    timings=[]
    methods=[('autograd_eager',eager),('analytic_eager',analytic),('analytic_cuda_graph',capture)]
    for _,fn in methods:
        for _ in range(5): fn()
    for repeat in range(3):
        for name,fn in (methods if repeat%2==0 else methods[::-1]):
            sync(); tic=time.perf_counter()
            for _ in range(100): fn()
            sync()
            timings.append(dict(repeat=repeat+1,method=name,calls=100,seconds=time.perf_counter()-tic))
    save(output/'checks.json',dict(passed=True,loss_gradient_checks=records,closure_timings=timings,
                                  torch=torch.__version__,gpu=torch.cuda.get_device_name(),points=cfg['n_pde']))
    print(json.dumps(dict(passed=True,timings=timings)),flush=True)


def train(output,smoke=False):
    boot=time.perf_counter()
    cfg,model,fast,original,validation,xy,u=setup()
    output.mkdir(parents=True,exist_ok=False)
    schedule=dict(pretrain=20,adam=20,lbfgs=5) if smoke else cfg['default']
    source=[Path(__file__),CODE/'src/pure_inverse_core.py',CODE/'src/pure_inverse_variational.py',
            CODE/'src/optimization.py',CODE/'configs/inverse_pure.json',OLD/'measurement_points.csv']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source}
    actual=dict(cfg,schedule=schedule,source_hashes=hashes,initial_theta=[0,0,.25,.25,0],
                field_initialization='random; no FiLM',hard_left_dirichlet=False,
                loss='equilibrium + constitutive + left + right + outer_free + hole + observation',
                weak_weight=0.,consistency_weight=0.,energy_loss=False,load_scale=100.,
                closure_cache=True,cuda_graph=True,analytic_spatial_derivatives=True,
                checkpoint_policy='stage ends and every 10000 steps; final iterate selected',
                stopping='fixed schedule, record first independent observable pass; no truth-based stop',
                physics_tolerance_kind='sum of normalized strong-form residual MSE terms, excluding data',
                geometry_parameterization='original bounded xc,yc,a,b,angle; no tensor reparameterization',
                torch=torch.__version__,gpu=torch.cuda.get_device_name(),platform=platform.platform())
    save(output/'config.json',actual)
    torch.save(model.state_dict(),output/'initial.pt')
    def theta():
        a=core.theta_from_raw(model.raw).detach().cpu().numpy().copy()
        a[4]*=180/np.pi
        return a
    def checkpoint(name):
        torch.save(dict(model=model.state_dict(),theta=theta(),config=actual),output/name)
    records=[]; total=0; calls=0; hits=0; times={}; stage_steps={}
    first_pass=None
    sync(); tic=time.perf_counter()
    cols=['stage','step','total_step','seconds','objective','physics','boundary_l2','validated',
          'passed','closure_calls','cache_hits','xc','yc','a','b','angle_deg']
    with (output/'history.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=cols); writer.writeheader()
        for stage,budget in schedule.items():
            model.raw.requires_grad_(stage!='pretrain')
            parameters=[p for p in model.parameters() if p.requires_grad]
            st=time.perf_counter()
            capture=CapturedLoss(model,fast)
            if stage=='lbfgs':
                optimizer=torch.optim.LBFGS(parameters,lr=cfg['lbfgs_lr'],max_iter=1,history_size=50,line_search_fn='strong_wolfe')
            elif stage=='adam':
                optimizer=torch.optim.Adam([dict(params=model.field.parameters(),lr=cfg['lr_net']),
                                            dict(params=[model.raw],lr=cfg['lr_theta'])])
            else:
                optimizer=torch.optim.Adam(parameters,lr=cfg['lr_net'])
            def closure():
                nonlocal calls
                calls+=1
                return capture()
            cache=CachedClosure(parameters,closure) if stage=='lbfgs' else None
            for step in range(1,budget+1):
                if cache is None:
                    loss=closure()
                    torch.nn.utils.clip_grad_norm_(parameters,100.)
                    optimizer.step()
                else:
                    optimizer.step(cache)
                total+=1
                record_every=10 if smoke else cfg['record_every']
                validation_every=20 if smoke else (1000 if stage=='lbfgs' else cfg['validation_every'])
                validate=step%validation_every==0 or step==budget
                if step==1 or step%record_every==0 or validate:
                    # Validation uses the original autograd implementation on
                    # a held-out Sobol set; no training gradients are updated.
                    value,terms=original(validation if validate else fast.base)
                    loss_value=float(value.detach())
                    physics=float((value-terms['loss_data']).detach())
                    boundary=float(np.linalg.norm(predict(model.field,xy,cfg['load_scale'])-u)/np.linalg.norm(u))
                    passed=bool(validate and stage!='pretrain' and boundary<=cfg['boundary_tolerance'] and physics<=cfg['physics_tolerance'])
                    sync(); elapsed=time.perf_counter()-tic
                    row=dict(stage=stage,step=step,total_step=total,seconds=elapsed,objective=loss_value,
                             physics=physics,boundary_l2=boundary,validated=validate,passed=passed,
                             closure_calls=calls,cache_hits=hits+(cache.hits if cache else 0),
                             **dict(zip(['xc','yc','a','b','angle_deg'],theta().tolist())))
                    writer.writerow(row); handle.flush(); records.append(row)
                    if passed and first_pass is None: first_pass=elapsed
                    save(output/'progress.json',row)
                    del value,terms
                    if step%10000==0 or step==budget or smoke:
                        print(json.dumps(row),flush=True)
                if step%10000==0:
                    checkpoint('latest.pt')
            sync(); times[stage]=time.perf_counter()-st; stage_steps[stage]=step
            checkpoint(stage+'.pt')
            if cache: hits+=cache.hits
            del cache,capture,optimizer
    sync(); online=time.perf_counter()-tic
    checkpoint('model_final.pt')
    np.savez_compressed(output/'prediction_observations.npz',xy=xy,u=predict(model.field,xy,cfg['load_scale']),theta=theta())
    elapsed_export=time.perf_counter()-boot
    # Post-hoc geometry and FEM scoring, never used above for selection.
    reference=np.genfromtxt(OLD/'fem_reference.csv',delimiter=',',names=True)
    coords=np.column_stack([reference['x'],reference['y']])
    ref=np.column_stack([reference['ux'],reference['uy']])
    pred=predict(model.field,coords,cfg['load_scale'])
    t=theta(); angle=np.deg2rad(t[4]); delta=coords-t[:2]
    local=delta@np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    common=((local/ t[2:4])**2).sum(axis=1)>=1.-1.e-10
    sys.path.insert(0,str(CASE4))
    from experiment import geometry_error, CASE0
    np.savez_compressed(output/'fields.npz',xy=coords,prediction=pred,reference=ref,common=common,theta=t)
    metrics=dict(solver='pure_inverse_pinn',initialization='default circle, random network',theta=t.tolist(),
                 online_time_s=online,setup_solve_prediction_export_s=elapsed_export,stage_times_s=times,
                 stage_steps=stage_steps,closure_calls=calls,cache_hits=hits,
                 boundary_relative_l2=records[-1]['boundary_l2'],validation_physics=records[-1]['physics'],
                 accuracy_criteria_passed=records[-1]['passed'],first_recorded_accuracy_time_s=first_pass,
                 geometry_error_case4=geometry_error(t,np.array(CASE0)),
                 fullfield_common_relative_l2=float(np.linalg.norm(pred[common]-ref[common])/np.linalg.norm(ref[common])),
                 common_nodes=int(common.sum()),reference_nodes=len(ref),
                 note='Geometry uses Code_New/case4 scorer; not the different Github_Version geometry normalization.')
    save(output/'metrics.json',metrics)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','smoke','full'])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    folder=args.output or HERE/args.mode
    if args.mode=='check': check(folder)
    else: train(folder,smoke=args.mode=='smoke')
