# -*- coding: utf-8 -*-
"""Summarize completed matched pure inverse PINN geometry experiments."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import geometry_error,CASE0


def main():
    completed=json.loads((HERE/'completion.json').read_text())
    assert all(row['returncode']==0 for row in completed)
    assert json.loads((HERE/'checks.json').read_text())['passed']
    rows={}; histories={}; configs={}; fields={}
    for mode in ('polar_matched','tensor'):
        folder=HERE/'runs'/mode
        rows[mode]=json.loads((folder/'metrics.json').read_text())
        configs[mode]=json.loads((folder/'config.json').read_text())
        with (folder/'history.csv').open() as f:
            histories[mode]=list(csv.DictReader(f))
        with np.load(folder/'fields.npz') as z:
            fields[mode]={k:z[k].copy() for k in z.files}
        for path,h in configs[mode]['source_hashes'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    initial={m:torch.load(HERE/'runs'/m/'initial.pt',map_location='cpu') for m in rows}
    network_keys=[k for k in initial['polar_matched'] if k.startswith('field.')]
    assert network_keys
    same_initial=all(torch.equal(initial['polar_matched'][k],initial['tensor'][k]) for k in network_keys)
    assert same_initial
    for key in ('seed','schedule','hidden_dim','num_layers','lr_net','lr_theta','lbfgs_lr',
                'n_pde','n_outer','n_hole','load_scale','loss','checkpoint_policy'):
        assert configs['polar_matched'][key]==configs['tensor'][key],key
    obs_files=[k for k in configs['polar_matched']['source_hashes'] if k.endswith('measurement_points.csv')]
    assert len(obs_files)==1
    assert configs['polar_matched']['source_hashes'][obs_files[0]]==configs['tensor']['source_hashes'][obs_files[0]]
    np.testing.assert_allclose(fields['polar_matched']['xy'],fields['tensor']['xy'],atol=0,rtol=0)
    np.testing.assert_allclose(fields['polar_matched']['reference'],fields['tensor']['reference'],atol=0,rtol=0)
    common=fields['polar_matched']['common']&fields['tensor']['common']
    for mode in rows:
        f=fields[mode]
        rows[mode]['shared_domain_field_l2']=float(np.linalg.norm(f['prediction'][common]-f['reference'][common])/np.linalg.norm(f['reference'][common]))
        rows[mode]['shared_domain_nodes']=int(common.sum())
        nonpre=[r for r in histories[mode] if r['stage']!='pretrain']
        first=next((r for r in nonpre if float(r['boundary_l2'])<=.002),None)
        rows[mode]['first_recorded_boundary_only_0_002_s']=float(first['seconds']) if first else None
        thresholds={}
        for limit in (.05,.02,.01,.005,.003,.002):
            first=next((r for r in nonpre if float(r['boundary_l2'])<=limit),None)
            thresholds[str(limit)]=int(first['total_step']) if first else None
        rows[mode]['first_recorded_boundary_threshold_steps']=thresholds
    previous=json.loads((ROOT/'pure_inverse_timing_20261130/full/metrics.json').read_text())
    summary=dict(runs=rows,previous_unmatched_baseline=previous,same_initial_network=True,
                 same_reference_and_observations=True,source_hashes_verified=True,
                 caveats=['Concurrent single-GPU timings, one seed, one run each.',
                          'Only the angle-free parameterization part of method 3 is tested; no local stiffness search.',
                          'Matched polar control uses the same symmetric-map hole quadrature as tensor.',
                          'Tensor uses spectral bounds projection and raw scale .0625; polar uses original sigmoid bounds.',
                          'Same learning rates in raw coordinates do not imply identical physical geometry step lengths.'])
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    keys=['online_time_s','geometry_error_case4','boundary_relative_l2','validation_physics',
          'shared_domain_field_l2','shared_domain_nodes','accuracy_criteria_passed',
          'first_recorded_accuracy_time_s','first_recorded_boundary_only_0_002_s',
          'projection_active_at_recorded_steps']
    with (HERE/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['mode',*keys]); writer.writeheader()
        for m,r in rows.items(): writer.writerow(dict(mode=m,**{k:r[k] for k in keys}))
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),constrained_layout=True)
    for mode,color in [('polar_matched','#707070'),('tensor','#207c64')]:
        history=histories[mode]
        steps=[int(r['total_step'])/1000 for r in history]
        axes[0].semilogy(steps,[float(r['boundary_l2']) for r in history],label=mode,color=color)
        val=[r for r in history if r['validated']=='True' and r['stage']!='pretrain']
        axes[1].semilogy([int(r['total_step'])/1000 for r in val],[float(r['physics']) for r in val],'.-',color=color)
        ge=[geometry_error(np.array([float(r[k]) for k in ('xc','yc','a','b','angle_deg')]),np.array(CASE0)) for r in history]
        axes[2].semilogy(steps,ge,color=color)
    axes[0].axhline(.002,ls='--',color='#b35d48'); axes[1].axhline(.001,ls='--',color='#b35d48')
    for ax,title in zip(axes,['Boundary relative L2','Independent physics loss','Geometry error (post-hoc)']):
        ax.set(xlabel='Training steps (thousands)',title=title)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.savefig(HERE/'comparison_curves.png',dpi=180); plt.close(fig)
    p,t=rows['polar_matched'],rows['tensor']
    reductions={k:100*(1-t[k]/p[k]) for k in ('geometry_error_case4','boundary_relative_l2','shared_domain_field_l2')}
    physics_increase=100*(t['validation_physics']/p['validation_physics']-1)
    state=lambda r:'通过' if r['accuracy_criteria_passed'] else '未通过'
    first=lambda r:'未记录到达标' if r['first_recorded_accuracy_time_s'] is None else f"{r['first_recorded_accuracy_time_s']:.2f} s"
    report=f'''# 仅改进③的参数化：纯逆 PINN 匹配对照

## 本轮到底去掉了什么

两组均从默认圆孔(0,0,0.25,0.25,0度)与相同随机网络开始，训练网络权重和几何参数。**没有①线性力学平衡修正，没有②静态凝聚/远场复用，没有FiLM初值，也没有③中依赖单元刚度的候选搜索。** 只测试③中可独立使用的角度无关几何参数化。

几何中的2×2矩阵求逆仅用于椭圆坐标与法向变换，不是弹性平衡求解。

## 匹配协议

相同Case0平面应变物理问题、相同40个观测、5×64 tanh float64网络、相同种子20260530、相同初始网络权重、3200内部点、160外边界总点、160孔壁点、相同强式混合损失、load_scale=100、原Adam/L-BFGS学习率和50k预训练+200k Adam+5k L-BFGS预算。解析空间导数、CUDA Graph、closure缓存和checkpoint策略都相同。

为避免把孔壁采样相位变化误当作参数化收益，两组均采用 `x = center + S e(phi)`，S为对称半轴矩阵。普通组由原a,b,angle构造S；新组由mean,d1,d2直接构造S。原8079s和2603s运行使用另一孔壁相位约定，作为背景资料保留，不作为本轮唯一匹配对照。

新组的五个raw参数映射为：中心仍用原sigmoid范围[-0.25,0.25]；mean=0.25+0.0625*raw[2]，d1=0.0625*raw[3]，d2=0.0625*raw[4]；S=[[mean+d1,d2],[d2,mean-d1]]。训练不计算atan2或特征向量，只在日志与最终评分时转换为半轴与角度。超界时采用谱截断投影，使主半轴处于[0.08,0.42]、次半轴处于[0.05,0.30]；这是原物理椭圆集合在轴交换等价下的范围。

两种raw坐标的学习率数值相同不代表物理空间步长相同。新组的约束映射不同，故本轮比较的是该具体参数化及其优化条件，而不是所有可能参数化的最优调参结果。

## 实测结果

两组并行使用同一GPU，每组一次；以下耗时受竞争影响，不能作为独立运行的精确加速倍数。

|指标|普通参数匹配对照|新形状张量参数|
|---|---:|---:|
|完整预算在线耗时s|{p['online_time_s']:.2f}|{t['online_time_s']:.2f}|
|几何误差|{p['geometry_error_case4']:.8g}|{t['geometry_error_case4']:.8g}|
|边界相对L2|{p['boundary_relative_l2']:.8g}|{t['boundary_relative_l2']:.8g}|
|独立物理loss|{p['validation_physics']:.8g}|{t['validation_physics']:.8g}|
|两组相同共同域全场L2|{p['shared_domain_field_l2']:.8g}|{t['shared_domain_field_l2']:.8g}|
|共同域节点数|{p['shared_domain_nodes']}|{t['shared_domain_nodes']}|
|最终共同门槛|{state(p)}|{state(t)}|
|首次记录到共同达标时间|{first(p)}|{first(t)}|
|采样记录中约束投影激活次数|{p['projection_active_at_recorded_steps']}|{t['projection_active_at_recorded_steps']}|

共同门槛：边界相对L2<=0.002，且独立6400点原自动微分物理loss<=0.001。几何真值和FEM全场只用于训练后评分，未用于选模型或停止。最终模型为最后迭代；运行完整预算，不因几何评分好而提前结束。

普通组最终theta：{p['theta']}。

新组最终theta：{t['theta']}。

## 本轮结论

**③的几何参数化可以独立嵌入纯逆PINN；但本次没有证据表明，只用它就能获得①那样的大幅在线加速。**

- 同一完整预算下，新参数化使几何误差降低{reductions['geometry_error_case4']:.2f}%，共同材料域位移场相对L2降低{reductions['shared_domain_field_l2']:.2f}%，边界观测相对L2降低{reductions['boundary_relative_l2']:.2f}%。这些是误差的相对降幅，不是百分点。
- 独立物理loss反而增加{physics_increase:.2f}%，两组均未通过共同门槛，不能宣称物理精度全面改善。
- 按日志中首次低于阈值的总步数，边界L2降到2%分别为{p['first_recorded_boundary_threshold_steps']['0.02']}和{t['first_recorded_boundary_threshold_steps']['0.02']}步；降到1%分别为{p['first_recorded_boundary_threshold_steps']['0.01']}和{t['first_recorded_boundary_threshold_steps']['0.01']}步，降到0.3%分别为{p['first_recorded_boundary_threshold_steps']['0.003']}和{t['first_recorded_boundary_threshold_steps']['0.003']}步。首次越过阈值不是持续达标，且受日志间隔影响。
- 完整预算耗时分别为{p['online_time_s']/60:.2f}和{t['online_time_s']/60:.2f}分钟，是两组争用同一GPU的并行墙钟时间。先前独立运行约43.4分钟；不能据此断言新实现比旧实现慢一倍，也不能将固定预算时间等同于达到同一精度的收敛时间。
- 本轮支持“③的参数化可独立，早期收敛略有改善，最终几何/位移误差小幅下降”；只凭本轮不能定量分摊①②③各自的贡献，也不包含③中依赖刚度矩阵的候选筛选。

几何误差沿用case4既有评分：孔心差除以sqrt(0.5^2+0.5^2)，半轴差除以sqrt(0.34^2+0.25^2)，周期折返的角度差除以180度，再取向量L2，并考虑半轴交换等价。它不是孔面积误差或IoU。边界L2是在固定40个观测点上计算，不代表全部边界的密集积分误差。共同域全场L2按相同{p['shared_domain_nodes']}个FEM节点的位移向量计算，未做面积加权。

## 可微性与实现核验

正圆处普通角度梯度为0，新形状张量的两个变形分量具有有限梯度。损失、全部网络梯度、形状梯度均通过原自动微分、CUDA Graph及有限差分检查。同一非圆椭圆下，两组的内部点、孔壁点和法向逐值一致。完整记录见checks.json。

最初检查发现原polar解码函数在CUDA Graph内创建CPU到GPU常量，不能被捕获；已改用预分配的边界张量。修复后检查和两组smoke流程均通过，再启动正式运行。没有修改原基线源文件。

## 解读限制

- 这是纯逆PINN内部的参数化对照，不是前一轮依赖FEM解的组合对照。
- 角度退化被移除不等于保证全局收敛；仍存在场与几何共同优化、固定配点泛化和离散FEM观测与连续方程的差异。
- 只有一个种子和一个Case0；没有得出所有孔形上的普适结论。
- 不将并行总耗时简单相除宣称提速。是否改善收敛优先看同训练步数曲线和共同门槛。
- projection记录只覆盖日志检查点，不能据此证明中间每一步都未触发投影。
- 运行中没有实时轮询日志；完成后统一读取结果。

## 文件

`geometry.py`：角度无关几何与法向；`run.py`：复用原纯逆训练循环的两组适配、检查和并行入口；`checks.json`：导数与采样一致性；`runs/*`：模型、历史、场与指标；`comparison.csv`、`summary.json`：比较；`comparison_curves.png`：按训练步数的收敛图。

运行命令：`python -B run.py check`，`python -B run.py parallel`，完成后`python -B summarize.py`。现有运行目录不覆盖。
'''
    (HERE/'REPORT.md').write_text(report,encoding='utf8')
    print(json.dumps(rows,indent=2))


if __name__=='__main__': main()
