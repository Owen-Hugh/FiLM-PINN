"""Summarize measured ablations without treating failed fits as speedups."""
import csv
import json
from pathlib import Path
from statistics import median
import sys
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import geometry_error, CASE0


def main():
    rows=json.loads((HERE/'all_runs.json').read_text())
    micro=json.loads((HERE/'microbench.json').read_text())
    keys=('solver_s','setup_solve_export_s','process_including_scoring_s','geometry','boundary_l2','field_l2')
    summaries={}
    for variant in ('full','rebuild_operators','polar_parameters','no_local_search'):
        values=[r for r in rows if r['variant']==variant]
        summaries[variant]={k:dict(median=median(r[k] for r in values),min=min(r[k] for r in values),
                                  max=max(r[k] for r in values)) for k in keys}
        summaries[variant]['n']=len(values)
        summaries[variant]['profile_medians']={k:median(r['profile'][k] for r in values) for k in values[0]['profile']}
        hit=[next((h['seconds'] for h in r['history'] if h['boundary_l2']<=.002),None) for r in values]
        summaries[variant]['first_recorded_boundary_le_0_002_s']=hit
    f=summaries['full']
    speed=summaries['rebuild_operators']['solver_s']['median']/f['solver_s']['median']
    def med_time(table,method):
        return median(r['seconds'] for r in table if r['method']==method)
    micro_stats=dict(condensed_batch_s=med_time(micro['condensation'],'condensed'),
                     uncondensed_batch_s=med_time(micro['condensation'],'uncondensed'),
                     rank3_batch_s=med_time(micro['flip_updates'],'rank3'),
                     refactor_each_batch_s=med_time(micro['flip_updates'],'refactor_each'))
    micro_stats['condensation_factor']=micro_stats['uncondensed_batch_s']/micro_stats['condensed_batch_s']
    micro_stats['rank3_factor']=micro_stats['refactor_each_batch_s']/micro_stats['rank3_batch_s']
    for table,methods in [(micro['condensation'],('condensed','uncondensed')),
                          (micro['flip_updates'],('rank3','refactor_each'))]:
        for method in methods:
            times=[r['seconds'] for r in table if r['method']==method]
            micro_stats[method+'_range_s']=[min(times),max(times)]
            micro_stats[method+'_repeats']=len(times)
    old=ROOT.parent/'legacy/Case4_Defect_Final/data/classic_default_baseline_from_aligned_schedule/final_metrics.json'
    newer=ROOT.parent/'runs/inverse/refinement/pure_pinn/case0/default/metrics.json'
    newer_film=ROOT.parent/'runs/inverse/refinement/pure_strong/case0/film/metrics.json'
    histories={name:dict(path=str(p),metrics=json.loads(p.read_text())) for name,p in [('old_default',old),('new_pure_default',newer),('new_pure_film',newer_film)]}
    old_s=histories['old_default']['metrics']['runtime_seconds']
    out=dict(variants=summaries,microbench=micro_stats,operator_reuse_speedup=speed,historical=histories,
             old_vs_new_setup_solve_export_runtime_ratio=old_s/f['setup_solve_export_s']['median'],
             old_vs_new_process_including_scoring_runtime_ratio=old_s/f['process_including_scoring_s']['median'],
             warning='Historical runtime ratios are not controlled, equal-accuracy or single-factor speedups.')
    (HERE/'summary.json').write_text(json.dumps(out,indent=2))
    with (HERE/'per_run.csv').open('w',newline='') as handle:
        names=['variant','repeat',*keys,'common_nodes','reference_nodes']
        writer=csv.DictWriter(handle,fieldnames=names)
        writer.writeheader(); writer.writerows({k:r[k] for k in names} for r in rows)
    full=np.load(HERE/'runs/full/1/prediction.npz')
    rebuilt=np.load(HERE/'runs/rebuild_operators/1/prediction.npz')
    matched=float(np.linalg.norm(full['u']-rebuilt['u'])/np.linalg.norm(full['u']))
    assert matched<1.e-10, matched
    labels={'full':'Full method','rebuild_operators':'Rebuild operators','polar_parameters':'Polar parameters','no_local_search':'No local search'}
    names=list(labels)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    colors=['#207c64','#b55e4c','#626e9c','#ba943f']
    axes[0].bar(np.arange(4),[summaries[n]['solver_s']['median'] for n in names],color=colors)
    axes[0].set_ylabel('Online solver time (s), median of 3')
    axes[1].bar(np.arange(4),[summaries[n]['geometry']['median'] for n in names],color=colors)
    axes[1].set_yscale('log'); axes[1].set_ylabel('Post-hoc geometry error')
    for ax in axes:
        ax.set_xticks(np.arange(4),[labels[n] for n in names],rotation=20,ha='right')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'ablation_time_accuracy.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5),constrained_layout=True)
    for name,color in zip(names,colors):
        h=next(r for r in rows if r['variant']==name)['history']
        ax.semilogy([a['seconds'] for a in h],[a['boundary_l2'] for a in h],'.-',label=labels[name],color=color)
    ax.axhline(.002,color='gray',ls='--',lw=1,label='Boundary L2 = 0.002')
    ax.set(xlabel='Online elapsed time (s)',ylabel='Measured boundary relative L2',
           title='Recorded checkpoints; connecting lines are guides only')
    ax.legend(fontsize=8); fig.savefig(HERE/'boundary_convergence.png',dpi=180); plt.close(fig)
    v=lambda name,key:summaries[name][key]['median']
    report=f'''# Case0 三项改进效率审计与消融（2026-11-30）

## 结论边界

本次不是把总加速分摊给三个模块。原纯逆 PINN 与当前混合求解器采用不同的场表示、力学离散和停止标准；历史计时只能作整套流程参照。不能据此声称第一项单独加速数百倍，也不能将以下局部倍数相乘。

## 协议

- 100×100 网格，平面应变，E=1、nu=0.3、右端拉力0.003，与原 Case0 相同40点无噪声观测。
- 统一从默认圆孔 `(0,0,0.25,0.25,0°)` 出发，同一冻结FiLM权重，不读取训练几何库。
- 同一种子4401、粗搜索12轮上限和原局部搜索预算。每项3次独立进程，顺序交替，CPU/BLAS线程固定为1，无MLP对照。
- 真值只在求解与预测导出后读取评分，不用于停止和选解。主对比用在线求解时间；进程总时间另列，包含导出后的评分。“加载至预测导出”含模型加载、不含Python启动及模块导入。
- 正式源文件未修改；SHA256存于 protocol.json，完整记录在 all_runs.json、per_run.csv。

## 实测结果（三次中位数）

|变体|求解s|加载至预测导出s|几何误差|边界相对L2|共同材料节点全场L2|
|---|---:|---:|---:|---:|---:|
'''
    for n in names:
        report+=f"|{labels[n]}|{v(n,'solver_s'):.3f}|{v(n,'setup_solve_export_s'):.3f}|{v(n,'geometry'):.8g}|{v(n,'boundary_l2'):.8g}|{v(n,'field_l2'):.8g}|\n"
    report+=f'''
## 1. 线性平衡修正替代逐病例网络重训

这是求解框架替换，不是同一PINN中关掉一个开关。未在本次重新训练小时级纯逆PINN。

|历史流程|在线耗时s|几何误差|边界L2|说明|
|---|---:|---:|---:|---|
|原默认纯逆PINN|{old_s:.3f}|0.00451005|0.00197571|历史记录 quality_stop_reached=true，但标准不同|
|后续Github版默认纯逆PINN|12820.890|0.00700317|0.00202954|独立物理检验未达到该版标准|
|后续Github版FiLM初值+纯逆PINN|1625.306|0.00413992|0.000807983|独立物理检验未达到该版标准|

原历史流程 {old_s:.2f}s 与本次新方法加载至预测导出 {v('full','setup_solve_export_s'):.2f}s 的耗时比约 {out['old_vs_new_setup_solve_export_runtime_ratio']:.1f}。这仅是历史整套流程耗时比，不是第一项的独立贡献，也不是同精度加速。新方法的离散平衡不能替代连续强式/独立细网格验证。

当前完整独立进程（含Python启动、模块导入及事后评分）中位数 {v('full','process_including_scoring_s'):.2f}s；与原历史耗时的比值为 {out['old_vs_new_process_including_scoring_runtime_ratio']:.1f}，同样仅供流程耗时参照。

## 2. 孔周局部计算与远场复用

### 端到端固定算子复用消融

`rebuild_operators` 每次粗场计算重新组装固定缩减刚度，每次未缓存的局部场计算重新构造同一个多尺度基底、弹性延拓和Schur补。保留同一粗细空间、掩码缓存、形状参数和局部秩更新，不改变物理近似与候选搜索。

重建版 {v('rebuild_operators','solver_s'):.3f}s → 复用版 {v('full','solver_s'):.3f}s，**{speed:.2f}倍**，减少 {(1-1/speed)*100:.1f}% 在线求解时间。第一轮最终场相对差 {matched:.3e}，几何和测点误差一致。这度量的是固定算子复用，不代表整个第二项的所有子设计。

### 完全取消静态凝聚的同候选回放

保留同一个神经端口空间与同一批 {micro['condensation'][0]['candidates']} 个候选孔形，将远场未知量全部放回稀疏线性系统，每个候选重新组装并分解。与凝聚解比较，最大全场相对差 {micro['max_full_field_relative_difference']:.3e}。

未凝聚自由度 {micro['uncondensed_dofs']}，凝聚自由度 {micro['condensed_dofs']}。批次中位时间：未凝聚 {micro_stats['uncondensed_batch_s']:.4f}s，凝聚 {micro_stats['condensed_batch_s']:.4f}s，**{micro_stats['condensation_factor']:.2f}倍**。此项不含一次性的基底/凝聚构造费用，也不是端到端速度比。

## 3. 椭圆识别参数与局部孔形搜索

### 参数化

`polar_parameters` 将 `(xc,yc,mean,dcos2g,dsin2g)` 换为 `(xc,yc,a,b,0.25*g_rad)`。角度已按弧度缩放，避免直接用度引入明显的量纲劣势；其余预算和算法保持一致。这是“在当前搜索器中换回普通坐标”的消融，不是对普通坐标重新调优后的最佳表现。

普通参数耗时 {v('polar_parameters','solver_s'):.3f}s，几何误差 {v('polar_parameters','geometry'):.6g}，边界误差 {v('polar_parameters','boundary_l2'):.6g}；改进参数几何误差 {v('full','geometry'):.6g}，边界误差 {v('full','boundary_l2'):.6g}。应比较固定预算下精度及是否收敛，不能把未达标结果报成同精度加速。

### 局部精修

`no_local_search` 保留粗阶段几何搜索，以及相同多尺度神经空间的最终力学求解，但不再进行局部孔形候选搜索。

其几何误差 {v('no_local_search','geometry'):.6g}、边界误差 {v('no_local_search','boundary_l2'):.6g}，耗时 {v('no_local_search','solver_s'):.3f}s。完整精修耗时 {v('full','solver_s'):.3f}s，几何改善 {v('no_local_search','geometry')/v('full','geometry'):.2f}倍，边界误差改善 {v('no_local_search','boundary_l2')/v('full','boundary_l2'):.2f}倍。局部精修花费时间换取精度，不应把它全部称为加速。

### 秩三更新的同任务微基准

对同一个状态的35个三角形增删，比较Woodbury秩三更新与逐个重新Cholesky分解。两边均用相同1e-7正则化；响应相对差 {micro['flip_relative_difference']:.3e}。逐个分解 {micro_stats['refactor_each_batch_s']:.4f}s → 秩三更新 {micro_stats['rank3_batch_s']:.4f}s，**{micro_stats['rank3_factor']:.2f}倍**。仅适用于该局部候选响应批次，不能直接外推为整个反演速度。

## 限制与下一步

- 两项微基准各重复7次。凝聚批次范围 {micro_stats['condensed_range_s']} s，未凝聚范围 {micro_stats['uncondensed_range_s']} s；秩三更新范围 {micro_stats['rank3_range_s']} s，逐个分解范围 {micro_stats['refactor_each_range_s']} s。短时计时受机器负载影响，所报为中位数比值。此前3次探索计时保留在 microbench_pilot_3repeats.json，没有删除。
- 仅标准Case0，三次重复是计时重复，不是三个独立缺陷。圆、近圆、双孔、噪声和不同网格的独立消融未做。
- 静态凝聚、参数化和局部秩更新存在交互，不能分配三个可相加百分比。
- 全场误差在预测与参考的共同材料节点上计算，各次覆盖率见原始JSON；新旧独立物理误差标准不能直接互换。
- boundary_convergence.png 仅连接实际记录点；局部精修内部没有逐候选时间日志，不能沿连线插值推断首次达标时间。
- 后续若要求论文级“同精度速度比”，应固定独立观测/FEM细网格、共同可观测停止门槛与物理验证，再重跑两种完整流程。当前报告不声称已经完成此项。

## 复现

```powershell
& E:/Anaconda3/envs/pytorch111/python.exe -B run_ablation.py --repeats 3
& E:/Anaconda3/envs/pytorch111/python.exe -B microbench.py
& E:/Anaconda3/envs/pytorch111/python.exe -B summarize.py
```

历史文件的绝对路径及原始数值完整保存在 summary.json 的 historical 字段。
'''
    (HERE/'REPORT.md').write_text(report,encoding='utf8')
    print(json.dumps({n:{k:v(n,k) for k in keys} for n in names},indent=2))
    print(json.dumps(micro_stats,indent=2))


if __name__=='__main__':
    main()
