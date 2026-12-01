"""Post-process only a completed timing run; never poll running training."""
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import geometry_error,CASE0


def main():
    result=json.loads((HERE/'full/metrics.json').read_text())
    config=json.loads((HERE/'full/config.json').read_text())
    checks=json.loads((HERE/'check_v2/checks.json').read_text())
    with (HERE/'full/history.csv').open() as f:
        rows=list(csv.DictReader(f))
    for path,h in config['source_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    assert checks['passed']
    assert result['stage_steps']==config['schedule']
    old_path=HERE.parent.parent/'runs/inverse/refinement/pure_pinn/case0/default/metrics.json'
    old=json.loads(old_path.read_text())
    times={name:median(r['seconds']/r['calls'] for r in checks['closure_timings'] if r['method']==name)
           for name in ('autograd_eager','analytic_eager','analytic_cuda_graph')}
    ratio=old['online_time_s']/result['online_time_s']
    validations=[r for r in rows if r['validated']=='True' and r['stage']!='pretrain']
    passed=[r for r in validations if r['passed']=='True']
    overview=dict(current=result,archived_default=old,archived_path=str(old_path),
                  archived_geometry_error_case4=geometry_error(np.asarray(old['theta']),np.asarray(CASE0)),
                  per_closure_seconds=times,closure_speedup=times['autograd_eager']/times['analytic_cuda_graph'],
                  scheduled_runtime_ratio=ratio,source_hash_check=True,
                  first_recorded_pass=passed[0] if passed else None,
                  limitation='One seed and one timing run. Runtime ratio is scheduled cost, not an equal-accuracy speedup.')
    (HERE/'summary.json').write_text(json.dumps(overview,indent=2),encoding='utf8')
    x=np.array([float(r['seconds']) for r in rows])/60
    geo=[geometry_error(np.array([float(r[k]) for k in ('xc','yc','a','b','angle_deg')]),np.array(CASE0)) for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    axes[0].semilogy(x,[float(r['boundary_l2']) for r in rows],color='#207c64')
    axes[0].axhline(config['boundary_tolerance'],ls='--',color='gray')
    axes[0].set_ylabel('Boundary displacement relative L2')
    axes[1].semilogy([float(r['seconds'])/60 for r in validations],[float(r['physics']) for r in validations],'.-',color='#b55e4c')
    axes[1].axhline(config['physics_tolerance'],ls='--',color='gray')
    axes[1].set_ylabel('Independent physics loss')
    axes[2].semilogy(x,geo,color='#626e9c'); axes[2].set_ylabel('Geometry error (post-hoc only)')
    for ax in axes:
        ax.set_xlabel('Online time (minutes)')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'convergence.png',dpi=170); plt.close(fig)
    first=result['first_recorded_accuracy_time_s']
    pass_text=f'{first:.2f} s' if first is not None else '未达到；不能报告达标速度比'
    report=f'''# 默认圆孔纯逆 PINN：工程加速后的实测成本

## 核心结果

- 本次新跑，不使用历史时间作为新结果：在线训练 **{result['online_time_s']:.2f} s（{result['online_time_s']/60:.2f} min）**。
- 设置、训练至预测导出：{result['setup_solve_prediction_export_s']:.2f} s，不含Python启动/导入和事后FEM评分。
- 首次记录到共同可观测标准达标时间：**{pass_text}**。
- 最终几何误差（与Code_New/case4同一评分函数）：{result['geometry_error_case4']:.8g}。
- 最终边界位移相对L2：{result['boundary_relative_l2']:.8g}。
- 共同材料节点全场位移相对L2：{result['fullfield_common_relative_l2']:.8g}，覆盖{result['common_nodes']}/{result['reference_nodes']}个参考节点。
- 独立物理损失：{result['validation_physics']:.8g}；最终共同标准是否通过：{result['accuracy_criteria_passed']}。

## 同一工况与纯逆定义

Case0方板[-0.5,0.5]^2，平面应变，E=1、nu=0.3、右侧牵引0.003、左侧固支、上下及孔壁自由。读取之前相同的40个无噪声物理位移观测，并与Github版参考观测逐值核对通过。

从默认圆孔(0,0,0.25,0.25,0度)及随机网络开始。网络5×64、tanh、float64；输出位移和应力。材料、载荷、归一化和观测固定。网络参数与几何参数均通过PINN损失反向传播训练。没有FiLM预训练权重，没有训练库初值，没有FEM线性平衡修正，没有静态凝聚，没有新椭圆参数化，没有局部单元增删搜索。

## 保留与改变

保留Github版默认纯逆PINN的损失、网络、随机种子20260530、3200个内部点、160个外边界总点、160个孔壁点、载荷缩放100、软左边界约束、Adam学习率和L-BFGS设置、固定训练配点，以及50,000预训练+200,000 Adam+5,000 L-BFGS的预算。达到标准的时间单独记录；本次仍运行完整预算，以测量配置总成本。

本次接入默认分支的工程加速是：解析空间导数、批量场计算、CUDA Graph、相同参数点的L-BFGS closure缓存。另将checkpoint磁盘写入改为每10000步及阶段末，不再每次Adam训练loss创新低都写文件；最终仍选择最后迭代，不用真值选checkpoint。因此完整运行的耗时对照也包含I/O策略差异，不能全归为某一个算子。

训练损失为平衡、本构、左位移、右牵引、上下自由牵引、孔壁自由牵引、观测误差之和。弱式额外项和能量项均未启用。加速代码复用PureVariationalProblem的类，但weak_weight=0、consistency_weight=0，其实际目标经数值验证等于原强式PINN目标。

## 等价性及局部计算成本

圆孔和扰动后的椭圆两种状态均验证总loss、全部网络参数梯度、五个几何参数梯度，与原自动微分实现一致；CUDA Graph重放亦通过同样验证。

|损失与反传实现|每次中位时间ms（100次/批，3批）|
|---|---:|
|原自动微分eager|{times['autograd_eager']*1000:.3f}|
|解析导数eager|{times['analytic_eager']*1000:.3f}|
|解析导数+CUDA Graph|{times['analytic_cuda_graph']*1000:.3f}|

相同状态的损失与反传约加速 **{overview['closure_speedup']:.2f}倍**。此局部测试不含优化器更新、验证和文件I/O，不能替代完整反演的时间。

## 完整预算成本对照

|默认圆孔、随机网络纯逆PINN|在线秒数|训练步数|最终边界L2|最终独立物理loss|
|---|---:|---|---:|---:|
|归档Github默认实现|{old['online_time_s']:.2f}|50000+200000+5000|{old['boundary_relative_l2']:.7g}|{old['validation_physics']:.7g}|
|本次工程加速实现|{result['online_time_s']:.2f}|50000+200000+5000|{result['boundary_relative_l2']:.7g}|{result['validation_physics']:.7g}|

完整配置耗时比 **{ratio:.2f}**。这是相同迭代预算的历史与本次实测对照，不是同期重跑两套实现，不是重复三次的统计，也不是同精度达标速度比。解析梯度的浮点运算顺序变化可能在长时间非凸训练中产生不同轨迹；不保证最终参数与旧run逐位相同。

更早8079.25s记录使用不同训练预算和停止标准，本报告不将其与本次混作同预算基线。此前13.84s混合力学求解器改变了离散与求解方法，不能只按时间相除就声明相同精度加速。

## 独立验证与停止解释

共同可观测门槛为边界相对L2<=0.002，且独立6400点上的归一化强式物理损失（不含观测项）<=0.001。Adam每5000步、L-BFGS每1000步验证；首次记录达标时间是离散检查时间，不等同于精确首次穿越时间。验证用原始自动微分实现，而非训练加速实现。没有使用几何真值决定停止、挑选模型或调整训练。

最终几何和全场FEM误差在训练与预测导出之后评分。几何归一化使用case4/experiment.py；Github版旧几何分数采用另一半轴归一化，两者不混用。

## 阶段计时与复现

阶段耗时：{json.dumps(result['stage_times_s'])}。实际closure次数{result['closure_calls']}，缓存命中{result['cache_hits']}。环境：{config['gpu']}，PyTorch {config['torch']}，CPU线程1，float64。

```powershell
& E:/Anaconda3/envs/pytorch111/python.exe -B benchmark.py check --output check_new
& E:/Anaconda3/envs/pytorch111/python.exe -B benchmark.py smoke --output smoke_new
& E:/Anaconda3/envs/pytorch111/python.exe -B benchmark.py full --output full_new
```

本目录保留最初设备放置错误导致的空check目录、修复后check_v2记录、smoke完整流程测试及正式full结果。检查脚本首次运行把测试扰动张量放在CPU，已修复；正式训练未受影响。原正式代码与观测未改动，source_hashes已核对一致。运行期间没有实时轮询日志；正式运行结束后统一读取汇总。
'''
    (HERE/'REPORT.md').write_text(report,encoding='utf8')
    print(json.dumps(overview,indent=2))


if __name__=='__main__':
    main()
