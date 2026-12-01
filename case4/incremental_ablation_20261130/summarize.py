"""Post-run comparison, retaining parallel timing and model-space caveats."""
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from neural_field import Grid,local_coords
from experiment import reference


def main():
    names=['pure_PINN','M1_only','M1_M2','M1_M3','M1_M2_M3']
    labels=['Pure inverse PINN','M1 only','M1 + M2','M1 + M3','M1 + M2 + M3']
    grid=Grid(); truth,coords,ref=reference('case0'); ids=grid.ids(coords)
    ta,tb=local_coords(grid.cent,truth); true_mask=ta*ta+tb*tb<=1
    rows=[json.loads((HERE/'baseline.json').read_text())]
    rows += [json.loads((HERE/'runs'/n/'metrics.json').read_text()) for n in names[1:]]
    for row in rows:
        theta=np.array(row['theta'])
        if row['variant']=='pure_PINN':
            with np.load(ROOT/'pure_inverse_timing_20261130/full/fields.npz') as z:
                np.testing.assert_allclose(z['xy'],coords)
                probe=z['prediction']
        else:
            with np.load(HERE/'runs'/row['variant']/'prediction.npz') as z:
                probe=z['u'][ids]
        a,b=local_coords(grid.cent,theta)
        mask=a*a+b*b<=1
        material=np.unique(grid.tri[~mask])
        c,d=local_coords(coords,theta)
        common=np.isin(ids,material)&(c*c+d*d>=1-1.e-10)
        row['unified_common_field_l2']=float(np.linalg.norm(probe[common]-ref[common])/np.linalg.norm(ref[common]))
        row['unified_common_nodes']=int(common.sum())
        row['same_mesh_hole_mask_as_truth']=bool(np.array_equal(mask,true_mask))
        row['boundary_0_002_pass']=row['boundary_l2']<=.002
    protocol=json.loads((HERE/'protocol.json').read_text())
    for path,h in protocol['source_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    outcomes=json.loads((HERE/'completion.json').read_text())
    assert all(o['returncode']==0 for o in outcomes)
    assert json.loads((HERE/'tests.json').read_text())['passed']
    summary=dict(rows=rows,source_unchanged=True,
                 caveats=['One parallel run per new variant; no dedicated-speed claim.',
                          'M1 replaces the PINN field optimization with full-space discrete equilibrium and reduced geometry optimization.',
                          'M2 changes approximation space as well as cost, not just caching.',
                          'M3 here means tensor parameterization and local discrete shape search.',
                          'Prior cancels under exact full-space correction; no claim of FiLM accuracy contribution in M1-only or M1+M3.',
                          'A matching FEM mask may give machine-precision displacement despite nonzero continuous geometry error.',
                          'Discrete K*u-f is not independent strong-form PINN validation and has no shared pass tolerance here.'])
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    keys=['variant','solver_s','geometry','boundary_l2','withheld_boundary_l2',
          'unified_common_field_l2','unified_common_nodes','reference_nodes',
          'discrete_equilibrium_relative_residual','same_mesh_hole_mask_as_truth','timing_context']
    with (HERE/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader()
        writer.writerows({k:r[k] for k in keys} for r in rows)
    colors=['#777777','#a65a4a','#b49336','#556e9e','#257c65']
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for ax,key,title in zip(axes,['solver_s','geometry','boundary_l2'],
                             ['Solve time (s), mixed timing conditions','Geometry error, post-hoc','Measured boundary relative L2']):
        vals=[r[key] for r in rows]
        ax.bar(np.arange(5),vals,color=colors)
        ax.set_yscale('log'); ax.set_title(title,fontsize=10)
        ax.set_xticks(np.arange(5),labels,rotation=35,ha='right',fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Exploratory Case0 ladder: new variants ran concurrently',fontsize=11)
    fig.savefig(HERE/'comparison.png',dpi=180); plt.close(fig)
    a1,a12,a13,all_=rows[1:]
    report='''# Case0 三项改进的逐项组合对照

本轮按用户要求并行运行，目的是快速了解效果和数量级，不是论文最终的精确计时消融。四个新变体同时在CPU上运行，BLAS线程各为1；纯逆PINN沿用此前独立GPU运行实测2602.67s，没有重复训练。

## 三项改进的边界

1. M1：用候选孔形下的线性弹性平衡修正替代逐病例PINN重训。关闭M2时，重新组装全网格刚度并求解所有活动自由度，不使用粗空间或静态凝聚。该框架替换自然消去了场未知量，剩余几何优化；所以它不是保持原PINN训练流程不变的单开关消融。
2. M2：粗细场修正、多尺度FiLM端口特征、静态凝聚及固定远场复用。它既改变计算成本，也改变试探空间和近似误差，不是只关闭一个缓存。
3. M3：将半轴/转角坐标换为孔心、平均半轴、双角椭圆变形分量，并启用局部离散孔形搜索和秩三更新。这里消融的是参数化与局部搜索；不能把“只剩五维几何优化”从M1中完全独立拿出来。

解析空间导数、CUDA Graph、closure缓存属于纯逆PINN基线的工程加速，不是以上三项。

## 统一条件

- Case0：[-0.5,0.5]^2方板，平面应变，E=1、nu=0.3，右侧牵引0.003，左侧固支，其余外边及孔壁自由。
- 同一40点无噪声物理位移，从(0,0,0.25,0.25,0度)出发，不查训练几何库。
- 新变体使用100×100网格、相同粗搜索12轮上限、固定种子4401；关闭M3时采用角度缩放为0.25*弧度的普通参数，不为该分支重新调优。
- 所有新变体均从同一冻结FiLM场开始。全空间精确平衡修正时初始场理论上被消去，因而M1和M1+M3的最终精度不能归因于FiLM。
- 模型选择只用40点测量残差。真值、其余360个外边界节点与全场参考只在返回预测后读取评分。
- 全场统一取：参考材料节点、预测网格活动节点、预测解析椭圆外节点的交集。节点数逐项报告；不把不同覆盖率下的误差当成严格相同采样集合。

## 结果

|方法|在线求解s|几何误差|40点边界L2|未用的360点边界L2|统一共同域全场L2|共同节点数|
|---|---:|---:|---:|---:|---:|---:|
'''
    for r in rows:
        report+=f"|{r['variant']}|{r['solver_s']:.3f}|{r['geometry']:.7g}|{r['boundary_l2']:.7g}|{r['withheld_boundary_l2']:.7g}|{r['unified_common_field_l2']:.7g}|{r['unified_common_nodes']}/{r['reference_nodes']}|\n"
    report+=f'''
## 解读

- **仅M1并没有在本预算内解决反演**：虽然仅{a1['solver_s']:.2f}s，但几何误差{a1['geometry']:.4f}、边界误差{a1['boundary_l2']:.4f}。这只是较快完成了一个失败的搜索，不能算相对纯逆PINN的成功加速。
- **M1+M2仍未正确识别孔形**：几何误差{a12['geometry']:.4f}、边界误差{a12['boundary_l2']:.4f}。第二项不是修复圆孔转角退化的替代方案。
- **M1+M3可以找到目标的离散孔掩码**：几何误差{a13['geometry']:.7g}，耗时{a13['solver_s']:.2f}s。
- **完整方法也找到相同孔掩码**：几何误差{all_['geometry']:.7g}，耗时{all_['solver_s']:.2f}s。较M1+M3本次约少用{a13['solver_s']-all_['solver_s']:.2f}s；两者耗时比约{a13['solver_s']/all_['solver_s']:.2f}，只能视为并行条件下粗略观察，不是稳定的独立加速倍数。

第三项在当前预算下对识别成功很关键；第二项降低完整方法的工作量，但引入试探空间近似；第一项使在线场求解不再需要训练网络。不能把三个倍率相乘，也不能根据M1-only耗时就认为只改第一项达到了纯逆PINN的精度。

## 为什么M1+M3的位移误差接近零

其预测椭圆与参考椭圆在当前100×100网格上删除了完全相同的三角形。本实验观测也来自同一离散力学模型，因此全空间线性求解可以恢复几乎完全相同的场。这是同网格、同算子的匹配效应（inverse-crime风险），不是缺陷几何达到机器精度；其几何分数仍约0.0011875。跨网格和噪声验证不能由本轮替代。

## 物理核验的限制

统一附加计算预测孔形下100×100网格的 `||K u - f||_free / ||f||_free`：

|方法|完整网格自由节点相对力残差|
|---|---:|
'''
    for r in rows:
        report+=f"|{r['variant']}|{r['discrete_equilibrium_relative_residual']:.7g}|\n"
    report+='''
这不是独立连续强式物理检验，也不是此前PINN物理loss；不能互相换算或据此声称共同物理门槛已通过。完整方法只在其缩减试探空间满足投影平衡，完整网格力残差并非机器零，这一点不能省略。

## 文件与复现

- `run.py`：四进程运行、全空间线性求解及全局秩三候选响应，原case4代码只读导入。
- `tests.json`：全空间平衡及秩三响应对逐次求解的等价性测试。
- `baseline.json`：加载已完成的纯逆PINN checkpoint后统一评分，未重训。
- `runs/*/metrics.json`、`prediction.npz`：四个新变体原始记录及位移场。
- `comparison.csv`、`summary.json`：并行组合对照与统一共同域评分。
- `comparison.png`：耗时及误差图，不将误差大的快速失败当作加速成功。
- `logs/`、`completion.json`、`protocol.json`：运行日志、退出状态与原代码哈希。

```powershell
& E:/Anaconda3/envs/pytorch111/python.exe -B run.py --check
# 正式运行使用新的独立目录，现有runs不覆盖。
& E:/Anaconda3/envs/pytorch111/python.exe -B run.py
& E:/Anaconda3/envs/pytorch111/python.exe -B summarize.py
```

本轮为一个Case0、每个新变体一次并行运行。原正式代码与已有结果未修改。未重新训练纯逆PINN，未安装或替换PyTorch，未实时轮询过程日志。
'''
    (HERE/'REPORT.md').write_text(report,encoding='utf8')
    print(json.dumps([{k:r[k] for k in keys[:-1]} for r in rows],indent=2))


if __name__=='__main__': main()
