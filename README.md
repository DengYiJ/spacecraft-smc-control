# Spacecraft APF/SMC Paper Reproduction

基于论文 *Artificial Potential Field and Sliding Mode Control for spacecraft attitude maneuver with actuation constraints and system uncertainties* 的复现工程。

当前仓库重点覆盖：

- Section 3: 航天器姿态运动学、动力学、RW 执行器与禁区建模
- Section 4: APF guidance 与 SMC control 的闭环实现
- Section 4.3 / 5.3: `μ-analysis` 鲁棒稳定性验证
- Section 5: Fig.9-Fig.16 对应的数值仿真与绘图脚本

## 当前进展

已实现并验证的模块：

- `spacecraft_env.py`
  航天器姿态运动学与动力学环境，采用标量在前的单位四元数表示，兼容 `solve_ivp`
- `apf_guidance.py`
  APF 外环 guidance，实现 attractive / repulsive field 与参考四元数传播
- `smc_controller.py`
  一阶边界层 SMC，依据论文 Eq. (32)-(35)
- `rw_cluster.py`
  4 轮金字塔构型 RW 分配、饱和与执行器传函 `H_rw(s)`
- `closed_loop_sim.py`
  多速率闭环仿真框架，支持 APF `1 Hz`、SMC `20 Hz`

已生成的主要图像：

- Fig.9 风格: `result/fig9_like_boresight_paths.png`
- Fig.10 风格: `result/fig10_like_closed_loop_histories.png`
- Fig.11 风格: `result/fig11_like_zoom_and_tracking.png`
- Fig.12 风格: `result/fig12_like_mu_analysis.png`
- Fig.13 风格: `result/fig13_like_quaternion_error_campaign.png`
- Fig.14 风格: `result/fig14_like_campaign_envelopes.png`
- Fig.15 风格: `result/fig15_like_rest_to_rest_wheel_momentum.png`
- Fig.16 风格: `result/fig16_like_minimum_fz_distance.png`

## 目录说明

核心脚本：

- `paper_args.py`
  论文参数与默认仿真工况
- `plot_paper_diagnostics.py`
  Fig.9-Fig.11 相关绘图
- `robust_mu_analysis.m`
  Fig.12 `μ-analysis`
- `robust_mu_analysis_lowfreq.m`
  兼容入口
- `plot_fig13_campaign.py`
  Fig.13 Monte Carlo 四元数误差活动
- `plot_fig14_campaign.py`
  Fig.14 Monte Carlo 包络图
- `plot_fig15_fig16_campaign.py`
  Fig.15 / Fig.16 活动图

辅助说明：

- `ROBUST_UNCERTAINTY_DERIVATION.md`
  4.3 节鲁棒不确定性建模与 Eq. (61)-(66) 的推导笔记

## 运行方式

### Python 仿真

```bash
python run_closed_loop_demo.py
python plot_paper_diagnostics.py
python plot_fig13_campaign.py
python plot_fig14_campaign.py
python plot_fig15_fig16_campaign.py
```

### MATLAB 鲁棒性分析

```bash
matlab -batch "robust_mu_analysis"
```

## 结果解读

### 已经较好对齐的部分

- 闭环姿态机动流程与 Fig.7 架构一致
- Fig.9 中无禁区 / 有禁区轨迹分离与避障趋势可复现
- Fig.10 中四元数 anti-unwinding、轮系力矩与动量约束可复现
- Fig.12 中 nonlinear `μ` 曲线的低频峰值趋势已能体现

### 仍在持续精调的部分

- Fig.12 左列 linearized `μ` 曲线形状
- Fig.13 / Fig.16 中 Monte Carlo 采样口径与论文统计结果的量化一致性
- 禁区方向扰动、初始姿态扰动与 `d ± d_bar` 的最贴切实现

## Monte Carlo 说明

根据论文 Table 2，当前活动脚本考虑以下随机项：

- `Δq0`
- `Δω0`
- `Δ(FZ direction)`
- `ΔI`
- `d ± d_bar`

其中 Fig.15 专门对应 rest-to-rest maneuvers，Fig.16 当前已经按 `FZ1 / FZ2 / FZ3` 分开统计显示，并采用与论文一致的颜色顺序：

- `FZ1`: 蓝色
- `FZ2`: 红色
- `FZ3`: 黄色

## 依赖

- Python 3.10+
- `numpy`
- `scipy`
- `matplotlib`
- MATLAB + Robust Control Toolbox

安装 Python 依赖：

```bash
pip install numpy scipy matplotlib
```

## Git 说明

仓库默认忽略：

- `result/*.png`
- `result/*.gif`
- `result/*.json`
- `result/*.mat`
- `result/*.npz`
- `result/*.txt`

这样提交时默认只保留代码和说明，不提交中间批处理结果。

## 后续建议

- 继续精调 Fig.16 的 Monte Carlo 采样口径，使违规率更接近论文 `6%`
- 继续重建 Fig.12 左列线性化系统的精确 LFT
- 将最终结论整理成正式复现报告
