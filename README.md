# 航天器姿态控制与约束实现 (Paper Reproduction)

这是针对航天器姿态控制论文的自主复现项目。**所有代码均为自主实现**，包括控制算法、仿真环境和分析工具。

## 项目概述

该项目复现了一篇关于航天器姿态跟踪与约束满足的研究论文，主要实现包括：

- **滑动模态控制 (SMC)**：边界层 SMC 跟踪律，基于论文第 3-5 节公式 (32)-(35)
- **自适应姿态滤波 (APF)**：四元数级联结构，处理角速率估计与偏置补偿
- **航天器动力学仿真**：完整的非线性闭环仿真环境，包含不确定性建模
- **约束管理系统**：实时监测关键有效载荷指向和能量约束
- **鲁棒性分析**：线性化系统的 μ-分析和非线性扩展（Section 4.3 & 5.3）
- **Kalman 滤波与状态估计**：反作用轮群集管理

## 项目结构

```
Paper_Reproduction/
├── spacecraft_env.py           # 航天器环境与动力学模型
├── smc_controller.py           # SMC 控制器实现
├── apf_guidance.py             # APF 制导与状态估计
├── kalman_batch_filter.py      # Kalman 滤波（可选模块）
├── closed_loop_sim.py          # 闭环仿真主循环
├── rw_cluster.py               # 反作用轮群集控制
├── run_closed_loop_demo.py     # 闭环仿真演示脚本
├── free_tumble_demo.py         # 自由滚动演示
├── robust_mu_analysis.m        # MATLAB μ-分析脚本（鲁棒性验证）
├── paper_args.py               # 仿真参数与配置
├── plot_paper_diagnostics.py   # 诊断图表绘制
├── result_utils.py             # 结果处理工具
├── result/                     # 输出结果目录
│   ├── fig*.png                # 论文复现图像
│   ├── mu_analysis_summary.json # μ-分析结果摘要
│   └── mu_analysis_results.mat  # MATLAB 原始结果
└── paper.pdf                   # 参考论文

```

## 核心算法

### 1. 滑动模态控制 (SMC)
**文件**：[smc_controller.py](smc_controller.py)

根据论文 Eq. (32)-(35) 实现的边界层 SMC 跟踪律，包括：
- 误差动力学与滑动曲面 σ 设计
- 饱和函数与边界层控制
- 反作用轮力矩分配

### 2. 自适应姿态滤波 (APF)
**文件**：[apf_guidance.py](apf_guidance.py)

四元数级联结构，融合多种传感器数据：
- 陀螺仪积分与漂移补偿
- 太阳传感器与磁强计融合
- 偏置和刻度因子在线估计

### 3. 航天器动力学
**文件**：[spacecraft_env.py](spacecraft_env.py)

完整的非线性六自由度姿态动力学：
- 欧拉角动力学方程
- 反作用轮动力学
- 外部扰动与不确定性建模（惯性矩阵 ±20% 变化）

### 4. 约束管理
**文件**：[spacecraft_env.py](spacecraft_env.py) `ConstraintReport`

实时监测与报告：
- 有效载荷指向约束（相位角限制）
- 能量约束（综合指标 η 和最大偏差 ε）

## 使用说明

### 环境要求

- **Python**：3.8+
- **依赖**：numpy, matplotlib, scipy
  ```bash
  pip install numpy matplotlib scipy
  ```
- **可选**：MATLAB（用于 μ-分析）

### 运行闭环仿真

```bash
python run_closed_loop_demo.py
```

输出文件保存在 `result/` 目录：
- `fig10_like_closed_loop_histories.png`：闭环历史曲线
- `fig11_like_zoom_and_tracking.png`：跟踪性能放大图
- `smc_diagnostics.png`：SMC 诊断信息

### 运行自由滚动演示

```bash
python free_tumble_demo.py
```

输出：
- `free_tumble_quaternion.png`：解析四元数演化

### 运行 μ-分析（需要 MATLAB）

```bash
matlab -batch "robust_mu_analysis"
```

输出：
- `fig12_like_mu_analysis.png`：三个场景下的 μ-分析曲线
- `mu_analysis_summary.json`：详细分析结果
- `mu_analysis_results.mat`：MATLAB 原始数据

## 关键结果

### 线性化系统
- **惯性不确定性**：±20%
- **μ 上界峰值**：0.2541（频率 2.30 rad/s）
- **鲁棒稳定性**：✓ 确认（μ < 1）

### 非线性扩展
- **OCR 估算**：μ 上界峰值 2.05（频率 0.001 rad/s）
- **论文报告 Δ_NL**：||Δ_NL||_∞ = 0.5816，μ 上界峰值 15.78

## 文件说明

| 文件 | 描述 |
|-----|------|
| `paper_args.py` | 中央配置文件：仿真参数、控制增益、初始条件 |
| `closed_loop_sim.py` | 闭环仿真主类，协调各模块 |
| `result_utils.py` | 结果路径管理、单位转换等工具 |
| `plot_paper_diagnostics.py` | 诊断绘图工具 |

## 论文参考

该项目复现了以下论文的核心内容：
- **第 3-5 节**：SMC 控制律与闭环分析
- **第 4 节**：约束管理系统设计
- **第 4.3 节 / Section 5.3**：线性化与鲁棒 μ-分析

## 注意事项

1. **OCR 问题**：论文中 Eq. (65) 在 PDF 提取时出现识别错误，脚本提供了两种 Δ_NL 处理方式：
   - 基于 OCR 的直接读取（诊断用）
   - 直接采用论文报告的 ||Δ_NL||_∞ = 0.5816

2. **非线性 LFT 模型**：如果直接加性 Eq. (66) 与论文图像不完全匹配，可能需要重新检查非线性不确定性的 LFT 互连结构。

3. **依赖版本**：代码兼容 NumPy 1.19+，但推荐使用 1.20+ 以获得最佳性能。

## 许可证

MIT License

## 作者

自主复现项目 | 2026

## 常见问题

**Q: 是否可以修改控制增益？**  
A: 是的，在 `paper_args.py` 中修改 `lambda_gain`, `gamma_gain` 等参数。

**Q: 为什么有 OCR 和论文版本两种 Δ_NL？**  
A: 因为 Eq. (65) 在 PDF 中无法准确识别。两个版本都包含以供比较。

**Q: 如何运行单个控制器测试？**  
A: 参考 `smc_controller.py` 中的类结构，可直接实例化 `SMCController` 进行测试。

---

**最后更新**：2026年3月29日
