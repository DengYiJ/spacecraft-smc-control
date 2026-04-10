# 论文第4.3节鲁棒不确定性推导与编程实现分析

## 📖 理论推导（第4.3节 基于Eq. 61-66）

### **系统模型框架**

**Eq. (61)** - 线性化姿态误差动力学（局部 q=[1,0,0,0], ω=0）：
```
ε̇ = e_ε + 0.5*e_ω
ω̇_e = -K*Λ*e_ε - K*e_ω + Δ_NL
```

其中：
- e_ε, e_ω：四元数向量部分和角速率误差
- Λ = λ*I₃ (λ = 0.01)：比例增益
- K = (I⁻¹*I_*Γ)/σ_bar：反馈增益（Γ = γ*I₃, γ = 2.0e-4）

**状态空间形式**：
```
ẋ = A*x  （x = [e_ε; e_ω]，维度 6×1）

A = [ 0₃×₃    0.5*I₃ ]
    [-K*Λ     -K    ]
```

---

## 🔍 不确定性分解

### **1. 惯性矩阵不确定性 (Δ_I)**

**代码实现** (`build_inertia_uncertainty` 函数)：
```matlab
I_star = [30 -3 0; -3 30 -2; 0 -2 40];  % 标称惯性矩阵
inertia_pct = [20, 30, 40];             % 不确定性百分比 ±%

I11 = ureal('I11', I_star(1,1), 'Percentage', inertia_pct);
I22 = ureal('I22', I_star(2,2), 'Percentage', inertia_pct);
I33 = ureal('I33', I_star(3,3), 'Percentage', inertia_pct);
I12 = ureal('I12', I_star(1,2), 'Percentage', inertia_pct);
I23 = ureal('I23', I_star(2,3), 'Percentage', inertia_pct);

I_unc = [I11 I12 0; I12 I22 I23; 0 I23 I33];
```

**不确定性范围**：
- 线性化系统：I = I_* ×(1 ± β%), β = [20%, 30%, 40%]
- 影响：通过改变反馈增益 K = (I⁻¹*I_*Γ)/σ_bar 间接进入系统

---

### **2. 非线性不确定性分解（Eq. 64~66）**

#### **Eq. (64) - 动态非线性项** (Δ_nld)：

**公式推导**（基于OCR识别）：
```
||Δ_nld||_∞ = ||I_*⁻¹||_∞ * h_bar + 2*ω_bar
```

**物理含义**：
- ||I_*⁻¹||_∞：惯性矩阵逆的无穷范数（刚体动力学灵敏度）
- h_bar = 0.1968：执行器饱和相关参数
- ω_bar = 3.7e-3 rad/s：角速率约束相关参数

**代码计算**：
```matlab
cfg.I_star = [30 -3 0; -3 30 -2; 0 -2 40];
cfg.h_bar = 0.1968;
cfg.omega_bar = 3.7e-3;

% ||I*^{-1}||_∞ 的计算
J_inv_inf = norm(inv(cfg.I_star), inf);  % 结果约 0.0389

% Eq. (64) 最终结果
cfg.delta_nld_bar = J_inv_inf * cfg.h_bar + 2.0 * cfg.omega_bar;
% = 0.0389 * 0.1968 + 2 * 3.7e-3
% ≈ 0.00765 + 0.0074 ≈ 0.0150
```

---

#### **Eq. (65) - 饱和/扰动项** (Δ_sat)：⚠️ **OCR识别问题**

**文献报告**：
论文明确说明（第5.3节）：
```
||Δ_NL||_∞ = 0.5816  （直接报告值）
```

原 Eq. (65) 的 OCR 版本无法完全准确识别，但我们知道：
```
||Δ_NL||_∞ = ||Δ_nld||_∞ + ||Δ_sat||_∞ = 0.5816
```

**代码实现**：
```matlab
cfg.delta_nl_total_bar_paper = 0.5816;  % 论文直接报告

% 反推 Δ_sat
cfg.delta_nld_bar ≈ 0.0150
cfg.delta_sat_bar = cfg.delta_nl_total_bar_paper - cfg.delta_nld_bar;
% = 0.5816 - 0.0150 ≈ 0.5666
```

**重要观察**：
- Δ_nld (≈0.015) 仅占 ||Δ_NL|| 的 2.6%
- **Δ_sat (≈0.567) 才是主要贡献者**，占 97.4%
- 这反映了饱和和扰动在非线性效应中的主导地位

---

#### **Eq. (66) - 加性不确定性注入模型**：

**理论形式**：
```
ẋ = A*x + B*Δ_NL*e
```

其中 Δ_NL 是一个加性不确定块，在角速率误差动力学中注入。

**代码实现** (`build_uncertain_system` 函数)：
```matlab
% 注入矩阵（在ω̇_e方程中注入不确定性）
cfg.nl_injection_matrix = [zeros(3), zeros(3);   % 不影响 ε̇
                           eye(3),    eye(3)];    % 直接进入 ω̇_e

% 动态项注入
if opts.include_dnld
    dnld_bar = cfg.delta_nld_bar * nl_scale;
    dnld = ureal('dnld', 0.0, 'Range', [-dnld_bar, dnld_bar]);
    A = A + dnld * cfg.nl_injection_matrix;
end

% 饱和项注入（带自适应缩放）
if opts.include_dsat
    sat_scale = nl_scale * opts.gamma_scale / max(opts.torque_scale, 0.1);
    dsat_bar = cfg.delta_sat_bar * sat_scale;
    dsat = ureal('dsat01', 0.5, 'Range', [0.0, 1.0]);
    A = A + (dsat_bar * dsat) * cfg.nl_injection_matrix;
end

% 最终系统
sys = ss(A, eye(6), eye(6), zeros(6));
```

---

## 🖥️ 编程实现详解

### **完整的不确定系统构造流程**：

```matlab
function sys = build_uncertain_system(cfg, opts)

% Step 1: 构造不确定惯性矩阵
Iunc = build_inertia_uncertainty(cfg.I_star, opts.inertia_pct);

% Step 2: 计算反馈增益
gamma_eff = cfg.gamma * opts.gamma_scale;     % 缩放γ
Gamma = gamma_eff * eye(3);
K = (opts.torque_scale * inv(Iunc) * cfg.I_star * Gamma) / cfg.sigma_bar;

% Step 3: 构造标称闭环系统矩阵（线性部分）
A = [
    zeros(3),  0.5 * eye(3);
    -K * cfg.Lambda,  -K
];

% Step 4: 添加非线性不确定性（如果启用）
if opts.include_dnld || opts.include_dsat
    nl_scale = opts.nl_scale;
    
    % 非线性缩放因子（考虑惯性不确定性的影响）
    if opts.scale_nl_with_inertia
        scale = 0.8 / max(1.0 - opts.inertia_pct/100.0, 0.05);
        nl_scale = nl_scale * scale;
    end
    
    % 动态非线性项（Δ_nld - Eq. 64）
    if opts.include_dnld
        dnld_bar = cfg.delta_nld_bar * nl_scale;
        dnld = ureal('dnld', 0.0, 'Range', [-dnld_bar, dnld_bar]);
        A = A + dnld * cfg.nl_injection_matrix;
    end
    
    % 饱和非线性项（Δ_sat - Eq. 65）
    if opts.include_dsat
        % 自适应缩放：力矩减少或γ增大都会增强饱和效应
        sat_scale = nl_scale * opts.gamma_scale / max(opts.torque_scale, 0.1);
        dsat_bar = cfg.delta_sat_bar * sat_scale;
        dsat = ureal('dsat01', 0.5, 'Range', [0.0, 1.0]);
        A = A + (dsat_bar * dsat) * cfg.nl_injection_matrix;
    end
end

% Step 5: 转换为状态空间系统（用于μ分析）
sys = ss(A, eye(6), eye(6), zeros(6));
end
```

---

## 📊 关键参数汇总

| 符号 | 值 | 含义 | Eq. |
|-----|---|------|-----|
| **I_\* ** | diag[30, 30, 40] + off-diag | 标称惯性矩阵 | - |
| **γ** | 2.0×10⁻⁴ | SMC比例增益 | (32) |
| **λ** | 0.01 | 误差反馈增益 | (61) |
| **σ_bar** | 5.0×10⁻⁴ | 边界层宽度 | (33) |
| **h_bar** | 0.1968 | 执行器参数 | (64) |
| **ω_bar** | 3.7×10⁻³ rad/s | 角速率限制 | (64) |
| **\|\|Δ_{nld}\|\|_∞** | ≈0.0150 | 动态非线性上界 | (64) |
| **\|\|Δ_{sat}\|\|_∞** | ≈0.5666 | 饱和非线性上界 | (65) |
| **\|\|Δ_{NL}\|\|_∞** | **0.5816** | 总非线性不确定性（论文报告） | (66) |

---

## 🔗 不确定性-控制设计的反馈关系

```
大的非线性不确定性 Δ_sat (0.57)
        ↓
需要边界层控制来抑制
        ↓
边界层宽度 σ_bar = 5×10⁻⁴（设定）
        ↓
约束管理的权衡
        ↓
长的收敛时间（~3000 s）
        ↓
低频不稳定现象（图12显示）
```

---

## 💡 编程启示

1. **不确定块的加性建模**：
   - 通过 `ureal()` 创建不确定参数
   - 通过修改 A 矩阵注入不确定性
   - MATLAB Control Toolbox 自动处理 LFT 结构

2. **自适应缩放的必要性**：
   ```matlab
   sat_scale = nl_scale * opts.gamma_scale / max(opts.torque_scale, 0.1);
   ```
   - 力矩减少 → 饱和效应增强
   - 增益增大 → 非线性更明显

3. **OCR识别问题的处理**：
   - Eq. (65) 无法完全解读
   - 使用论文明确报告的总值 0.5816 作为约束

4. **频域分析的关键**：
   - `mussv()` 计算μ界
   - 极低频（10⁻³ rad/s）的峰值反映了系统的本质非线性限制

---

## 📌 关键公式速记

```
系统：ẋ = A*x，其中 A = [0₃   I₃/2    ]
                         [-K*Λ  -K+ΔNL ]

Δ_NL = Δ_nld + Δ_sat
    = (||I*⁻¹||∞ × h_bar + 2ω_bar) + (Δ_sat_estimated)
    = 0.015 + 0.567 = 0.5816

μ-分析目标：找 min α s.t. ||M₁₁(ω)||_μ < 1/α，ω ∈ [10⁻³, 10²] rad/s
```

---

这就是论文第4.3节理论与代码实现的完整对应！
