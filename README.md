# embodied-temporal-interleaving

面向高延迟视觉-语言-动作策略（VLA / VLM / 云端 API）的**多路时间交织（Temporal Interleaving）与指数衰减融合（ExpFade）**闭环控制架构，重点解决大延迟策略在**动态移动目标追踪**中的频率瓶颈、相位滞后与机械抖动问题。

在 `4 × RTX 4090 + Isaac Sim (Franka 7-DoF)` 上用 `π0.5 (pi05_droid 3.3B)` 实测：相比默认的同步 Action Chunking（`1.5 Hz`、`12.70 cm` 误差、`0/6` 阶跃锁止），4 卡时间交织将有效控制频提升至 **`33.3–35.1 Hz`**，动态追踪误差压缩至 **`8.35 cm`（`-34.3%`）**；配合 **`ExpFade` 时间衰减融合**后，在保持追踪精度优于单卡异步（`9.19 vs 9.69 cm`）的前提下，将重规划跳变砍掉 **`-86%`**、关节 RMS Jerk 砍掉 **`-52%`**。同一套调度架构进一步扩展到了双 PCIe 4090 本地 VLM（`Fast-RUA-4B/9B`）、云端多模态 API（`deepseek-flash`），以及**云端 API 规划 + 本地交织 VLA 异步双环**（在公开基准 **`LIBERO-10` 40 局**上保持 `90.0%` 成功率同时提速 `-21.7%`、动作 Jerk 降 **`-74.1%`**；在 **`LIBERO-Chain` 25 局**超长程组合上将 `BDDL` 子目标完成率从扁平 VLA 的 `11.8%` 拉到 **`82.4%–88.2%`**）。

---

## 1. 系统架构：多路时间交织 + 单调门控 + ExpFade 融合

![Temporal Interleaving Architecture, Gantt Timeline, and Theoretical Fit](assets/figures/temporal_interleaving_architecture.png)

整套控制回路完全解耦为四个无锁/低开销模块（核心调度与融合实现见 [`src/scheduler/`](src/scheduler/)）：

### 1.1 错峰派发器（Staggered Dispatcher）
- 底层传感器与 Franka 状态以 `100 Hz` 采样，派发器按轮询方式每隔 $\Delta t \ge T_{\text{p95}} / M$ 向 $M$ 个完全独立的策略副本各发出一帧带单调序号与采集时间戳 `(seq_id, t_cap)` 的观测。
- **零跨副本通信**：副本之间不做任何权重同步或 AllReduce。
- **防雪崩约束**：固定派发周期必须留微小余量 $\Delta t \ge T_{\text{p95}} / M$（或采用忙时丢帧）；实测只要 $\Delta t < T_1 / M$ 就会在服务端堆积请求队列，导致延迟一路雪崩。

### 1.2 单调序号门控（Monotonic Sequence Gate）
- 在本地 4×4090 上单次推理抖动极小（`std < 4 ms`），天然 `0` 乱序；但在云端 API（`±200–270 ms` 抖动 + 偶发数秒长尾）或高负载异构节点上，$`M \ge 3`$ 会出现后发先至（Out-of-Order）。
- 门控规则极简：只接受 `seq_id > max_applied_seq` 的返回块，过期晚到块直接丢弃（[`src/scheduler/cloud_interleave.py`](src/scheduler/cloud_interleave.py)）。
- 相比传统通信里的 Jitter Buffer 重排，**Drop-Stale 零等待延迟**，不仅彻底消除 `0%` 时序回退，还顺带充当了**云端长尾防火墙**——更新的错峰请求会自动超车并淘汰卡住的慢请求。

### 1.3 延迟对齐与 `ExpFade` 指数权重衰减融合（核心控制律）
多路交织在每个时刻有最多 $M$ 个重叠的 action chunk 同时存活，每个块都基于不同的历史观测时刻 $`t_{\mathrm{cap},i}`$ 生成。在 `100 Hz` 伺服循环中，先按真实观测时刻索引到当前对齐步：

```math
k_i(t) = \mathrm{round}\left(\frac{t - t_{\mathrm{cap},i}}{\Delta t_{\mathrm{act}}}\right)
```

再按**超出基础推理延迟的额外滞后时间**做指数衰减，并叠加新块到达后的线性淡入（[`src/scheduler/exp_fade.py`](src/scheduler/exp_fade.py)）：

```math
w_i(t) = \exp\left(-\frac{\max(0,\; t - t_{\mathrm{cap},i} - T_{\mathrm{inf}})}{\tau_d}\right) \cdot \min\left(1,\; \frac{t - t_{\mathrm{arr},i}}{T_{\mathrm{fade}}}\right), \qquad a(t) = \frac{\sum_i w_i(t)\,a_i[k_i(t)]}{\sum_i w_i(t)}
```

为什么要这样设计而不是直接切最新块或做等权 `1/M` 平均：
- **直接切最新块（`Last`）**：观测最新鲜，但 Flow-Matching / Diffusion 策略每次采样的动作块存在方差，33 Hz 频切直接把关节 Jerk 拉到 `107.2 rad/s³`。
- **等权 `1/M` 平均（`BldM`）**：把滞后时间分布在 $[T_{\text{inf}}, 2T_{\text{inf}}]$ 的 $M$ 个块同等加权，平均观测延迟直接退回 $1.5\,T_{\text{inf}}$（详见第 3 节推导），把多卡省出来的延迟红利全部抵消掉。
- **`ExpFade`**：旧块权重随时间指数归零（最新块占主导，保住新鲜度），同时新块在到达后 `30–40 ms` 内线性淡入，消除了 chunk 切换瞬间的阶跃冲击。

---

## 2. 动态移动目标追踪实测（4 × RTX 4090 + Isaac Sim）

任务：Franka 7-DoF 保持指尖悬停追踪移动红块（`z = 20 cm`），在 140 条单峰视觉伺服演示上微调 `pi05_droid` LoRA（450 步，`loss: 1.73 → 0.0047`），在 **4 条训练未见轨迹**（`1.0×` / `1.5×` 8 字、`ZigZag` 急转折线、6 次 `18–24 cm` 阶跃跳变）上以 `100 Hz` 伺服实测 28 轮。

### 2.1 真实 4 × RTX 4090 追踪结果（`T_inf = 120 ms`）

| 模式 | 卡数 / 有效频率 | **4 轨迹均误差** | 1.0× / 1.5× / 折线 / 阶跃 (cm) | 阶跃响应 / 4 cm 锁止 | 重规划跳变 `mean (max)` | 末端 / 关节 Jerk |
|---|---|---:|---|---:|---:|---:|
| `M1_Chunk8_Sync`（默认同步） | 1 卡 / 1.5 Hz | `12.70 cm` | `12.10 / 15.28 / 9.29 / 14.13` | `670 ms` (`0/6`) | `0.913 (1.37)` | `23.39 / 76.00` |
| `M1_Async`（单卡异步） | 1 卡 / 8.3 Hz | `9.69 cm` | `9.37 / 11.87 / 6.96 / 10.55` | `327 / 952 ms` (`5/6`) | `0.424 (1.18)` | `26.57 / 88.37` |
| `M2_Last`（双卡直接切换） | 2 卡 / 16.7 Hz | `8.90 cm` | `8.48 / 10.38 / 6.56 / 10.17` | `287 / 850 ms` (`4/6`) | `0.341 (1.15)` | `29.15 / 99.91` |
| `M2_ExpFade`（双卡衰减淡入） | 2 卡 / 16.7 Hz | `9.89 cm` | `9.37 / 11.63 / 7.68 / 10.87` | `343 / 935 ms` (`4/6`) | `0.121 (0.45)` | `14.33 / 50.26` |
| **`M4_Last`（4 卡直接切换）** | **4 卡 / 33.3 Hz** | **`8.35 cm`** (`-34%`) | **`7.76 / 10.06 / 5.96 / 9.61`** | **`263 / 876 ms`** (`5/6`) | `0.243 (1.24)` | `28.74 / 107.21` |
| **`M4_ExpDecay` ($\tau_d=25\text{ ms}$)** | **4 卡 / 33.3 Hz** | **`8.91 cm`** | `8.22 / 10.45 / 7.22 / 9.75` | `270 / 940 ms` (**`6/6`**) | `0.167 (0.81)` | `19.54 / 69.60` |
| **`M4_ExpFade` ($\tau_d=40+30\text{ ms}$)** | **4 卡 / 33.3 Hz** | **`9.19 cm`** | `8.67 / 10.92 / 7.06 / 10.11` | `300 / 984 ms` (`5/6`) | **`0.061 (0.24)` (-86%)** | **`12.75 / 42.72` (-52%)** |

![Error vs Smoothness Pareto Frontier](assets/figures/decay_pareto_frontier.png)

![4-GPU 3D Realtime Comparison](assets/figures/vid3d_4gpu_preview.png)

### 2.2 4 档目标速度扫描（`0.114 → 0.456 m/s`）

![4-Speed Target Tracking Sweep](assets/figures/speed_sweep_trajectories.png)

- `M1_Chunk8_Sync` 在 `1.5× (0.34 m/s)` 以上轨迹明显坍缩，相位滞后卡死在 `880 ms`；
- `M2_ExpDecay (τ=35 ms)` 在全部 4 档速度上同时优于单卡异步（误差更低且 Jerk 更低）；`M2_ExpFade` 即使目标速度翻 4 倍，关节 Jerk 仍稳在 `38–57 rad/s³`（仅为单卡异步高速时的 37%）。
- 完整实录视频（4 卡 3D 同屏、8 字/折线/阶跃、240 ms 慢卡对照）见 [`assets/demos/`](assets/demos/)，或直接用浏览器打开 60 fps 交互倍速回放器 [`assets/demos/trajectory_player.html`](assets/demos/trajectory_player.html)。底层单卡算力剖析与静态越障任务（100 轮闭环）见 [`docs/vla_4gpu_tracking.md`](docs/vla_4gpu_tracking.md)。

---

## 3. 理论稳态跟随距离推导与实测校验

在动态追踪实验中有一个直观问题：**为什么 `T_inf = 120 ms` 的 4 卡交织只比单卡异步把平均观测延迟缩短了 `45 ms`，追踪误差却能从 `9.37 cm` 压到 `7.76 cm`？以及为什么 4 卡极限也仍会滞后目标约 `7–8 cm`？** 下面给出闭式推导并与实测逐项对照。

### 3.1 各调度/融合模式的有效观测延迟 $`L_{\mathrm{eff}}`$（AoI）

定义**有效观测延迟**（即实时控制中的 Age of Information, AoI）为当前执行的动作所依据的图像从采集时刻 $`t_{\mathrm{cap}}`$ 到执行时刻 $t$ 的时间差。设单副本推理耗时为 $`T_{\mathrm{inf}}`$，$`M`$ 个副本以间隔 $`\Delta t = T_{\mathrm{inf}} / M`$ 错峰派发。任意时刻 $t$，最新可用块的观测延迟在 $`[T_{\mathrm{inf}},\; T_{\mathrm{inf}} + \Delta t]`$ 内均匀扫过，较早的 $k$ 号块（$`k = 0, \dots, M-1`$）观测延迟为 $`d_k(t) = d_0(t) + k \Delta t`$：

1. **同步执行 `M1_Sync`**（每块执行时长 $`T_{\mathrm{exec}} = H_e \Delta t_{\mathrm{ctrl}}`$，如 8 步 @ 15 Hz = `533 ms`）：

   ```math
   L_{\mathrm{avg}}^{\mathrm{Sync}} = T_{\mathrm{inf}} + \frac{T_{\mathrm{exec}}}{2}, \qquad L_{\mathrm{worst}}^{\mathrm{Sync}} = T_{\mathrm{inf}} + T_{\mathrm{exec}}
   ```

2. **多卡硬切换 `M`-way `Last`**：

   ```math
   L_{\mathrm{avg}}^{\mathrm{Last}}(M) = T_{\mathrm{inf}} + \frac{\Delta t}{2} = \left(1 + \frac{1}{2M}\right)T_{\mathrm{inf}}, \qquad L_{\mathrm{worst}}^{\mathrm{Last}}(M) = \left(1 + \frac{1}{M}\right)T_{\mathrm{inf}}
   ```

   代入 $`T_{\mathrm{inf}} = 120\text{ ms}`$：$`M=1`$ 为 `180 ms`，$`M=2`$ 为 `150 ms`，$`M=4`$ 为 `135 ms`。

3. **等权 `1/M` 平均（为什么会吃掉多卡新鲜度）**：

   ```math
   L_{\mathrm{avg}}^{\mathrm{Eq}}(M) = \frac{1}{M}\sum_{k=0}^{M-1}\left(T_{\mathrm{inf}} + \left(k + \frac{1}{2}\right)\frac{T_{\mathrm{inf}}}{M}\right) = \frac{3}{2}\,T_{\mathrm{inf}} = L_{\mathrm{avg}}^{\mathrm{Last}}(1)
   ```

   等权平均后的期望观测延迟**与卡数 $M$ 无关**，恒等于单卡异步的 `1.5 T_inf`，多卡带来的低延迟红利被全额抵消。

4. **`ExpFade` 指数衰减融合**：令衰减比 $`r = e^{-\Delta t / \tau_d}`$，等比数列求和得到相对 `Last` 的附加延迟惩罚 $`\Delta L_{\mathrm{decay}}`$，再叠加新块线性淡入引起的首槽偏移 $`\Delta L_{\mathrm{fade}} \approx \frac{1}{4}\min(T_{\mathrm{fade}}, \Delta t)`$：

   ```math
   L_{\mathrm{eff}}^{\mathrm{ExpFade}}(M, \tau_d, T_{\mathrm{fade}}) = \left(1 + \frac{1}{2M}\right)T_{\mathrm{inf}} + \Delta t\left(\frac{r}{1 - r} - \frac{M\,r^M}{1 - r^M}\right) + \frac{1}{4}\min(T_{\mathrm{fade}}, \Delta t)
   ```

### 3.2 稳态跟随距离 $`e_{\mathrm{ss}}`$：线性延迟 vs 静态 Chunk 指数衰减惩罚

设目标以速率 $`v = \|\dot{x}^*(t)\|`$ 运动，单帧 VLA 演示策略为无速度前馈的比例视觉伺服 $`\dot{x}_{\mathrm{demo}}(s) = K_p (x^*_{\mathrm{cap}} - x_{\mathrm{demo}}(s))`$（本文实验 $`K_p = 6.0\text{ s}^{-1}`$）。

- **情况 A（理想实时闭环，无开环 Chunk 衰减）**：若控制器直接执行 $`\dot{x}(t) = K_p(x^*(t - L_{\mathrm{eff}}) - x(t))`$，稳态下 $`\dot{x} = v`$ 且 $`x^*(t - L_{\mathrm{eff}}) = x^*(t) - v L_{\mathrm{eff}}`$，加上机械臂底层 PD 伺服滞后 $`\tau_{\mathrm{act}}`$，稳态距离与 $`L_{\mathrm{eff}}`$ 呈**线性关系**：

  ```math
  e_{\mathrm{ss}}^{\mathrm{linear}} = v\left(\frac{1}{K_p} + L_{\mathrm{eff}} + \tau_{\mathrm{act}}\right)
  ```

- **情况 B（真实 Action Chunking + 延迟跳步索引）**：VLA 生成的 action chunk 假设目标在预测窗口内静止于 $`x^*_{\mathrm{cap}}`$，因此块内规划速度沿步长指数衰减 $`v_{\mathrm{chunk}}(s) = K_p e^{-K_p s}(x^*_{\mathrm{cap}} - x_{\mathrm{cap}})`$。当控制器按延迟对齐跳读到 $`s = L_{\mathrm{eff}}`$ 处时，实际执行速度满足：

  ```math
  \dot{x}(t) = K_p\,e^{-K_p L_{\mathrm{eff}}}\,\big(x^*(t - L_{\mathrm{eff}}) - x(t - L_{\mathrm{eff}})\big)
  ```

  稳态时机器人与目标同速运动，捕获时刻间距 $`x^*(t - L_{\mathrm{eff}}) - x(t - L_{\mathrm{eff}}) = e_{\mathrm{dyn}}`$，令 $`\dot{x}(t) = v`$ 即得有效伺服增益退化为 $`K_{\mathrm{eff}} = K_p e^{-K_p L_{\mathrm{eff}}}`$，叠加机械臂底层伺服滞后 $`v\tau_{\mathrm{act}}`$ 与静态视觉/IK 残差 $`\epsilon_0`$，得到完整稳态跟随距离公式：

```math
e_{\mathrm{ss}} = \sqrt{\left(\frac{\bar{v}}{K_p}\,e^{K_p L_{\mathrm{eff}}} + \bar{v}\,\tau_{\mathrm{act}}\right)^2 + \epsilon_0^2}
```

将其主项做泰勒展开，三层误差来源一目了然：

```math
\frac{\bar{v}}{K_p}\,e^{K_p L_{\mathrm{eff}}} = \underbrace{\frac{\bar{v}}{K_p}}_{\text{无速度前馈比例滞后}} + \underbrace{\bar{v}\,L_{\mathrm{eff}}}_{\text{观测传输滞后}} + \underbrace{\frac{1}{2}\,\bar{v}\,K_p\,L_{\mathrm{eff}}^2 + \mathcal{O}(L_{\mathrm{eff}}^3)}_{\text{静态 Chunk 跳步增益衰减的非线性惩罚}}
```

这就解释了为何灵敏度 $`\frac{\partial e_{\mathrm{ss}}}{\partial L_{\mathrm{eff}}} \propto \bar{v}\,e^{K_p L_{\mathrm{eff}}}`$ 在 $`K_p L_{\mathrm{eff}} \sim 1`$ 时呈**超线性放大**：用时间交织把 $`L_{\mathrm{eff}}`$ 压低 `30–45 ms`，能同时把有效增益 $`K_{\mathrm{eff}}`$ 从 `2.04` 救回 `2.67`，换来远超 $`\bar{v}\,\Delta L`$ 的实际追踪增益。

### 3.3 理论预测 vs 真实 4 × RTX 4090 实测对账（1.0× 8 字轨迹）

1.0× 8 字轨迹 $`x^*(t)=0.470+0.070\sin(2t),\; y^*(t)=0.180\sin(t)`$ 的精确平均速率 $`\bar{v} = 0.156\text{ m/s}`$；代入实验固定参数 $`K_p = 6.0\text{ s}^{-1}`$、$`T_{\mathrm{inf}} = 120\text{ ms}`$、机械臂底层 PD 滞后 $`\tau_{\mathrm{act}} = 95\text{ ms}`$ 与去滞后实测的 LoRA 静态残差 $`\epsilon_0 = 2.2\text{ cm}`$：

| 模式 | 理论有效观测延迟 $L_{\text{eff}}$ | 退化增益 $K_{\text{eff}}$ | **公式预测 $e_{\text{ss}}$** | **4×4090 实测均值** | 误差残差 |
|---|---:|---:|---:|---:|---:|
| `M4_Last` ($M=4$) | `135.0 ms` | `2.67` | **`7.66 cm`** | **`7.76 cm`** | `-0.10 cm` |
| `M4_ExpDecay` ($\tau_d=25\text{ ms}$) | `146.9 ms` | `2.48` | **`8.08 cm`** | **`8.22 cm`** | `-0.14 cm` |
| `M2_Last` ($M=2$) | `150.0 ms` | `2.44` | **`8.19 cm`** | **`8.48 cm`** | `-0.29 cm` |
| `M4_ExpFade` ($\tau_d=40, T_{\text{fade}}=30\text{ ms}$) | `163.1 ms` | `2.26` | **`8.69 cm`** | **`8.67 cm`** | `+0.02 cm` |
| `M1_Async` ($M=1$) | `180.0 ms` | `2.04` | **`9.41 cm`** | **`9.37 cm`** | `+0.04 cm` |

五组模式的**单调排序 100% 一致，绝对误差全部落在 `3 mm` 以内**（对比曲线见顶部架构图 Panel B）。公式同时也指明了突破当前 `~7.7 cm` 地板的精确路径：① 靠多卡交织把 $L_{\text{eff}}$ 逼近硬件硬下限 $T_{\text{inf}}$；② 给策略输入多帧历史（或利用交织高密观测做帧间速度前馈）消掉 $\bar{v}/K_p$；③ 用显式延迟条件 $\tau$ 训练非衰减速度块消掉 $e^{K_p L_{\text{eff}}}$ 指数惩罚。

---

## 4. 架构扩展：本地 VLM（双 4090）与云端 API（DeepSeek）

将同一套时间交织架构搬到更高延迟的 VLM 推理后端，验证系统级扩展规律：

### 4.1 双 PCIe RTX 4090（无 NVLink）：`M=2` 时间交织 vs `TP=2`

在 PCIe `NODE` 拓扑（无 P2P）上对 `Fast-RUA-4B / 9B-SFT`（vLLM，`libero_512_3turn` 负载）实测（完整表见 [`docs/libero_vlm_ablation.md`](docs/libero_vlm_ablation.md)）：

| 模型 | 模式 | 单次耗时 (p95) | 有效频率 | $L_{\text{avg}}$ (ms) | $L_{\text{worst}}$ (ms) |
|---|---|---:|---:|---:|---:|
| **Fast-RUA-4B** (`9.7 GB`) | `M=1` 单卡 | `1017 ms` (`1031`) | `0.98 Hz` | `1525` | `2033` |
| | `TP=2` 双卡 | `809 ms` (`826`) | `1.24 Hz` | `1214` | `1618` |
| | **`M=2` 时间交织** | `1032 ms` (`1054`) | **`1.86 Hz` (+50%)** | `1304` | **`1572` (-46 ms)** |
| **Fast-RUA-9B** (`18.0 GB`) | `M=1` 单卡 | `1701 ms` (`1719`) | `0.59 Hz` | `2552` | `3403` |
| | **`TP=2` 双卡** | **`1208 ms`** (`1231`) | `0.83 Hz` | **`1812`** | **`2416`** |
| | `M=2` 时间交织 | `1703 ms` (`1726`) | **`1.14 Hz` (+37%)** | `2141` | `2579` |

![Dual 4090 Latency and Interleaving Comparison](assets/figures/fastrua_dual4090_latency.png)

无 P2P PCIe 上 `TP=2` 每 token 需付约 `1.25 ms` 的 AllReduce 同步税（且 TTFT 反慢 `33–46 ms`），因此 **4B 上 `M=2` 交织在频率和最坏观测延迟上全面反超 `TP=2`**；9B 撞满单卡 `1008 GB/s` 显存带宽墙后，`TP=2` 才靠双倍权重带宽赢回单路延迟。

### 4.2 云端 API（`deepseek-flash` `M=1/2/3/4`）交织与乱序矫正

云端 API（`2×256px` 图，关思考）单次 RTT `~1.3 s` 且带 `±200–270 ms` 网络/排队抖动。实盘跑 `M=1/2/3/4`（原始 trace 在 [`results/deepseek_cloud/deepseek_interleave_corrected.json`](results/deepseek_cloud/deepseek_interleave_corrected.json)）：

| 并发配置 (`deepseek-flash`) | 延迟 `p50/p95` | Raw 频率 / 乱序 | Raw $L_{\text{avg}}/L_{\text{worst}}$ | **Monotonic Gate 频率 / 丢弃** | **Gate $L_{\text{avg}}/L_{\text{worst}}$** | 闭环回放 Jerk (`Raw → ExpFade`) |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` 顺序 | `1310 / 1989 ms` | `0.73 Hz` / `0.0%` | `2058 / 3303 ms` | `0.73 Hz` / `0.0%` | `2058 / 3303 ms` | `69.5 → 37.3` |
| **`M=2`** (`655 ms`) | `1251 / 1675 ms` | `1.54 Hz` / `4.8%` | `1634 / 2489 ms` | **`1.47 Hz`** (`2.0×`) / `4.5%` | `1631 / 2333 ms` (`-29%`) | `74.5 → 22.7` |
| `M=3` (`437 ms`) *撞 6s 长尾* | `1206 / 1911 ms` | `2.21 Hz` / `8.7%` | `1669 / 6810 ms` | **`2.01 Hz`** (`2.8×`) / `8.3%` | **`1433 / 2401 ms` (-65%!)** | `73.8 → 17.7` |
| **`M=4`** (`328 ms`) | `1307 / 1745 ms` | `2.90 Hz` / `11.1%` | `1550 / 2293 ms` | **`2.58 Hz`** (`3.5×`) / `10.7%` | **`1520 / 2075 ms` (-37%)** | **`61.2 → 13.4` (-78%)** |

![DeepSeek M=1/2/3/4 Cloud Interleaving & OOO Correction](assets/figures/deepseek_interleave_ooo.png)

- `M=2` + Monotonic Gate 是最省心的 `2×` 稳态配置（丢包 `< 5%`）；
- `M=4` + Monotonic Gate + `ExpFade` 在 **0 乱序**下拿到 **`2.58 Hz`（`3.53×`）**、Jerk 降 **`-78%`**，且 `M=3` 实测撞上真实 6 秒云端尖刺时直接把 `L_worst` 从 `6.81 s` 救回 `2.40 s`（`-65%`），严格优于引入等待延迟的 Jitter Buffer 重排。

### 4.3 附：`LIBERO-PRO + SAM3` 84 局闭环操作消融

另在同一套 12 道 `LIBERO-PRO` 多步操作题上完成了本地 `Fast-RUA-4B/9B-SFT`（`91.7% / 100%`，`16.7–22.3 s/局`）与云端 `deepseek-flash` 五阶消融（`8.3% → 16.7%` 细化 Franka 硬件文档 → `66.7%` 轻度思考 `low` / 夹爪仅 `1.08 次/局` → `25%/33%` 动态切思考 `v2/v3` 验证 `[Thinking]` 打包正文保 `93.7%` KV 缓存）。完整数据与逐帧复盘见 [`docs/libero_vlm_ablation.md`](docs/libero_vlm_ablation.md)。

---

## 5. 架构演进：云端 API 规划 + 本地交织 VLA 双环（System-2 / System-1）

针对长程多阶段任务与 OOD 隐式语义指令，将多路时间交织作为底层 `L1` 快环，接入云端 `deepseek-flash`（`Think-low`）作为 `L2` 慢环，在 `2 × RTX 4090 + Isaac Sim 6.2` 上实现了完整的**云边异步双环闭环**（代码在 [`src/hierarchical/`](src/hierarchical/)，详细设计与公式见 [`docs/hierarchical_dual_system.md`](docs/hierarchical_dual_system.md)）：

- **窄接口 + 纯 RGB 2D 视觉提示**：云端只看原始无标注外部 RGB 图，一次输出整段带 `plan_epoch` 的规范 JSON 子任务序列（`TRACK / PICK / PLACE`）；本地 `VisualPromptTracker` 仅在 `224×224` 像素空间叠青色准星环（`< 0.3 ms/帧`），**不向任何一层传递 3D 坐标或距离真值**。
- **`0 ms` 推测推进 + 双层单调 Epoch 门控**：`50 Hz` `SkillMonitor` 在本地判定子任务完成并立即切换，消除串行阻塞式的阶段间云端停等；`AtomicBlackboard` 拦截晚到过期计划（`dropped_stale_plans`），`EpochExpFadeBlender` 丢弃在飞的上一阶段僵尸块，并以指数速度阻尼（`τ_damp = 40 ms`）+ `60 ms` 线性淡入平滑跨阶段切换。
- **多轮重规划 KV 缓存复用**：延续 `[Thinking]` 打包正文策略，在连续异常重规划中 KV Prefix Cache 命中率从 `49.3%` 爬升至 **`77.0%`**，单次重规划稳定在 `2.0–3.0 s`。

在 `310` 条 PhysX 验证的 3 技能演示（`13,182` 帧）上联合微调 `pi05_droid` LoRA（`800` 步，`loss: 1.8501 → 0.0180`，实测含通信 `118.9–120.4 ms`），在 **3 个复杂场景**（`S1` 三块动态切换、`S2` `8 cm` 越障 6 阶段分拣、`S3` 空中 `12.2 cm` 滑落扰动 + `+4.5 s` 滞后错误计划包）上完成 12 局 4 组无挑拣消融：

![Hierarchical Dual-Loop Ablation](assets/figures/hierarchical_dual_loop_ablation.png)

![S2 Hurdle Sort Side-by-Side Preview](assets/figures/hierarchical_s2_preview.png)

| 模式 | 通过数 | `S1` 挂钟时间 | `S2` 挂钟时间 | `S3` 挂钟时间 | 三场景均时间 | 均阶段间阻塞 | 均切换 Jerk RMS（300 ms） | 累计僵尸块丢弃 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_Serial_M1_Sync`（串行+同步） | `1/3` | `13.25 s` (P) | `58.21 s` (F) | `39.83 s` (F) | `37.10 s` | `10.75 s` | `715.1` | `0` |
| `A1_Serial_M2_ExpFade`（串行+交织） | **`3/3`** | `10.78 s` (P) | `40.68 s` (P) | **`21.45 s` (P)** | `24.30 s` | `9.11 s` | `573.8` | `0` |
| `A2_Async_NoEpochGate`（异步无门控） | `2/3` | `6.59 s` (P) | `27.94 s` (P) | `32.64 s` (F) | `22.39 s` | **`0.00 s`** | `645.5` | `0` |
| **`A3_Full_DualLoop`（完整双环）** | `2/3` | **`6.49 s` (P)** | **`18.87 s` (P)** | `32.41 s` (F) | **`19.26 s`** | **`0.00 s`** | **`432.2` (-33.0% vs A2)** | **`28`** |

- `S2` 6 阶段越障分拣中，`A3` 仅用 **`18.87 s`** 全部完成（黄→绿垫 `5.09 cm`、红→紫垫 `1.49 cm`），比串行 `A1`（`40.68 s`）快 **`-53.6%`**，中途一次 `PICK(red)` 空抓后云端 `1.99 s` 局部重规划直接跳过已放好的黄块。
- 若只开异步推进而不加 `EpochExpFade` 门控（`A2`），`S1` 切换 Jerk RMS 会从 `262.9` 暴涨到 `537.2`；`A3` 在全部三个场景上相对 `A2` 分别降 **`-34.7% / -23.9% / -41.6%`**，三场景均值比串行 `A1` 还低 `24.7%`。
- 诚实记录局限：`S3` 中 `A3` 虽完整跑通了 `0.20 s` 滑落检测、`77.0%` KV 缓存重规划与滞后旧 `epoch` 包拦截（`dropped_stale_plans=1`），但二次复抓受限于 100 条演示 LoRA `PICK` 的单次随机性而超时；`A2` 在 `S3` 另触发一次云端空 JSON 回复未重试。完整分析与 3 段挂钟同步实录视频见 [`docs/hierarchical_dual_system.md`](docs/hierarchical_dual_system.md) 与 [`assets/demos/`](assets/demos/)（`07_hierarchical_s2_hurdle6stage.mp4`、`08_hierarchical_s1_dynamic_switch.mp4`、`09_hierarchical_s3_perturb_recovery.mp4`）。

### 5.1 公开基准验证：`LIBERO-10`（40 局）+ `LIBERO-Chain` 超长程组合（25 局）

进一步在**官方 `LIBERO`（MuJoCo + 原生 `BDDL` 谓词）+ 官方 OpenPI `pi05_libero` 权重**（零微调，双 4090 实测 `80.9–88.8 ms` @ `20 Hz`）上跑完 **65 局**无挑拣公开基准验证（脚本 [`src/hierarchical/eval_libero_hierarchical.py`](src/hierarchical/eval_libero_hierarchical.py)，完整逐题与逐局表见 [`docs/libero_hierarchical_chain.md`](docs/libero_hierarchical_chain.md)）：

![LIBERO 65-Episode Public Benchmark Ablation](assets/figures/libero_hierarchical_65ep_ablation.png)

![LIBERO-Chain L1 3-Way Preview](assets/figures/libero_chain_l1_preview.png)

- **Track 1 — 官方 `LIBERO-10`（全 10 题 × 2 trial = 40 局）**：`M2_Interleave_ExpFade` 相对官方同步 `M1_Sync_K5` 保持 **`18/20 (90.0%)`** 成功率零掉点，同步等待从 `102.3` 步清零至 **`0.0` 步**，全量均耗时 `17.77 → 13.92 s`（**`-21.7%`**，成功局 `16.85 → 12.58 s`，**`-25.3%`**），6-DoF 动作 Jerk RMS 从 `183.0` 降至 **`47.4`（`-74.1%`）**（`10/10` 题全部大幅平滑）。
- **Track 2 — `LIBERO-Chain`（5 个 2–5 任务串联超长程场景 × 5 模式 = 25 局，共 `17` 个 `BDDL` 子目标/模式）**：

| 模式 | 全通局数 | **BDDL 子目标完成率** | 均耗时（剔除空 init） | 成功局均耗时 | 均阶段阻塞 | 均云端调用 | 累计僵尸块 / 过期包 | 全局 Jerk | 切换 Jerk RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_Flat_Pi05`（扁平 VLA） | `0/5` | `2/17 (11.8%)` | `56.00 s` | — | `0.00 s` | `0.0` | `0 / 0` | `148.7` | — |
| `A0_Serial_M1_Sync` | `2/5` | `11/17 (64.7%)` | `54.95 s` | `46.77 s` | `5.48 s` | `4.0` | `0 / 1` | `210.9` | `183.5` |
| `A1_Serial_M2_ExpFade` | `3/5` | `12/17 (70.6%)` | `50.53 s` | `42.82 s` | `7.75 s` | `4.8` | `0 / 1` | `104.0` | `203.3` |
| `A2_Async_NoEpochGate` | `3/5` | **`15/17 (88.2%)`** | `46.70 s` | **`35.65 s`** | **`0.00 s`** | `2.0` | `0 / 1` | `108.4` | `176.2` |
| **`A3_Full_DualLoop`** | `3/5` | `14/17 (82.4%)` | **`45.26 s`** | `36.84 s` | **`0.00 s`** | **`1.8`** | **`28` / `1`** | **`95.0`** | **`168.2`** |

- 在 4 组规划全通的 **`L4`（击落酒瓶回退 + `+4.5 s` 滞后包）** 上，`A3` 在总耗时（`33.91 s` vs `A0 47.82 s` / `A1 45.48 s`）、调用次数（`2` vs `6`）、全局 Jerk（`99.1`）与切换 Jerk（`155.2`）四项全部第一；在 **`L5`（中途人类抢占改规则）** 上，`A3` 单局 `37.00 s` 内连续完成 5 个官方任务（`G7→G6→[抢占]→G1→G5→G2`），仅调用 `2` 次云端且 `0.00 s` 阶段阻塞。新增的 3 次空 JSON 自动重试 watchdog 在 `A1` 上实际接住 `3` 次瞬态异常（`0` 局永久卡死）。3 段含腕部画中画的挂钟同步视频见 [`assets/demos/`](assets/demos/)（`10_libero_l4_perturb_straggler.mp4`、`11_libero_l1_4task_kitchen.mp4`、`12_libero_l5_preempt_5task.mp4`）。

---

## 6. 目录结构与快速复现

```text
.
├── src/
│   ├── scheduler/                   # 核心调度与融合库（ExpFadeBlender, EpochExpFadeBlender, MonotonicGate, CloudInterleaveScheduler）
│   ├── hierarchical/                # 云边异步双环（Isaac Sim 评测 + LIBERO-10/Chain 公开基准评测, CloudPlanner, AtomicBlackboard, SkillMonitor）
│   ├── vla_isaac/                   # π0.5 算力剖析、4×4090 多卡交织与 Isaac Sim 越障/动态追踪脚本
│   ├── vlm_dual4090/                # 双 4090 vLLM 压测脚本（M=1 vs TP=2 vs M=2 交织）
│   └── libero_closed_loop/          # LIBERO-PRO 动态思考路由（v2/v3）与细化机械臂提示词
├── scripts/
│   ├── plot_architecture_diagram.py # 复现架构图 + 交织甘特图 + 理论误差校验曲线
│   ├── plot_deepseek_interleaving.py# 复现云端交织与乱序矫正三联图
│   ├── plot_hierarchical_ablation.py# 复现云边双环 4 组消融三联图
│   └── plot_libero_hierarchical.py  # 复现 LIBERO 65 局公开基准 2×2 消融图
├── results/                         # 全部原始 JSON 数据（VLA 追踪/速度扫描、双 4090、DeepSeek 实盘 trace、84 局 LIBERO-PRO、12 局 Isaac 双环、65 局 LIBERO-10/Chain）
├── docs/                            # 底层实验记录（vla_4gpu_tracking.md, libero_vlm_ablation.md, hierarchical_dual_system.md, libero_hierarchical_chain.md）
└── assets/
    ├── figures/                     # 实验与架构 PNG 图表
    └── demos/                       # 12 段实录 MP4 对比视频 + 浏览器 60fps 轨迹播放器 (trajectory_player.html)
```

```bash
pip install -r requirements.txt

# 1. 重绘架构图、云端交织图与双环消融三联图
python scripts/plot_architecture_diagram.py
python scripts/plot_deepseek_interleaving.py
python scripts/plot_hierarchical_ablation.py
python scripts/plot_libero_hierarchical.py

# 2. 验证 ExpFadeBlender 与 MonotonicGate 核心控制逻辑
PYTHONPATH=src python -c "
from scheduler import ActionChunk, ExpFadeBlender
b = ExpFadeBlender(t_inf_nominal=0.12, tau_decay=0.04, fade_in_s=0.03)
b.push(ActionChunk(seq_id=1, t_capture=0.00, t_arrive=0.12, dt_action=0.02, actions=[[0.2, 0.0]]*10))
b.push(ActionChunk(seq_id=2, t_capture=0.03, t_arrive=0.15, dt_action=0.02, actions=[[0.3, 0.1]]*10))
assert not b.push(ActionChunk(seq_id=1, t_capture=0.00, t_arrive=0.16, dt_action=0.02, actions=[[0.0, 0.0]]*10))
print('blended action:', b.query(0.16), 'dropped_ooo:', b.dropped_ooo)
"

# 3. 对实盘 OpenAI 兼容多模态 API 复跑 M=1/2/3/4 交织与乱序矫正基准
export OPENAI_API_KEY="your_api_key"
PYTHONPATH=src python -m scheduler.cloud_interleave \
  --api-base https://api.deepseek.com/v1 \
  --model deepseek-flash \
  --concurrency 1 2 3 4 --n 24
```
