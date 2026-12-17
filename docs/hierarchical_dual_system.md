# 分层双环架构：云端 API 规划（System-2）+ 本地交织 VLA（System-1）

本文档记录将多路时间交织从“单任务动作执行”扩展到**多阶段、长程语义操作**的完整实现与 `Isaac Sim 6.2` 12 局受控消融数据。核心代码位于 [`src/hierarchical/`](../src/hierarchical/) 与 [`src/scheduler/exp_fade.py`](../src/scheduler/exp_fade.py)，原始实验数据见 [`results/hierarchical/hierarchical_metrics.json`](../results/hierarchical/hierarchical_metrics.json)。

---

## 1. 动机：为什么单独用哪一层都不够

- **纯本地 VLA（`π0.5` LoRA）**：靠双卡时间交织可以把控制频率推到 `16.7 Hz`（`T_inf ≈ 120 ms`），但泛化到 OOD 隐式语义指令（如“先拿较亮的暖色块而非红色”）或 6 阶段跨障碍编排时，微调数据量很难覆盖所有组合逻辑。
- **纯云端 VLM/LLM（`deepseek-flash`）**：单次 RTT `1.4–3.0 s`（`Think-low`），哪怕 4 路并发也只有 `2.58 Hz`，根本无法直接做动态追踪或精细抓放；若用传统的**串行阻塞式“做完一步问一次云端”**，每次阶段切换机械臂都会原地停等 `1.2–2.9 s`，长程任务接近一半的挂钟时间花在干等 API 上。
- **分层异步双环**：云端只在任务开始或异常时输出**整段带版本号的子任务序列**；本地通过 `50 Hz` 确定性状态机做 `0 ms` 推测式推进，并由双 4090 错峰 `π0.5` 持续伺服执行；两层之间靠**版本化黑板（AtomicBlackboard）**与**纯 RGB 2D 视觉提示（Visual Prompt）**隔离，不传递任何 3D 真值坐标或距离标注。

---

## 2. 三层架构与四项核心机制

```mermaid
flowchart TB
    subgraph L2["L2 慢环：云端 System-2 (DeepSeek-Flash Think-low, 1.4-3.0 s RTT)"]
        CP["CloudPlanner<br/>输入: 原始无标注 RGB + 异常事件<br/>输出: 完整 JSON SubtaskSpec 序列<br/>[Thinking] 打包正文保 KV Prefix Cache"]
    end

    subgraph BRIDGE["窄接口与版本隔离"]
        BB["AtomicBlackboard<br/>PlanSnapshot(plan_epoch, subtasks)<br/>单调 Epoch 门控: 拒绝 <= cur_epoch 晚到包"]
    end

    subgraph L1["L1 快环：本地交织 System-1 (双 RTX 4090 pi0.5 LoRA, M=2 -> 16.7 Hz)"]
        VP["VisualPromptTracker (< 0.3 ms/帧)<br/>纯 RGB 2D 追踪 + 青色准星环覆盖"]
        G0["GPU 0 Worker (port 8010, ~120 ms)"]
        G1["GPU 1 Worker (port 8011, ~120 ms)"]
    end

    subgraph L0["L0 伺服与安全护栏 (50 Hz)"]
        SM["SkillMonitor<br/>确定性终止谓词 (0 ms 推测推进)<br/>异常检测: GRIP_EMPTY / SLIP / STALL / TIMEOUT"]
        BL["EpochExpFadeBlender<br/>丢弃僵尸块 + 跨阶段指数阻尼 + 60 ms 淡入"]
        RET["L0 安全回撤 / PLACE 后越障回撤 (RETRACT)"]
    end

    CP -- "PlanSnapshot (epoch+1)" --> BB
    SM -- "STAGE_DONE (0 ms 推进)" --> BB
    SM -- "异常事件 (异步)" --> CP
    BB -- "active SubtaskSpec" --> VP
    VP -- "带准星双目 RGB + 规范短句" --> G0
    VP -- "错峰 60 ms" --> G1
    G0 -- "ActionChunk(epoch, sub_id)" --> BL
    G1 -- "ActionChunk(epoch, sub_id)" --> BL
    BL -- "平滑关节速度指令" --> RET
```

### 2.1 窄接口契约（[`schema.py`](../src/hierarchical/schema.py)）

云端被严格限制在三个规范原子技能内，避免 OOD 自由文本漂移进本地 VLA：

| 技能 | 发送给 `π0.5` 的固定规范提示词 | 本地 L0 终止谓词 | 异常默认兜底 |
|---|---|---|---|
| `TRACK` | `track and hover above the marked target` | `track_lock:<秒数>` | `HOLD` |
| `PICK` | `pick up the marked cube` | `holding_lifted` | `RETRACT_UP` |
| `PLACE` | `place the cube on the marked pad` | `placed_released` | `RETRACT_UP` |

### 2.2 四项关键机制

1. **推测式本地推进 + 后台校验（[`blackboard.py`](../src/hierarchical/blackboard.py)、[`skill_monitor.py`](../src/hierarchical/skill_monitor.py)）**：
   云端首轮一次返回全部剩余子任务；`SkillMonitor` 在 `50 Hz` 下检查夹爪开度（`1.8–6.6 cm` 判定夹持 `4.8 cm` 方块）与终止谓词，满足后通过 `advance_stage` 以 `0 ms` 延迟切换到下一阶段，仅对 `PICK`/`PLACE` 附带非阻塞后台校验请求。
2. **双层单调 Epoch 门控与僵尸块丢弃（[`exp_fade.py`](../src/scheduler/exp_fade.py)）**：
   - **计划级（黑板）**：`publish_plan` 仅接受 `plan_epoch > current_epoch`，直接丢弃因网络抖动晚到的旧版计划（`dropped_stale_plans`），防止滞后 straggler 覆盖新恢复计划。
   - **动作块级（`EpochExpFadeBlender`）**：阶段切换瞬间，双卡上仍有最多 $`M`$ 个在飞的上一阶段推理请求（最长滞后 $`T_{\mathrm{inf}} = 120\text{ ms}`$）。所有满足 $`(e_i, s_i) < (e_{\mathrm{cur}}, s_{\mathrm{cur}})`$ 的晚到块（僵尸块）直接丢弃并计入 `dropped_zombie_chunks`；在首个新阶段块到达前，机械臂对切换瞬间速度做指数阻尼（$`\tau_{\mathrm{damp}} = 40\text{ ms}`$，保持夹爪状态不变），新块到达后再以 $`T_{\mathrm{cross}} = 60\text{ ms}`$ 线性淡入：

   ```math
   v(t) = \begin{cases}
   v_{\mathrm{sw}} \exp\!\left(-\dfrac{t - t_{\mathrm{sw}}}{\tau_{\mathrm{damp}}}\right), & t_{\mathrm{sw}} \le t < t_{\mathrm{first}} \\[8pt]
   \alpha(t)\,v_{\mathrm{new}}(t) + \big(1 - \alpha(t)\big)\,v_{\mathrm{base}}, & t_{\mathrm{first}} \le t < t_{\mathrm{first}} + T_{\mathrm{cross}}
   \end{cases}
   ```

   其中 $`\alpha(t) = (t - t_{\mathrm{first}}) / T_{\mathrm{cross}}`$，$`v_{\mathrm{base}} = v_{\mathrm{sw}} \exp(-(t_{\mathrm{first}} - t_{\mathrm{sw}})/\tau_{\mathrm{damp}})`$。
3. **纯 RGB 2D 视觉提示（[`visual_prompt.py`](../src/hierarchical/visual_prompt.py)）**：
   云端只看**原始无标注**外部 RGB 图；本地 `VisualPromptTracker` 仅在 `224×224` 像素空间用颜色阈值与 `55 px` 邻域门控定位目标（`< 0.3 ms/帧`），在外摄与腕部图上叠加青色准星环（方块半径 `11/20 px`，目标垫 `16/28 px`）喂给 `π0.5`，全程不向策略暴露任何 3D 坐标、深度或距离数字。
4. **`[Thinking]` 打包正文保多轮 KV 缓存（[`cloud_planner.py`](../src/hierarchical/cloud_planner.py)）**：
   沿用 [LIBERO-PRO 消融](libero_vlm_ablation.md) 的结论：云端统一开启 `reasoning_effort="low"`、`max_tokens=6144`，将每轮 `reasoning_content` 永久打包进 `assistant.content` 的 `[Thinking]...[/Thinking]` 段落，并在最新用户消息之后的 assistant 槽位补 `reasoning_content=""`；配合滞回历史图像淘汰（保留首帧 pinned），在多次异常重规划时既保持上下文推理连贯，又复用前缀 KV 缓存。

---

## 3. 实验设置：数据采集、统一 LoRA 与 3 个复杂场景

- **硬件与仿真**：`2 × RTX 4090 (24 GB)`（PCIe `NODE`，无 NVLink），`Isaac Sim 6.2`（`RaytracedLighting`，`200 Hz` 物理、`50 Hz` 伺服、`15 Hz` 动作块），中性深灰 `StudioFloor` + 木纹桌面 + `8 cm` 深灰越障杆 + `4.8 cm` 高摩擦红/蓝/黄三方块（`μ = 1.6/1.3`）+ 绿/紫 `13×13 cm` 目标垫。
- **3 技能联合演示与微调**：
  - 采集 `310` 条经 PhysX 真实抓举验证的演示（`120 TRACK` + `100 PICK`（起始 XY 加 `±4.5 cm` 抖动）+ `90 PLACE`），跳过首帧后共 **`13,182` 帧**。
  - 在 `pi05_droid` 上用双 4090 FSDP LoRA 联合训练 **`800` 步**（`batch_size=16`，`peak_lr=1.5e-4`，余弦退火），训练 loss 从 **`1.8501 → 0.0180`**，梯度范数 **`9.32 → 0.14`**。部署时单卡占显存 `8.6 GB`，实测含 WebSocket 往返耗时 **`118.9–120.4 ms`**（与调度器设定的 `T_inf = 6 步 = 120 ms` 误差 `< 1.1 ms`）。
- **公平的 L0 `PLACE` 后回撤**：所有 4 组模式在完成 `PLACE` 且后续仍有子任务时，都会触发一次相同的确定性 `RETRACT`（以 `kp=2.8`、`v_max=0.90 rad/s` 平滑回到 `Q_INIT_ARM`，`||q - Q_INIT_ARM|| < 0.16` 提前退出，约 `0.8 s`），避免从 `-Y` 侧垫子低位直接跨障碍进入 `TRACK` 落出训练分布。
- **3 个测试场景**（均为 OOD 隐式语义或对抗扰动）：
  - **`S1_Dynamic3Cube_Switch`**：红/蓝/黄三块同时平滑运动（无障碍杆），指令要求先追踪“既非红也非蓝的三原色块（黄）”，再切蓝、再切红，每目标锁止 `1.4 s`。
  - **`S2_Hurdle6Stage_Sort`**：三块位于 `8 cm` 障碍杆 `+Y` 侧，绿/紫垫在 `-Y` 侧。指令：“先把较亮的暖色块（非红）移到绿垫，再把红块移到紫垫，蓝块不动”，对应 6 个原子阶段。
  - **`S3_Perturb_Recovery_Straggler`**：抓取红块跨杆放绿垫。在 `PICK` 完成后进入 `PLACE` 第 `0.45 s` 时，注入真实物理滑落扰动（将红块击落至 `12.2 cm` 外的 `(0.51, 0.18)`，距蓝/黄干扰块均 `>= 9.5 cm`，并将夹爪强制合空），同时注入一条延迟 `+4.5 s` 到达的过期旧 `epoch` 计划包（目标错误指向 `purple_pad`）。
- **4 组受控消融**：
  - `A0_Serial_M1_Sync`：串行单步阻塞调用云端 + `M=1` 同步 Chunk-8（每 27 步重规划）。
  - `A1_Serial_M2_ExpFade`：串行单步阻塞调用云端 + `M=2` 错峰交织 `ExpFade`。
  - `A2_Async_NoEpochGate`：整段异步规划 + `0 ms` 推测推进 + `M=2` `ExpFade`（**关闭**僵尸块门控与跨阶段阻尼）。
  - `A3_Full_DualLoop`：完整双环（整段异步 + `0 ms` 推进 + `EpochExpFade` 僵尸块门控 + 跨阶段阻尼 + `M=2` `ExpFade`）。

---

## 4. 12 局受控消融实测结果

![Hierarchical Dual-Loop 4-Way Ablation](../assets/figures/hierarchical_dual_loop_ablation.png)

> 统计口径说明：对异步模式（`A2/A3`），`云端冻结` 仅计入首轮阻塞等待；异常触发后的 `RECOVERING` 回撤与等待云端重规划时间已包含在 `执行时长` 内，并单独在 `重规划等待` 列列出，**不做重复累计**。`切换 Jerk RMS / Peak` 统计每次阶段切换后 `300 ms` 窗口（`15` 步）内的关节空间 Jerk（单位 `rad/s³`）。全部 12 局无挑拣（`S1/S2` 取自 `dual_v2`，`S3` 取自修复扰动落点几何重叠后的 `dual_v2_s3` 同批 4 局）。

### 4.1 逐局明细

| 场景 | 模式 | 结果 | 执行 / 重规划等待 / 云端冻结 | **总挂钟时间** | 阶段间阻塞 | 云端调用 | 僵尸块丢弃 / 过期包拦截 | 全局 Jerk | **切换 Jerk RMS (Peak)** | 追踪均误差 | 终态误差 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`S1`** | `A0_Serial_M1_Sync` | PASS | `5.06 / 0.00 / 8.19 s` | `13.25 s` | `5.56 s` | `4` | `0 / 0` | `420.5` | `284.8 (1168.4)` | `8.49 cm` | 黄→蓝→红 |
| | `A1_Serial_M2_ExpFade` | PASS | `4.82 / 0.00 / 5.96 s` | `10.78 s` | `4.59 s` | `4` | `0 / 0` | `272.9` | `262.9 (966.9)` | `6.99 cm` | 黄→蓝→红 |
| | `A2_Async_NoEpochGate` | PASS | `4.88 / 0.00 / 1.71 s` | `6.59 s` | **`0.00 s`** | `1` | `0 / 0` | `351.7` | `537.2 (1263.7)` | `6.89 cm` | 黄→蓝→红 |
| | **`A3_Full_DualLoop`** | **PASS** | `4.84 / 0.00 / 1.65 s` | **`6.49 s`** (`-51.0%` vs A0) | **`0.00 s`** | `1` | **`4` / `0`** | `370.6` | **`350.9` (`-34.7%` vs A2)** | `6.89 cm` | 黄→蓝→红 |
| **`S2`** | `A0_Serial_M1_Sync` | FAIL | `37.00 / 0.00 / 21.21 s` | `58.21 s` | `19.67 s` | `10` | `0 / 0` | `483.8` | `845.0 (4717.0)` | `5.72 cm` | 黄 `6.92 cm` / 红未抓 |
| | `A1_Serial_M2_ExpFade` | PASS | `25.20 / 0.00 / 15.48 s` | `40.68 s` | `13.57 s` | `9` | `0 / 0` | `494.3` | `721.4 (3745.3)` | `6.22 cm` | 黄 `3.67 cm` / 红 `4.64 cm` |
| | `A2_Async_NoEpochGate` | PASS | `25.88 / 1.58 / 2.06 s` | `27.94 s` | **`0.00 s`** | `3` | `0 / 0` | `511.0` | `723.7 (3475.7)` | `5.81 cm` | 黄 `3.27 cm` / 红 `2.17 cm` |
| | **`A3_Full_DualLoop`** | **PASS** | `17.24 / 1.40 / 1.63 s` | **`18.87 s`** (`-53.6%` vs A1) | **`0.00 s`** | `5` | **`12` / `0`** | **`389.1`** | **`551.0` (`-23.9%` vs A2)** | `6.20 cm` | 黄 `5.09 cm` / 红 **`1.49 cm`** |
| **`S3`** | `A0_Serial_M1_Sync` | FAIL | `31.00 / 0.00 / 8.83 s` | `39.83 s` | `7.01 s` | `5` | `0 / 0` | `602.1` | `1015.5 (4128.5)` | `6.86 cm` | 未通过初次 `PICK` |
| | **`A1_Serial_M2_ExpFade`** | **PASS** | `10.62 / 0.00 / 10.83 s` | **`21.45 s`** | `9.18 s` | `7` | `0 / 1` | `419.7` | `737.2 (4153.3)` | `7.27 cm` | 滑落后复抓，红 **`2.91 cm`** |
| | `A2_Async_NoEpochGate` | FAIL | `31.00 / 2.74 / 1.64 s` | `32.64 s` | **`0.00 s`** | `3` | `0 / 1` | `494.1` | `675.5 (3210.2)` | `6.78 cm` | 重规划返回空 JSON 卡住 |
| | `A3_Full_DualLoop` | FAIL | `31.00 / 6.90 / 1.41 s` | `32.41 s` | **`0.00 s`** | `6` | **`12` / `1`** | `527.2` | **`394.7` (`-41.6%` vs A2)** | `7.70 cm` | 滑落检测/重规划成功，复抓未中 |

### 4.2 三场景均值汇总

| 模式 | 通过数 | 均总挂钟时间 | 均阶段间阻塞 | 均云端冻结 | 均重规划等待 | 均切换 Jerk RMS | 均切换 Jerk Peak | 累计拦截僵尸块 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_Serial_M1_Sync` | `1/3` | `37.10 s` | `10.75 s` | `12.74 s` | `0.00 s` | `715.1` | `3338.0` | `0` |
| `A1_Serial_M2_ExpFade` | **`3/3`** | `24.30 s` | `9.11 s` | `10.76 s` | `0.00 s` | `573.8` | `2955.2` | `0` |
| `A2_Async_NoEpochGate` | `2/3` | `22.39 s` | **`0.00 s`** | `1.80 s` | `1.44 s` | `645.5` | `2649.9` | `0` |
| **`A3_Full_DualLoop`** | `2/3` | **`19.26 s`** | **`0.00 s`** | **`1.56 s`** | `2.77 s` | **`432.2`** | **`1942.3`** | **`28`** |

![S2 Wall-Clock Side-by-Side Preview](../assets/figures/hierarchical_s2_preview.png)

同屏挂钟同步实录视频（含 `A1` 等待云端时的真实冻结叠层）：
- `S2` 越障 6 阶段分拣（`1.5×`）：[`assets/demos/07_hierarchical_s2_hurdle6stage.mp4`](../assets/demos/07_hierarchical_s2_hurdle6stage.mp4)
- `S1` 三目标动态切换（`1.0×`）：[`assets/demos/08_hierarchical_s1_dynamic_switch.mp4`](../assets/demos/08_hierarchical_s1_dynamic_switch.mp4)
- `S3` 滑落扰动 + 滞后包（`1.5×`）：[`assets/demos/09_hierarchical_s3_perturb_recovery.mp4`](../assets/demos/09_hierarchical_s3_perturb_recovery.mp4)

### 4.3 `A3` 异常重规划的 KV Prefix Cache 命中率

得益于将 `reasoning_content` 永久打包为 `[Thinking]...[/Thinking]` 正文，连续多轮重规划的前缀缓存命中率稳步抬升，单次带视觉推理的重规划耗时压在 `2.0–3.0 s`：

| 场景 / Epoch | 触发事件 | 耗时 | Reasoning Tokens | KV Cache 命中 / 总 Prompt Tokens | 命中率 |
|---|---|---:|---:|---:|---:|
| `S2 / E2` | `GRIP_EMPTY` | `1.99 s` | `169` | `768 / 1559` | `49.3%` |
| `S3 / E2` | `GRIP_EMPTY` | `2.22 s` | `47` | `768 / 1281` | `60.0%` |
| `S3 / E3` | `SLIP`（扰动） | `2.55 s` | `106` | `1280 / 1811` | `70.7%` |
| `S3 / E4` | `GRIP_EMPTY` | `2.99 s` | `100` | `1792 / 2402` | `74.6%` |
| `S3 / E5` | `TIMEOUT` | `2.08 s` | `76` | `2304 / 2991` | **`77.0%`** |

---

## 5. 结论、踩坑记录与局限性

### 有效结论
1. **消除阶段间云端停等**：三场景下 `A2/A3` 将 `inter_stage_stall` 从 `9.11–10.75 s` 降至 **`0.00 s`**；`S1` 总时间 `10.78 → 6.49 s`（`-39.8%`），`S2` `40.68 → 18.87 s`（`-53.6%`）。在 `S2` 中 `A3` 遇到一次 `PICK(red)` 空抓后，DeepSeek 基于原始 RGB 准确识别黄块已在绿垫上，局部重规划直接跳过前三步，仅下发剩余 `TRACK(red)→PICK(red)→PLACE(purple_pad)`。
2. **僵尸块门控 + 跨阶段阻尼必须配套异步推进**：对比 `A2` 与 `A1`，如果只开 `0 ms` 异步推进而不做 Epoch 门控，在飞的旧阶段 chunk 会在切换瞬间把 `S1` 的切换 Jerk RMS 从 `262.9` 拉高到 `537.2`（`+104%`）；加上 `EpochExpFade` 后，`A3` 在 `S1/S2/S3` 全部三个场景上相对 `A2` 分别压低切换 Jerk RMS **`-34.7% / -23.9% / -41.6%`**，三场景均值从 `645.5` 降至 **`432.2`（`-33.0%`）**，累计拦截 `28` 个僵尸块，并比串行 `A1` 还低 `24.7%`。
3. **滞后计划拦截与滑落检测**：`S3` 中 `A1/A2/A3` 均在 `0.20–0.22 s` 内检出 `SLIP`，且延迟 `+4.5 s` 到达的过期旧 `epoch` 错误计划均被黑板单调门控拦截（`dropped_stale_plans = 1/1`）。

### 实测踩坑与诚实局限
1. **底层 `PICK` 原语方差仍是长程成功率瓶颈**：`A1` 在 `S3` 一次复抓成功（`2.91 cm`），而 `A3` 虽然完整走通了 `0.20 s` 滑落检测、多轮重规划（`77.0%` KV 缓存）与 straggler 拦截，但两次复抓受限于 100 条演示微调出的 `π0.5` Flow-Matching `PICK` 随机性（一次 `GRIP_EMPTY`、一次 `TIMEOUT`）未能落盘。双环调度器本身并未出错；要提高长程通过率，应优先扩充 `PICK` 演示覆盖（如 `300+` 条并加入更宽的 XY/Z 扰动）或改用闭环力/触觉判停。
2. **云端空 JSON 回复的 watchdog 缺口**：`S3` 中 `A2` 在 `t=20.10 s` 收到一条正文为空的 API 响应（`No JSON object found in planner reply`），因为当前 `eval_hierarchical_benchmark.py` 捕获异常后未自动重发或退回重试状态，导致 `A2` 停在 `RECOVERING` 直到超时。生产部署必须为 `RECOVERING` 增加超时重试与指数退避。
3. **`PLACE` 后回撤与交接分布对齐**：首轮试跑（`dual_v1`）暴露出两个典型技能拼接问题：① `PLACE` 结束后末端停在 `-Y` 侧垫子，直接切 `TRACK` 落出训练分布导致原地等 `8 s` 超时（加入统一 L0 `RETRACT` 后 `S2` 全部 3 组 `M=2` 通关）；② `TRACK` 锁止半径初始设为 `7.5 cm`，大于 `PICK` 演示 `±4.5 cm` 抖动，收紧到 `4.4 cm` 并增加 `z <= 0.225 m` 后显著减少了初次空抓。
4. **统计样本量与颜色分割前提**：本轮 4 组消融每场景为单次受控运行（共 12 局），适合验证机制生效与延迟/平滑度趋势，尚不足以给出 `PICK` 成功率的窄置信区间；`VisualPromptTracker` 当前使用标定 RGB 阈值以换取 `< 0.3 ms/帧` 延迟，迁移到真实杂乱背景时应替换为轻量开放词表 2D 追踪器（如 Cutie / SAM2 / YOLOE）。
