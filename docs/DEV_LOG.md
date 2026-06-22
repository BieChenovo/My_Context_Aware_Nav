# 📝 RL_Navigation 开发日志

## 第一部分：项目整体架构梳理 (The Big Picture)

本项目原作者实现了一个**基于图神经网络（GNN）和深度强化学习（SAC）的无地图导航算法**。我们将它的架构分为三个核心模块：

### 1. 🧠 算法大脑 (强化学习与神经网络)
*   **`model.py`**：定义了网络结构。整体数据流为 **GAT Encoder → GraphLSTM（时序记忆）→ Decoder → Pointer**。输入为“图节点特征”，输出为对邻居节点的概率分布。`IntrinsicCuriosityModule` 作为独立模块挂在外部，提供内在奖励。
*   **`driver.py`**：SAC 算法的训练主控程序。维护全局网络与 19 槽位的 replay buffer（含 LSTM stored hidden states），并行训练 SAC + ICM，把内在奖励注入 reward。
*   **`worker.py` / `test_worker.py`**：分布式采样器。被 Ray 框架调用在环境里 rollout，**跨步骤携带 LSTM hidden state**，把 (s, a, r, s', hidden_in, next_hidden_in) 写入 replay buffer。
*   **`parameter.py` / `test_parameter.py`**：训练 / 推理两端的全局超参数。新增 `USE_LSTM`、`USE_ICM`、`LSTM_HIDDEN_DIM`、`ICM_BETA`、`INTRINSIC_REWARD_SCALE` 等开关，可一键消融。

### 2. 🦴 拓扑神经 (图构建模块)
*   **`node.py`**：定义单个路标点。包含坐标、前往目标的向量、以及最重要的 **Utility（效用值：周围未探索区域的数量）**。
*   **`graph_generator.py`**：核心构图器。根据机器人脑子里的地图（`robot_belief`），在安全的空地上均匀撒点，并用 KNN 连线，剔除穿墙的连线。
*   **`graph.py`**：底层的图论算法（提供 A* 寻路功能）。

### 3. 🤖 物理躯体 (环境与传感器)
*   **旧躯体（原作者的 2D 简易仿真）**：
    *   `env.py`（基于 Numpy 数组的 2D 瞬移环境，自带上帝视角的真值图 `ground_truth`）。
    *   `sensor.py`（通过读取 PNG 图片和坐标计算来假装激光雷达）。
*   **新躯体（我们正在接入的 3D ROS/Gazebo）**：
    *   **`gazebo_env.py`**（我们从头编写的 ROS 中间件，用于替换旧的 `env.py`，连接真实的物理引擎）。

---

## 第二部分：修改日志 (Changelog)

### 🛠️ 1. 环境配置与底层打通
*   **环境隔离配置**：创建了独立的 Conda 环境 `context_nav`，严格对齐 `Python 3.10.8` 和 `PyTorch 1.12.0+cu116`。
*   **ROS 与 Conda 跨界桥接**：在 Conda 环境中执行了 `pip install rospkg pyyaml defusedxml netifaces`，成功解决了 Conda 虚拟环境无法调用 Ubuntu 系统底层 ROS `rospy` 库的报错。

### 🐛 2. 原代码 Bug 修复与妥协 (Bug Fixes & Trade-offs)
*   **放弃 Ray 的 GPU 调用**：
    *   *问题*：WSL 下的 Ray 多进程框架无法正确识别虚拟化的 GPU 资源，导致 `No available node types can fulfill resource request {'GPU': 1.0}`。
    *   *修改*：在 `test_parameter.py` 中强制设置 `USE_GPU = False` 和 `NUM_GPU = 0`。在测试（Inference）阶段完全使用 CPU 运行，绕过了 Ray 的分配 Bug。
*   **放弃实时 GUI 弹窗**：
    *   *问题*：Ray 的子进程无法继承主进程的 `DISPLAY` 环境变量，导致 Matplotlib 只能使用 `Agg` 哑后端，强行调用 `plt.show()` 会导致程序卡死。
    *   *修改*：放弃实时弹窗展示，改为依赖代码自动生成的 `.gif` 文件，以及后台保存的 `.png` 快照来验证结果。
*   **修复 Numpy 数组广播报错 (Bug Fix)**：
    *   *位置*: `node.py` (第 41、49 行)
    *   *修改*: 将过时的判断语句 `if observed_frontiers !=[]` 替换为更安全的 `if len(observed_frontiers) > 0`，解决了新版 Numpy 形状不匹配导致的崩溃。同时修复了第 15 行 `self.utiliy` 的拼写错误。

### 🚀 3. 核心移植：编写 `gazebo_env.py` (Core Milestone)
为了将算法从 2D 图片迁移到 3D Gazebo，我们实现了以下核心逻辑：
1.  **坐标系转换**：编写了 `world_to_pixel` 和 `pixel_to_world`，成功将 Gazebo 中的物理坐标（米）与算法需要的栅格坐标（像素）进行双向映射（设定 `resolution = 0.05`）。
2.  **雷达建图映射 (Scan to Map)**：
    *   订阅了 ROS 的 `/scan` 话题。
    *   编写了 `Bresenham` 画线算法，根据真实的激光测距数据，实时在 `robot_belief` (Numpy 数组) 中画出白色的“可行区域”和黑色的“障碍物边界”，成功取代了原代码中作弊的 `ground_truth`。
3.  **图节点生成对接**：在真实的雷达扫描图上，成功调用原作者的 `Graph_generator` 生成了合法的拓扑导航红点，并修复了因为缺少 `Frontiers` 导致的 `zero-dimensional arrays cannot be concatenated` 报错。

### 🎯 5. DWA 局部规划器接入 (DWA Local Planner)
*   **控制层升级**：引入 DWA（Dynamic Window Approach）替代 PID 直线追踪。
*   **实现要点**：
    *   在 `odom_cb` 中增加 `robot_vel_linear`、`robot_omega` 订阅，供 DWA 状态估计；
    *   新增 `move_robot_to_dwa`：以 RL 输出的 Local Goal 为目标，从 `robot_belief` 提取障碍物，调用 `dwa_control` 生成 (v, omega) 指令；
    *   保留超时、卡住检测、Ctrl+C 中断等逻辑；
    *   通过 `test_parameter.USE_DWA` 切换 DWA / PID 模式，默认启用 DWA。

### 🎮 4. 控制闭环与 PID 底盘控制 (Control Loop & move_robot_to)
*   **控制闭环**：`gazebo_test_worker.py` 中 Policy Net 输出的 `next_position`（像素坐标）→ `env.step(next_position)` → `pixel_to_world` → `move_robot_to(target_world)`，形成完整闭环。
*   **PID 底盘控制**：重写 `move_robot_to`，实现：
    *   角度环 PID（kp=2.0, ki=0.1, kd=0.05），朝向目标平滑转向；
    *   线速度按距离与角度误差调节，接近目标时减速，大角度偏差时先原地转向；
    *   支持超时（15s）、卡住检测（1.2s 内位移 < 1.5cm 则停止）、Ctrl+C 中断；
    *   速度限制符合 TurtleBot3 Burger（linear ≤ 0.22 m/s, angular ≤ 2.84 rad/s）。
*   **目标点与中断**：目标点默认改为 (1, 1) 避免卡墙；支持 Ctrl+C 快速中断；目标可在 `test_parameter.GAZEBO_TARGET_POSITION` 配置。
*   **障碍物膨胀**：柱子等障碍原先只记单点，导致图节点穿过障碍、小车在柱前点头卡住。现对每个障碍点做圆盘膨胀（默认 4px≈0.2m），可配置 `GAZEBO_OBSTACLE_INFLATION_PX`。

### 🧠 6. 认知架构改造：LSTM 时序记忆 + ICM 内在好奇心 (Algorithm Upgrade)
*对应阶段二两大痛点（"缺乏时序记忆"、"稀疏奖励难收敛"），完成端到端落地，覆盖 model / worker / driver / inference 全链路。*

**6.1 网络结构 (`model.py` 重设计)**
*   **整体数据流**：`node_inputs → initial_embedding → GAT Encoder → masked-mean 图级摘要 → GraphLSTM → memory 残差广播回节点 → Decoder → Pointer / Q-Head`。
*   **`GraphLSTM`**：对外暴露 **batch-first hidden**（`(B, num_layers, hidden_dim)`），让 `nn.DataParallel` 的 dim=0 scatter 可以无缝切分；内部再 `permute` 回 PyTorch LSTM 原生 `(L, B, H)`。
*   **`IntrinsicCuriosityModule`**：独立的 Forward + Inverse 双模型；`forward_loss` 即时作为 per-sample 内在奖励，`total_loss = beta*Lf + (1-beta)*Li` 用于 ICM 优化器。
*   **接口契约**：`PolicyNet.forward(..., lstm_hidden=None, return_hidden=False)` 默认完全向后兼容；`return_hidden=True` 时额外返回 batch-first 新 hidden。`extract_graph_state` 提供给 ICM 使用的 mask-aware 图级 state 表征。

**6.2 数据流改造：stored hidden states (R2D2 风格)**
*   **replay buffer 从 15 → 19 slot**：新增 `lstm_h_in / lstm_c_in / next_lstm_h_in / next_lstm_c_in`。worker rollout 时记录"本步 policy 实际用到的 hidden"，训练时直接复用，避免轨迹采样的复杂度。
*   **Critic 默认无状态**：`QNet(use_lstm=False)`，避免双重 hidden 维护；可通过 `USE_LSTM_QNET=True` 启用。
*   **每 episode reset**：worker / test_worker / gazebo_test_worker 在 episode 开始时 `self.lstm_hidden = None`，确保跨 episode 不串记忆。

**6.3 训练主循环 (`driver.py`)**
*   构造 `PolicyNet(use_lstm=USE_LSTM)` 与 `QNet(use_lstm=USE_LSTM_QNET)`，新建 `IntrinsicCuriosityModule` + 独立 Adam。
*   **每个 mini-batch**：
    1.  `extract_graph_state` 取 `state / next_state` (no_grad，避免污染 policy 梯度)；
    2.  `icm_out = icm(state, next_state, action)` → `icm_optimizer.step()`；
    3.  `reward = extrinsic + INTRINSIC_REWARD_SCALE * icm_out['intrinsic_reward']`，再走标准 SAC；
    4.  policy 前向时传 `lstm_hidden_in` / `next_lstm_hidden_in` 实现 stored hidden 训练。
*   **TensorBoard 新增曲线**：`Losses/ICM Forward`、`Losses/ICM Inverse`、`Perf/Intrinsic Reward`。
*   **checkpoint** 新增 `icm_model` / `icm_optimizer`，断点恢复自动加载。

**6.4 Inference 端兼容 (`test_worker.py` / `gazebo_test_worker.py`)**
*   `TestWorker` / `GazeboTestWorker` 维护 `self.lstm_hidden`，每个 episode reset；`select_node` 内 `policy(..., lstm_hidden=hidden_in, return_hidden=True)` 跨步累积。
*   `gazebo_test_worker.load_checkpoint` 升级：按 `test_parameter.USE_LSTM` 构造网络，**默认 `strict=False`**，自动打印 `missing_keys` / `unexpected_keys`：
    *   老 checkpoint（无 `graph_lstm.*`）→ LSTM 随机初始化（等价无时序记忆），可应急运行；
    *   新 checkpoint + `USE_LSTM=False` → LSTM 权重被忽略，走原版路径；
    *   完整新权重 → 全部精确加载。
*   `test_parameter.py` 新增 `USE_LSTM` / `LSTM_HIDDEN_DIM` / `LSTM_LAYERS` / `CHECKPOINT_STRICT_LOAD` 四个 inference 端开关，必须与训练端 `parameter.py` 对齐。

**6.5 消融实验入口**
| 模型变体 | `parameter.py` 设置 |
|---|---|
| Base | `USE_LSTM=False, USE_ICM=False` |
| Base + LSTM | `USE_LSTM=True, USE_ICM=False` |
| Base + ICM | `USE_LSTM=False, USE_ICM=True` |
| Ours (完整) | `USE_LSTM=True, USE_ICM=True` |

**6.6 自检测试结果**
*   端到端 fake-batch smoke test：ICM forward/inverse loss、SAC policy/Q backward 全跑通；`logp.exp().sum(-1) == 1.0`；DataParallel-friendly batch-first hidden 形状验证通过。
*   Inference sanity test：老 checkpoint 兼容加载（缺 4 个 LSTM key 仅警告）、新 checkpoint 严格匹配（missing=0 unexpected=0）、跨 5 步 `|h|.mean` 从 0.12 → 0.22 单调演化（证明 hidden 真在累积时序信息）。
*   ⚠️ **训练首期建议**：`INTRINSIC_REWARD_SCALE` 调到 0.01 ~ 0.1，否则 ICM 早期 forward_loss 数值过大会主导 SAC reward；待 forward model 收敛后再视情况调高或退火。

---

## 第三部分：下一步研发路线图 (Roadmap & TODOs)

### 📍 阶段一：混合决策与底层控制升级 (Engineering & Control)
*当前 PID 虽已能运行，但在复杂狭窄或动态环境中仍显死板，需升级为混合架构。*
*   **[x] 引入 DWA 局部规划器**：已实现。将 RL 输出的 Local Goal 发送给 DWA，由 DWA 考虑运动学约束与避障生成 (v, omega)。可通过 `USE_DWA=True/False` 切换。
*   **[ ] 实现“陷入-逃逸”双模态切换机制 (Hybrid Decision)**：
    *   **监控器**：在 `gazebo_test_worker.py` 中编写监控逻辑，检测机器人是否陷入死胡同或发生震荡（如当前已有的卡住检测）。
    *   **逃逸策略**：一旦触发卡死，主动剥夺 DRL 的控制权，将控制权移交给基于规则的“前沿点（Frontier）探索算法”，强制引导机器人走出局部极小值区域。
    *   **恢复策略**：脱困后，平滑切回 DRL 上下文感知导航模式。

### 🧠 阶段二：认知架构改造与好奇心机制 (Algorithm & Network) ✅ 已完成
*深入 PyTorch 核心代码，解决原模型“缺乏时序记忆”和“稀疏奖励收敛难”的两大痛点。详见第二部分 §6。*
*   **[x] 引入时序记忆网络 (LSTM)**：已实现。
    *   `model.py` 新增 `GraphLSTM`（batch-first hidden，DataParallel-friendly），位于 Encoder 与 Decoder 之间。
    *   `worker.py` 跨步骤携带 `self.lstm_hidden`，replay buffer 扩展至 19 slot 存储 stored hidden states。
    *   `driver.py` 训练时复用 hidden（R2D2 风格）；`test_worker.py` / `gazebo_test_worker.py` inference 端也跨步累积，已验证 `|h|.mean` 单调演化。
*   **[x] 编写内在好奇心模块 (ICM)**：已实现。
    *   `model.IntrinsicCuriosityModule` 含 Forward + Inverse 双模型；MSE → intrinsic reward。
    *   `driver.py` 独立 Adam 优化 ICM，并把 `INTRINSIC_REWARD_SCALE * r_i` 注入 SAC reward；checkpoint 同步保存。
    *   TensorBoard 新增 `Losses/ICM Forward`、`Losses/ICM Inverse`、`Perf/Intrinsic Reward` 三条曲线便于监控。

### 📊 阶段三：重新训练与对比实验 (Training & Validation)
*模型改造完成后，原作者的权重将失效，必须从零开始重新训练并收集论文图表数据。*
*   **[ ] 奖励函数重塑与 2D 环境重训**：
    *   *✅ 代码已就绪*：`driver.py` 已把 ICM 内在奖励融入 SAC reward；`INTRINSIC_REWARD_SCALE` 可控制混合比例与退火节奏。
    *   *待办*：剥离环境对 `ground_truth` 真值图的依赖；在轻量级 2D `DungeonMaps` 中启动分布式训练（Ray），收集 TensorBoard 曲线。
    *   *训练首期 tips*：建议把 `INTRINSIC_REWARD_SCALE` 设为 0.01 ~ 0.1，等 ICM forward_loss 收敛到稳定量级再视情况上调。
*   **[ ] 消融实验设计 (Ablation Study)**：
    *   *✅ 入口已就绪*：只需调整 `parameter.py` 中 `USE_LSTM` × `USE_ICM` 即可拿到 Base / Base+LSTM / Base+ICM / Ours 四种模型。
    *   *待办*：分别训练并测试四种模型，绘制论文对比表格 / 曲线。建议每个变体保存到独立 `FOLDER_NAME`（如 `backup_base` / `backup_ours`）。
*   **[ ] 终极 Gazebo 实机验证**：
    *   将自己训练出的最优权重（`checkpoint.pth`）部署到 Gazebo 复杂动态环境中（`gazebo_test_worker.py` 已支持新权重加载，注意把 `test_parameter.CHECKPOINT_STRICT_LOAD` 切为 `True` 以严格校验）。
    *   录制带有“双模态自动切换”和“DWA平滑避障”的高质量实机演示视频。