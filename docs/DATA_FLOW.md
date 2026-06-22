# RL_Navigation 数据流梳理

## 全局常量 (`parameter.py`)

| 常量 | 值 | 作用 |
|------|-----|------|
| `INPUT_DIM` | 7 | 每个节点输入特征的维度 |
| `EMBEDDING_DIM` | 128 | GAT / LSTM 内部隐层维度 |
| `NODE_PADDING_SIZE` | 360 | 最大节点数，所有节点张量零填充到此值 |
| `K_SIZE` | 20 | 每个节点连接的最邻近邻居数 |
| `GRID_POINTS` | 55 | 均匀采样网格密度（55×55=3025 个候选点） |
| `BATCH_SIZE` | 64 | SAC 训练批次大小 |
| `REPLAY_SIZE` | 10000 | 经验回放缓冲区容量 |
| `GAMMA` | 1 | 折扣因子 |
| `LR` | 1e-5 | 策略网络学习率 |
| `USE_LSTM` | True | 是否启用 LSTM 时序记忆 |
| `USE_ICM` | True | 是否启用 ICM 内在好奇心模块 |
| `ICM_BETA` | 0.2 | ICM 前向模型损失权重 |
| `ICM_ETA` | 1.0 | 内在奖励缩放 |

---

## 1. 地图输入 → 像素网格

**所在文件**: `env.py` / `gazebo_env.py`

### 1a 仿真模式 (`env.py`)

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 读取地图PNG | `import_ground_truth_pp()` | 从 `DungeonMaps/pp/train/` 读取PNG，解析起始点(209)、目标点(68)、障碍物(≤80且≥60)和自由空间(>150)，得到 `ground_truth(H, W)` |
| 初始化信念 | `begin()` | `robot_belief` 全初始化为 127(未知)，形状 `(H, W)` |
| 模拟LiDAR | `update_robot_belief()` → `sensor_work()` | 以机器人为中心，传感器范围 `sensor_range=80` 像素内模拟 360° 扫描，更新 `robot_belief`: 255=自由, 1=障碍, 127=未知 |
| 前沿检测 | `find_frontier()` | 先 4 倍下采样 `robot_belief`，再查找与未知区域(127)相邻的自由空间像素(255)作为前沿点，返回 `frontiers(F, 2)` |

### 1b Gazebo 真机模式 (`gazebo_env.py`)

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| ROS话题订阅 | `scan_cb()` | 订阅 `/odom`(位姿)和 `/scan`(激光)，逐束 Bresenham 追踪更新 `robot_belief` |
| 坐标转换 | `world_to_pixel()` / `pixel_to_world()` | Gazebo世界坐标(米) ↔ 像素坐标，分辨率 `0.05m/px` |
| 前沿检测 | `find_frontier()` | 与仿真模式相同逻辑 |

---

## 2. 节点坐标生成

**所在文件**: `graph_generator.py`

### 2a 均匀候选点生成（一次性）

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 全局网格采样 | `generate_uniform_points()` | 在整个地图范围 `(map_x, map_y)` 上生成 `GRID_POINTS×GRID_POINTS` 的均匀网格 （默认 55×55=3025 个候选点）。`x = linspace(0, map_x-1, n)`, `y = linspace(0, map_y-1, n)`, `meshgrid` 后展开为 `(3025, 2)` |

### 2b 每步节点生成

`generate_node_coords(robot_location, robot_belief)` 每步按当前信念地图重新生成节点：

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 自由空间提取 | `free_area(robot_belief)` | 找出 `robot_belief == 255` 的所有像素坐标 → `(F_pixels, 2)` |
| 候选点筛选 | `np.intersect1d(free_area, uniform_points)` | 均匀网格点与当前已知自由空间求交集，仅保留落在已探索自由区域的候选点 |
| 安全距离过滤 | `_min_obstacle_dist()` 逐一检查 | 若 `safety_margin_px > 0`，剔除距任意障碍物不足 `safety_margin_px` 像素的节点(默认 4px) |
| 起点/终点强制保留 | `np.concatenate([robot_loc, target, candidates])` | 机器人当前位置和目标位置始终作为图节点，拼接在数组最前面 |
| 去重 | `unique_coords()` | 用复数技巧 `x + y*1j` 去重，返回 `node_coords(N, 2)`，N < 360 |

---

## 3. 图边构建

**所在文件**: `graph_generator.py` + `graph.py`

### 3a KNN 连边

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| KNN索引构建 | `sklearn.NearestNeighbors(n_neighbors=K_SIZE=20)` | 在 `node_coords(N,2)` 上建 k-d 树，查询每个节点的20个最近邻 |
| 遍历节点对 | 双层循环 | 对每个节点 `p` 的每个最近邻 `neighbour`，检查能否连边 |
| 碰撞检测 | `check_collision(start, end, robot_belief)` | 四连通直线追踪 + 安全走廊检测(详见下方) |
| 加边 | `graph.add_node()` + `graph.add_edge()` | 无碰撞则双向加边，边权为欧氏距离 |

### 3b 碰撞检测 `check_collision()`

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 坐标取整 | `.round()` | 起终点四舍五入到整数像素 |
| 直线追踪 | 四连通变体算法 | `error = dx - dy`；`error>0` 则走 x，`error≤0` 则走 y，不斜走。逐像素检查是否为障碍物(1)或未知(127)，遇之则返回 True(有碰撞) |
| 安全走廊 | 每3像素抽样 `(2*margin+1)×(2*margin+1)` 窗口 | 检查路径像素周围 `safety_margin_px` 范围内是否有障碍物，有则返回 True |

### 3c 图数据结构 (`graph.py`)

```python
class Graph:
    nodes: set[str]                             # 节点ID集合
    edges: dict[str, dict[str, Edge]]           # 邻接表

class Edge:
    to_node: str    # 目标节点ID
    length: float   # 边权重（欧氏距离）
```

示例:
```python
edges = {"0": {"3": Edge("3", 45.2), "7": Edge("7", 32.1)}, ...}
```

---

## 4. 节点效用计算

**所在文件**: `node.py`

`Node(coords, frontiers, robot_belief, target_position)`:

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 方向向量 | `get_direction_vector()` | 计算节点到目标的单位方向 `[dx, dy, mag]`，mag 裁剪到 80 |
| 可观测前沿 | `initialize_observable_frontiers()` | 筛选距离 < 70像素的前沿点，逐一 Bresenham 碰撞检测，无障碍者加入 `observable_frontiers` 列表 |
| 节点效用 | `get_node_utility()` | 返回 `len(observable_frontiers)`，随后二值化: 0→0, >0→1 |
| 前沿更新 | `update_observable_frontiers()` | 步进时移除已观测前沿、添加新前沿，若前沿数<5则置零效用 |

---

## 5. A* 路径规划

**所在文件**: `graph.py` → `graph_generator.py`

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 查找起终点索引 | `find_index_from_coords()` | 在 `node_coords` 中按欧氏距离最近匹配起终点节点索引 |
| A*搜索 | `a_star(start, destination, node_coords, graph)` | 标准 A*: 曼哈顿启发式 `h = |dx| + |dy|`，开/闭列表管理，代价更新 |
| 返回路径 | → `(route: list[int], cost: float)` | 节点索引序列 + 总路径代价 |

**用途**:
- `env.step()`: 在地面真值图上计算 A* 距离变化作为进度奖励
- `gazebo_env._plan_waypoints()`: 在信念图上规划 RL 选点间的路径

---

## 6. 环境步进

**所在文件**: `env.py`

`step(robot_position, next_position, travel_dist)`:

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| A*进度奖励 | 在地面真值图上计算 `astar_dist_cur` 和 `astar_dist_next` | `reward = -0.5 (步惩罚) + (dist_cur - dist_next)/64 (进度)`, 到达目标 +20 |
| 移动机器人 | 传送至 `next_position`，标记节点已访问 | `Node.set_visited()` 将该节点前沿清零 |
| 更新信念 | `update_robot_belief()` | 在新位置模拟 360° LiDAR 扫描 |
| 更新前沿 | `find_frontier()` | 4倍下采样后检测新前沿 |
| 更新图 | `graph_generator.update_graph()` | 增量添加新探索区域的节点，重建边，更新节点效用 |

---

## 7. 观测构造（图→神经网络张量）

**所在文件**: `worker.py`

`get_observations()` 是图数据到神经网络输入的关键桥梁：

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 归一化坐标 | `node_coords / 640` | 像素坐标归一化到约 [0,1] |
| 归一化效用 | `node_utility / 50` | 效用值归一化 |
| 归一化方向 | `direction_vector[:,2] /= 80` | 方向向量幅值归一化 |
| 拼接节点特征 | `concat([x, y, utility, indicator, dx, dy, mag], axis=1)` | 每节点 7 维特征 → `(N, 7)` |
| 节点 Padding | `ZeroPad2d((0,0, 0,360-N))` | 填充至 `(1, 360, 7)` |
| 节点有效掩码 | `node_padding_mask` | 前 N 个为 0(有效)，后 360-N 个为 1(填充)，形状 `(1,1,360)` |
| 当前节点索引 | `find_index_from_coords(robot_position)` | 机器人所在节点在 `node_coords` 中的索引 → `(1,1)` |
| 边输入 | 从 `graph.edges` 提取当前节点的邻居列表 | 取当前节点最多 K_SIZE=20 个邻居，不足补0 → `(1,1,20)` |
| 边掩码 | `calculate_edge_mask()` | 邻接矩阵 `(N,N)`: 0=有边,1=无边 → Padding 至 `(1,360,360)` |
| 边有效掩码 | `edge_padding_mask` | 边输入中 0 位标记为 1(填充)，形状 `(1,1,20)` |

**输出观测元组**: `(node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask)`

| 分量 | 形状 | 内容 |
|------|------|------|
| `node_inputs` | `(1, 360, 7)` | 所有节点特征，尾部零填充 |
| `edge_inputs` | `(1, 1, 20)` | 当前节点的 K 个邻居索引 |
| `current_index` | `(1, 1)` | 当前节点在 node_coords 中的索引 |
| `node_padding_mask` | `(1, 1, 360)` | 0=真实节点，1=填充节点 |
| `edge_padding_mask` | `(1, 1, 20)` | 0=真实邻居，1=填充位 |
| `edge_mask` | `(1, 360, 360)` | 邻接矩阵，0=有边，1=无边或填充 |

---

## 8. 策略网络前向

**所在文件**: `model.py`

`PolicyNet.forward()` 批次形状 B=64：

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 初始嵌入 | `Linear(7→128)(node_inputs)` | 节点特征从7维映射到128维嵌入 → `(B, 360, 128)` |
| GAT编码 | `Encoder` (6层 EncoderLayer) | 每层: 8头注意力(`edge_mask` 控制邻域) + 残差 + LayerNorm + 前馈(128→512→128) + 残差 + LayerNorm。`node_padding_mask` 屏蔽填充节点 |
| LSTM记忆 | `GraphLSTM` (若启用) | 对有效节点 masked_mean → `(B,128)` → LSTM → memory `(B,128)` → 广播加回每个节点。跨步维护隐状态 |
| 交叉注意力解码 | `Decoder` (1层) | 当前节点特征对全体节点做交叉注意力 → `(B,1,128)` |
| 上下文融合 | `Linear(256→128)(concat(decoded, current))` | 解码结果与当前节点原始特征拼接融合 |
| Pointer注意力 | `SingleHeadAttention` (1头) | 当前节点上下文对邻居特征做单头注意力，`edge_padding_mask` 屏蔽填充邻居 → `logp(B,20)` (log-softmax) |

**输出**: `logp(B, 20)` — 每个邻居的选择对数概率

---

## 9. 动作选择

**所在文件**: `worker.py`

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 贪心 | `argmax(logp)` | 选概率最高的邻居 |
| 随机采样 | `multinomial(exp(logp))` | 按 softmax 概率采样 |
| 映射回坐标 | `edge_inputs[0,0,action_idx]` | 从邻居索引映射回 `node_coords` 中的实际索引 → 下一个目标坐标 |

---

## 10. ICM 内在好奇心模块

**所在文件**: `model.py` → `driver.py`

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| 图状态提取 | `policy.extract_graph_state()` | 对编码器输出做 masked_mean → 图级别特征 `(B,128)` |
| 前向模型 | `Linear(148→256→256→128)` | 输入 `concat(state, one_hot(action))`，预测下一步状态 |
| 逆模型 | `Linear(256→256→20)` | 输入 `concat(state, next_state)`，预测动作 |
| 内在奖励 | `η × 0.5 × ||pred_state - next_state||²` | 前向预测误差作为内在奖励 `r_i` |
| 奖励注入 | `reward = reward + r_i` | 内在奖励叠加到环境奖励上 |

---

## 11. SAC 训练步

**所在文件**: `driver.py`

每步从经验缓冲区采样 B=64 条转移记录：

| 步骤 | 处理方法 | 处理逻辑 |
|------|---------|---------|
| ICM奖励注入 | `icm(state, next_state, action)` → `r_i` | 内在奖励叠加 `reward += r_i` |
| 策略前向 | `PolicyNet` → `logp(B,20)` | 得到邻居选择对数概率 |
| 双Q前向 | `QNet` × 2 → `q1(B,20,1), q2(B,20,1)` | 取 min 作为当前 Q 值 |
| 策略损失 | `Σ_i π_i × (α·logπ_i - Q_i)` | SAC 策略损失 (最大化熵正则化Q值) |
| 目标Q值 | `V' = Σ_i π'_i × (Q'_i - α·logπ'_i)`，`target_q = r + γ·(1-done)·V'` | 用目标网络计算 |
| Q损失 | `MSE(q_at_action, target_q)` × 2 | 双Q都计算 |
| α损失 | 自适应温度调节 | 维持目标熵水平 |
| 反向传播 | 梯度裁剪 + Adam优化器 | 更新全部网络参数 |

---

## 12. 经验缓冲区

**所在文件**: `worker.py` → `driver.py`

每个 worker 将每步产生的 19 个数据组件存入 `episode_buffer`，driver 汇总所有 worker 的数据：

| 槽位 | 内容 | 单步形状 |
|------|------|---------|
| 0 | `node_inputs` | `(1, 360, 7)` |
| 1 | `edge_inputs` | `(1, 1, 20)` |
| 2 | `current_index` | `(1, 1)` |
| 3 | `node_padding_mask` | `(1, 1, 360)` |
| 4 | `edge_padding_mask` | `(1, 1, 20)` |
| 5 | `edge_mask` | `(1, 360, 360)` |
| 6 | `action` | `(1, 1)` |
| 7 | `reward` | `(1, 1, 1)` |
| 8 | `done` | `(1, 1, 1)` |
| 9-14 | 下一时刻对应观测 | 同 0-5 |
| 15-18 | LSTM 隐状态 | `(L, H)` 各两个 |

训练时将所有记录按槽位堆叠为批次张量，然后从缓冲区随机采样 BATCH_SIZE=64 条训练。

---

## 完整端到端数据流

```
MAP PNG
  │
  ▼
[env.py / gazebo_env.py]
  import_ground_truth_pp() → ground_truth(H,W), start(2,), target(2,)
  update_robot_belief() → robot_belief(H,W): 255/1/127
  find_frontier() → frontiers(F,2)
  │
  ▼
[graph_generator.py]
  generate_uniform_points() → 3025候选点
  free_area ⊓ uniform_points → 候选节点
  safety_margin过滤 → 安全节点
  prepend[start, target] → node_coords(N,2), N<360
  │
  ├── KNN(k=20) → 候选边
  ├── check_collision(四连通+安全走廊) → 无碰撞边
  └── graph.edges: dict[str, dict[str, Edge]]
  │
  ├── [node.py] Node() → observable_frontiers列表
  │      get_node_utility() → 0/1 效用
  │      get_direction_vector() → [dx,dy,mag]
  │
  ▼
[worker.py] get_observations():
  归一化: coords/640, utility/50, mag/80
  拼接: (N,7) = [x,y,utility,indicator,dx,dy,mag]
  Padding: (1,360,7), (1,1,20), (1,360,360)...
  掩码: node_padding_mask(1,1,360), edge_padding_mask(1,1,20)
  │
  ▼
[model.py] PolicyNet.forward():
  Embed: Linear(7→128) → (B,360,128)
  GAT Encoder (6层) → (B,360,128)
  GraphLSTM (可选) → memory(B,128) → 广播加回
  Pointer Decoder → logp(B,20)
  │
  ▼
[worker.py] select_node():
  采样/贪心 → action_idx
  映射 edge_inputs → next_node_index
  │
  ▼
[env.py] step():
  A*在地面真值图 → 进度奖励
  移动 → 更新信念 → 更新前沿 → 更新图
  │
  ▼
[worker.py→driver.py] 经验缓冲区聚合
  栈叠 B=64 样本 → 批次张量
  │
  ▼
[driver.py] SAC训练:
  Policy前向 → logp(64,20)
  Q前向 → q(64,20,1)
  ICM → 内在奖励注入
  损失计算 → 反向传播 → 权重同步
```

---

## 关键形状速查

| 张量 | 无批次形状 | 批次形状 (B=64) | 是否填充 |
|------|-----------|----------------|---------|
| `node_coords` (原始) | `(N, 2)` | — | 否 (N < 360) |
| `node_inputs` | `(1, 360, 7)` | `(64, 360, 7)` | 是, 至360 |
| `edge_inputs` | `(1, 1, 20)` | `(64, 1, 20)` | 是, 至20 |
| `current_index` | `(1, 1)` | `(64, 1)` | 否 |
| `node_padding_mask` | `(1, 1, 360)` | `(64, 1, 360)` | N/A |
| `edge_padding_mask` | `(1, 1, 20)` | `(64, 1, 20)` | N/A |
| `edge_mask` | `(1, 360, 360)` | `(64, 360, 360)` | 是, 至360×360 |
| `logp` (策略输出) | `(1, 20)` | `(64, 20)` | 否 |
| `q_values` (Q输出) | `(1, 20, 1)` | `(64, 20, 1)` | 否 |
| LSTM `hidden` | `(L, H)` | `(64, L, H)` | 否 |
| ICM `state` | `(128,)` | `(64, 128)` | 否 |
| ICM `intrinsic_reward` | `(1,)` | `(64,)` | 否 |
