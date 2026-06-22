# 修改目标清单

基于代码完备性审查（已与 codebase 交叉核对），以下是需要修改的问题，按优先级排列。

> **审查说明**：本清单已经过一次复核，纠正了初版中的方向性错误（第 1 项）、行号错误（第 2 项）、遗漏（第 3 项），以及对"重构 vs 行为变化"的混淆（第 6 项）。

---

## ❌ P0 — 阻塞性问题（训练前必须修复）

### 1. 归一化 Bug：推理端 `direction_vector[:,2]` 归一化因子错误

| 文件 | 行号 | 当前归一化因子 | 实际语义 |
|------|------|:---:|----|
| `worker.py` (训练) | 86 | `/80` | ✅ 正确：mag 在 `node.py:33-34` 已 clamp 到 80 |
| `test_worker.py` (推理) | 118 | `/640` | ❌ 错误：把 [0,80] 压到 [0,0.125]，浪费 7/8 输入范围 |
| `gazebo_test_worker.py` (推理) | 76 | `/640` | ❌ 错误，且 Gazebo 地图实际是 400×400（见 `gazebo_env.py:41`），与 640 也对不上 |
| `scripts/visualizations/generate_fig42.py` | 154 | `/640` | ❌ 错误，同上 |

**关键事实**：`direction_vector[:, 2]` 是 `mag`，在 `node.py` 中被硬性裁剪到 `sensor_range = 80`，因此 `mag ∈ [0, 80]`。

- `/80` 把 mag 归一化到 [0, 1]，与 `sensor_range` 这个**物理感知半径**绑定，跨地图通用。
- `/640` 与训练地图的特定尺寸耦合，且压缩了动态范围；Gazebo（400×400）下更不合理。

**问题影响**：训练用 [0,1] 学到的权重，推理时输入只在 [0,0.125]，模型对该特征的敏感度被静默削弱。

**修改方向**：保持训练端 `/80` 不动，把所有推理 / 可视化端的 `/640` 改为 `/80`。

具体修改：
- `test_worker.py:118` `/640` → `/80`
- `gazebo_test_worker.py:76` `/640` → `/80`
- `scripts/visualizations/generate_fig42.py:154` `/640` → `/80`

---

### 2. `env.py` 缺少显式 `import copy`

| 文件 | 行号 | 问题 |
|------|------|------|
| `env.py` | 27, 56, 84 | 使用 `copy.deepcopy()` 但顶部没有 `import copy` |

**问题**：当前能工作仅因为 `env.py:8` 的 `from graph_generator import *` 把 `graph_generator.py:3` 的 `import copy` 意外带进了 `env.py` 的命名空间（`graph_generator.py` 未定义 `__all__`，星号导入会把模块级 `copy` 也带入）。一旦改动 `graph_generator.py` 的导入或加上 `__all__`，`env.py` 会直接 `NameError`。

**修改**：在 `env.py` 顶部添加一行 `import copy`，去掉对星号导入的隐式依赖。

---

## ⚠️ P1 — 重要问题（建议修复，本次未处理）

### 3. `test_driver.py` LSTM 支持不完整（两处构造都要改）

| 文件 | 行号 | 问题 |
|------|------|------|
| `test_driver.py` | 16 | 主进程 `PolicyNet(INPUT_DIM, EMBEDDING_DIM).to(device)`，未读取 `USE_LSTM` / `LSTM_*` |
| `test_driver.py` | 23 | `load_state_dict(...)` 默认 `strict=True`，加载老 checkpoint 直接崩溃 |
| `test_driver.py` | 63 | **Runner 内部** `self.local_network = PolicyNet(INPUT_DIM, EMBEDDING_DIM)`，同样未传 `use_lstm` |

**对比**：`gazebo_test_worker.py:242-262` 已经正确处理了 `USE_LSTM` 开关和 `CHECKPOINT_STRICT_LOAD`，可作为模板。

**当前现象**：`PolicyNet.__init__` 默认 `use_lstm=True`、`test_parameter.USE_LSTM=True` 巧合一致，所以现在没暴露问题。一旦消融实验把 `USE_LSTM=False`，远端 Runner 仍构造带 LSTM 的网络，`set_weights` 会因为 state_dict key 不匹配而失败。

**修改**：
- 两处 `PolicyNet(...)` 构造都改为传入 `use_lstm=USE_LSTM, lstm_hidden_dim=LSTM_HIDDEN_DIM, lstm_layers=LSTM_LAYERS`
- `load_state_dict` 改为 `strict=CHECKPOINT_STRICT_LOAD`，对应 missing/unexpected keys 打印警告

---

## 🔄 P2 — 代码清洁（建议清理，本次未处理）

### 4. 死代码：`graph_generator.py` 中 `find_k_neighbor()` 方法未被调用

| 文件 | 行号 |
|------|------|
| `graph_generator.py` | 176-197 |

全项目只使用 `find_k_neighbor_all_nodes()`，这个单节点版本从未被调用。它与 `find_k_neighbor_all_nodes` 还有一处细微行为差异（前者会同时 `add_edge(b, a, dist)` 形成无向边），可放心删除。

**修改**：删除 `find_k_neighbor()` 方法及其内部的 `# test` 注释。

---

### 5. 调试残留

| 文件 | 行号 | 内容 |
|------|------|------|
| `graph.py` | 53, 72-73, 79 | 注释掉的 `print` 调试语句 |
| `env.py` | 151, 155-156, 166 | 注释掉的 `plt.ion()` / 边可视化 / `plt.show()` |
| `graph_generator.py` | 192 | 误导性注释 `# test`（实际是生产代码） |

**修改**：删除这些调试残留。`graph_generator.py:192` 如果第 4 项删整个方法则自动消失。

---

### 6. 重复代码（可选重构 — 注意区分"真重复"与"语义不同"）

| 函数 | 重复于 | 处理建议 |
|------|------|------|
| `calculate_edge_mask()` | `worker.py:251`, `test_worker.py:180`, `gazebo_test_worker.py:161` | ✅ **真重复**，三处实现一致，可抽到共享 `utils.py` |
| `find_frontier()` | `env.py:122`, `gazebo_env.py:414` | ✅ **真重复**，可抽到共享 `utils.py` |
| `check_collision()` | `graph_generator.py:228`, `node.py:69` | ❌ **不要统一**：语义不同 |

**关于 `check_collision` 的说明**（容易踩坑）：
- `node.py:69`：用于 Node **观测 frontier 的可见性**，是**乐观的射线视线检查**（无安全走廊）。frontier 看得见就是看得见，不该被机器人物理半径过滤。
- `graph_generator.py:228`：用于**判断两节点之间的边能否走通**，是**保守的物理通行检查**（含 `safety_margin_px` 安全走廊）。

如果把 `node.py` 的版本替换为带安全走廊的版本，会让节点 utility 系统性偏低（许多本来可见的 frontier 被错误过滤），属于**行为变化而非重构**，需要重训验证。**建议保持现状**，仅在两个函数加注释说明用途差异。

---

## 📋 汇总清单

| 序号 | 修改项 | 文件 | 优先级 | 本次处理 |
|:--:|------|------|:--:|:--:|
| 1 | 推理 / 可视化端 `direction_vector[:,2]` 归一化统一为 `/80` | `test_worker.py:118`, `gazebo_test_worker.py:76`, `scripts/visualizations/generate_fig42.py:154` | P0 | ✅ |
| 2 | 添加 `import copy` | `env.py` 顶部 | P0 | ✅ |
| 3 | `test_driver.py` 支持 LSTM 开关 + strict 加载（**两处** PolicyNet + load_state_dict） | `test_driver.py:16, 23, 63` | P1 | ⏸ |
| 4 | 删除死代码 `find_k_neighbor()` | `graph_generator.py:176-197` | P2 | ⏸ |
| 5 | 清理调试残留 | `graph.py`, `env.py`, `graph_generator.py` | P2 | ⏸ |
| 6 | 提取共享工具函数（仅 `calculate_edge_mask` / `find_frontier`，**不要**动 `check_collision`） | 多个文件 | P2 | ⏸ |

---

## 不属于代码修改的待办（DEV_LOG 阶段三）

这些是实验阶段任务，不需要修改现有代码：

- [ ] 奖励函数重塑与 2D 环境重训（训练新权重）
- [ ] 消融实验（Base / +LSTM / +ICM / Ours 四组对照）
- [ ] Gazebo 实机验证
- [ ] "陷入-逃逸"双模态切换机制（新功能开发）
