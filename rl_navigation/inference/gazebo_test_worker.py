#!/usr/bin/env python3
"""
Gazebo 推理 Worker：载入作者训练好的 checkpoint.pth，在 ROS/Gazebo 环境中执行无地图导航。
与 test_worker.py 逻辑一致，但使用 GazeboEnv 替代 2D 仿真 Env。
"""
import copy
import os
import numpy as np
import torch

from rl_navigation.env import gazebo_env
from rl_navigation.env.gazebo_env import GazeboEnv
from geometry_msgs.msg import Twist
from rl_navigation.network.model import PolicyNet
from rl_navigation.config.inference_config import *


class GazeboTestWorker:
    """在 Gazebo 环境中运行 RL 推理的 Worker，结构与 TestWorker 对齐。"""

    def __init__(self, policy_net, device='cpu', greedy=True):
        self.device = device
        self.greedy = greedy
        self.k_size = K_SIZE

        self.env = GazeboEnv(
            map_size=MAP_SIZE,
            resolution=MAP_RESOLUTION,
            sensor_range_px=SENSOR_RANGE_PX,
            target_position=GAZEBO_TARGET_POSITION,
            obstacle_inflation_px=GAZEBO_OBSTACLE_INFLATION_PX,
            use_dwa=USE_DWA,
            grid_points=GRID_POINTS,
            sensor_max_range=SENSOR_MAX_RANGE,
            safety_margin_px=SAFETY_MARGIN_PX
        )
        # 初始扫描：先旋转建图，否则全灰地图无法生成有效节点
        self.env.initial_scan(duration=6.0)

        self.local_policy_net = policy_net
        self.travel_dist = 0.0
        self.robot_position = self.env.world_to_pixel(self.env.robot_pos_world)
        self.perf_metrics = dict()

        # LSTM 时序记忆 ---------------------------------------------------
        self.use_lstm = USE_LSTM
        self.lstm_layers = LSTM_LAYERS
        self.lstm_hidden_dim = LSTM_HIDDEN_DIM if LSTM_HIDDEN_DIM is not None else EMBEDDING_DIM
        # batch-first hidden: (1, layers, hdim)
        self.lstm_hidden = None

    def _zero_hidden(self):
        h = torch.zeros(1, self.lstm_layers, self.lstm_hidden_dim, device=self.device)
        c = torch.zeros(1, self.lstm_layers, self.lstm_hidden_dim, device=self.device)
        return h, c

    def _reset_lstm(self):
        self.lstm_hidden = None

    def get_observations(self):
        """从 GazeboEnv 获取观测，格式与 test_worker 一致。"""
        node_coords = copy.deepcopy(self.env.node_coords)
        graph = copy.deepcopy(self.env.graph)
        node_utility = copy.deepcopy(self.env.node_utility)
        indicator = copy.deepcopy(self.env.indicator)
        direction_vector = copy.deepcopy(self.env.direction_vector)

        # 归一化与训练侧 (worker.py) 严格对齐：
        #   - 坐标 / 640：训练地图宽度（用于把像素坐标缩放到 ~[0,1]）
        #   - utility / 50：保留原版经验值
        #   - direction_vector[:,2] / 80：mag 已在 node.py 被 clamp 到 sensor_range=80，
        #     除以 80 才能用满 [0,1] 输入范围；原代码用 /640 会把 mag 压到 [0,0.125]，
        #     与训练分布错位（见 TODO_FIXES.md #1）。
        node_coords = node_coords / 640
        node_utility = node_utility / 50

        n_nodes = node_coords.shape[0]
        node_utility_inputs = node_utility.reshape((n_nodes, 1))
        direction_nums = direction_vector.shape[0]
        direction_vector_inputs = direction_vector.reshape(direction_nums, 3)
        direction_vector_inputs[:, 2] /= 80
        node_inputs = np.concatenate(
            (node_coords, node_utility_inputs, indicator, direction_vector_inputs), axis=1
        )
        node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(self.device)

        node_padding_mask = None

        current_node_index = self.env.find_index_from_coords(self.robot_position)
        current_index = torch.tensor([current_node_index]).unsqueeze(0).unsqueeze(0).to(self.device)

        graph = list(graph.values())
        edge_inputs = []
        for node in graph:
            node_edges = list(map(int, node))
            edge_inputs.append(node_edges)

        adjacent_matrix = self._calculate_edge_mask(edge_inputs)
        edge_mask = torch.from_numpy(adjacent_matrix).float().unsqueeze(0).to(self.device)

        edge = edge_inputs[current_node_index]
        while len(edge) < self.k_size:
            edge.append(0)

        edge_inputs = torch.tensor(edge).unsqueeze(0).unsqueeze(0).to(self.device)
        edge_padding_mask = torch.zeros((1, 1, K_SIZE), dtype=torch.int64).to(self.device)
        one = torch.ones_like(edge_padding_mask, dtype=torch.int64).to(self.device)
        edge_padding_mask = torch.where(edge_inputs == 0, one, edge_padding_mask)

        observations = node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        return observations

    def select_node(self, observations, excluded_positions=None):
        """
        根据 Policy 选择下一个目标节点。excluded_positions 中的节点会被跳过。
        返回 (position, action_index, all_excluded) —— all_excluded=True 表示所有候选都在排除列表中。
        """
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask = observations

        hidden_in = self.lstm_hidden if (self.use_lstm and self.lstm_hidden is not None) \
            else (self._zero_hidden() if self.use_lstm else None)

        with torch.no_grad():
            if self.use_lstm:
                logp_list, new_hidden = self.local_policy_net(
                    node_inputs, edge_inputs, current_index,
                    node_padding_mask, edge_padding_mask, edge_mask,
                    lstm_hidden=hidden_in, return_hidden=True
                )
                # 即便所有候选被排除，本步 policy 也只前向一次，记忆应当推进一步
                self.lstm_hidden = (new_hidden[0].detach(), new_hidden[1].detach())
            else:
                logp_list = self.local_policy_net(
                    node_inputs, edge_inputs, current_index,
                    node_padding_mask, edge_padding_mask, edge_mask
                )

        sorted_actions = torch.argsort(logp_list, dim=1, descending=True).squeeze(0)

        valid_rank = 0
        for act_idx in sorted_actions:
            node_idx = edge_inputs[0, 0, act_idx.item()].item()

            # 跳过 padding 槽位（node_idx == 0 且不是真正的第 0 号节点）
            if node_idx == 0 and act_idx.item() != 0:
                continue

            position = self.env.node_coords[node_idx]
            valid_rank += 1

            if excluded_positions and any(
                np.linalg.norm(position - ep) < 2.0 for ep in excluded_positions
            ):
                continue

            if valid_rank > 1:
                print(f"  ↪ 跳过已失败节点，选择第 {valid_rank} 候选")
            return position, act_idx.unsqueeze(0), False

        # 所有有效候选全被排除 → 返回最优候选 + 标记
        print("  ⚠ 所有邻居候选均已排除，重置排除列表")
        action_index = sorted_actions[0].unsqueeze(0)
        next_node_index = edge_inputs[0, 0, action_index.item()].item()
        return self.env.node_coords[next_node_index], action_index, True

    def _calculate_edge_mask(self, edge_inputs):
        size = len(edge_inputs)
        bias_matrix = np.ones((size, size))
        for i in range(size):
            for j in range(size):
                if j in edge_inputs[i]:
                    bias_matrix[i][j] = 0
        return bias_matrix

    def run_episode(self, max_steps=128, max_visit=3):
        """运行一个完整 episode。同一节点访问超过 max_visit 次会被排除。"""
        done = False
        excluded_positions = []
        visit_counts = {}  # key: (x_rounded, y_rounded) → count

        # 每个 episode 开始时重置 LSTM 记忆
        self._reset_lstm()

        observations = self.get_observations()
        for i in range(max_steps):
            if gazebo_env._interrupt_requested:
                print("\n[Ctrl+C] 用户中断，结束 episode")
                break

            excluded = excluded_positions if excluded_positions else None
            next_position, action_index, all_excluded = self.select_node(
                observations, excluded_positions=excluded)

            # 所有候选都被排除 → 清空排除列表，允许重新探索
            if all_excluded:
                excluded_positions.clear()
                visit_counts.clear()

            dist = np.linalg.norm(np.asarray(self.robot_position, dtype=float) - np.asarray(next_position, dtype=float))
            self.travel_dist += dist

            reward, done, self.robot_position, _ = self.env.step(next_position)

            key = (round(float(next_position[0])), round(float(next_position[1])))
            visit_counts[key] = visit_counts.get(key, 0) + 1

            if visit_counts[key] >= max_visit:
                excluded_positions.append(np.array(next_position, dtype=float))
                w = self.env.pixel_to_world(next_position)
                print(f"  ✗ 节点 {w} 已访问 {visit_counts[key]} 次，已排除")

            if gazebo_env._interrupt_requested:
                break

            observations = self.get_observations()

            if done:
                break

        self.perf_metrics['travel_dist'] = self.travel_dist
        self.perf_metrics['explored_rate'] = self.env.explored_rate
        self.perf_metrics['success_rate'] = done

    def work(self):
        """对外入口：执行一次推理 episode。"""
        self.run_episode()


def load_checkpoint(model_path, device):
    """载入 checkpoint.pth 中的 policy 权重。

    - 自动按 test_parameter 中的 USE_LSTM / LSTM_* 构造 PolicyNet；
    - 默认 strict=False（CHECKPOINT_STRICT_LOAD），可兼容：
        a) 老 checkpoint（无 graph_lstm.*）→ LSTM 子模块保持随机初始化（等价无时序记忆）；
        b) 新 checkpoint 但 inference 端 USE_LSTM=False → LSTM 权重将被忽略。
    缺失/多余 keys 都会被打印出来供检查。
    """
    checkpoint_path = os.path.join(model_path, 'checkpoint.pth')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")

    if device.type == 'cuda':
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

    policy_net = PolicyNet(
        INPUT_DIM, EMBEDDING_DIM,
        use_lstm=USE_LSTM,
        lstm_hidden_dim=LSTM_HIDDEN_DIM,
        lstm_layers=LSTM_LAYERS,
    ).to(device)

    result = policy_net.load_state_dict(
        checkpoint['policy_model'], strict=CHECKPOINT_STRICT_LOAD)
    if not CHECKPOINT_STRICT_LOAD:
        missing = list(result.missing_keys)
        unexpected = list(result.unexpected_keys)
        if missing:
            print(f"[load_checkpoint] missing_keys ({len(missing)}): "
                  f"{missing[:5]}{' ...' if len(missing) > 5 else ''}")
            if any('graph_lstm' in k for k in missing):
                print("  ↪ LSTM 子模块未在 checkpoint 中找到，将使用随机初始化（建议从头训练新权重）")
        if unexpected:
            print(f"[load_checkpoint] unexpected_keys ({len(unexpected)}): "
                  f"{unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}")
    policy_net.eval()
    return policy_net


def main():
    device = torch.device('cuda') if USE_GPU else torch.device('cpu')

    print(f"正在载入权重: {model_path}/checkpoint.pth")
    policy_net = load_checkpoint(model_path, device)

    worker = GazeboTestWorker(policy_net, device=device, greedy=True)
    print("Gazebo 推理 Worker 已就绪，开始运行 episode...")
    print("目标点:", GAZEBO_TARGET_POSITION, "(可在 test_parameter.py 中修改 GAZEBO_TARGET_POSITION)")
    print("按 Ctrl+C 可随时中断\n")
    try:
        worker.work()
    except KeyboardInterrupt:
        print("\n[Ctrl+C] 用户中断")
    finally:
        try:
            worker.env.pub_cmd.publish(Twist())
        except Exception:
            pass
        print("Episode 结束:")
        print(f"  探索率: {worker.perf_metrics.get('explored_rate', 0):.4f}")
        print(f"  行驶距离: {worker.perf_metrics.get('travel_dist', 0):.2f}")
        print(f"  是否到达目标: {worker.perf_metrics.get('success_rate', False)}")


if __name__ == '__main__':
    main()
