#!/usr/bin/env python3
"""
图 4.2 典型轨迹可视化对比脚本

布局（2 行 × 2 列）：
                |  迷宫场景 (1.png)     |  死胡同场景 (100.png)
    ────────────┼───────────────────────┼─────────────────────
    Ours (RL)   |  ours_maze            |  ours_dead
    Frontier+A* |  frontier_maze        |  frontier_dead

- "Ours" 使用 checkpoints/backup/checkpoint.pth（原作者训练好的权重）；
- 老权重不含 LSTM，PolicyNet 构造时使用 use_lstm=False；
- 老权重命名与重写后的 model.py 不一致，由 _remap_legacy_keys 做平移。
- Frontier+A* 基线：每步优先 A* 到 target；失败时退化为 nearest-frontier
  → A* 到最接近 frontier 的节点；再失败时取 utility 最高节点。

运行方式（从项目根目录）：
    python scripts/visualizations/generate_fig42.py
或：
    python scripts/visualizations/generate_fig42.py \
        --maze-index 199 --dead-index 197 \
        --out outputs/figures/fig42_trajectory.png
"""
import os
import sys
import copy
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib

matplotlib.use('Agg')  # 无 GUI 环境下保存图片

# ----------------------------------------------------------------------
# 工程根目录加入 sys.path，便于 import env / model / parameter
# ----------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rl_navigation.env.sim_env import Env  # noqa: E402
from rl_navigation.network.model import PolicyNet  # noqa: E402
from rl_navigation.config.inference_config import INPUT_DIM, EMBEDDING_DIM, K_SIZE  # noqa: E402
from rl_navigation.config.train_config import NODE_PADDING_SIZE as _NODE_PADDING_SIZE_DEFAULT  # noqa: E402
from skimage.measure import block_reduce  # noqa: E402

# 老权重在某些复杂地图上节点数会超过 360，导致 padding 失败。
# 在可视化场景下我们把它放大到 720，与训练接口无关。
NODE_PADDING_SIZE = max(_NODE_PADDING_SIZE_DEFAULT, 720)


# =========================================================================
# 老权重 key 重映射（model.py 重写时命名简化引起的）
# =========================================================================
LEGACY_KEY_RENAMES = {
    'multiHeadAttention': 'attn',
    'normalization1': 'norm1',
    'normalization2': 'norm2',
    'feedForward': 'ff',
}


def _remap_legacy_keys(state_dict: dict) -> dict:
    """把原作者旧命名的 state_dict 平移到当前 model.py 的命名空间。"""
    new_sd = {}
    for k, v in state_dict.items():
        nk = k
        for old, new in LEGACY_KEY_RENAMES.items():
            nk = nk.replace(old, new)
        new_sd[nk] = v
    return new_sd


def load_legacy_policy(ckpt_path: str, device: torch.device) -> PolicyNet:
    """加载原作者旧 checkpoint：use_lstm=False + legacy key remap。"""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"权重文件不存在: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    legacy_sd = ckpt['policy_model']
    remapped_sd = _remap_legacy_keys(legacy_sd)

    policy = PolicyNet(INPUT_DIM, EMBEDDING_DIM, use_lstm=False).to(device)
    result = policy.load_state_dict(remapped_sd, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print(f"[load] missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}")
        if result.missing_keys:
            print(f"       miss[:5]={result.missing_keys[:5]}")
        if result.unexpected_keys:
            print(f"       extra[:5]={result.unexpected_keys[:5]}")
    else:
        print(f"[load] OK - all {len(remapped_sd)} keys mapped")
    policy.eval()
    return policy


# =========================================================================
# lite_step：绕开 env.step 中的 ground_truth_graph A* reward 计算，
#            只保留位置 / belief / graph 更新；可避免 a_star 返回 None 时
#            `list(map(str, None))` 的 graph_generator 内部 bug。
# =========================================================================
def lite_step(env: Env, robot_position: np.ndarray, next_position: np.ndarray,
              travel_dist: float):
    dist = np.linalg.norm(robot_position - next_position)
    travel_dist += dist
    robot_position = next_position
    env.graph_generator.route_node.append(robot_position)
    next_node_index = env.find_index_from_coords(robot_position)
    env.graph_generator.nodes_list[next_node_index].set_visited()

    env.robot_belief = env.update_robot_belief(
        robot_position, env.sensor_range, env.robot_belief, env.ground_truth)
    env.downsampled_belief = block_reduce(
        env.robot_belief.copy(), block_size=(env.resolution, env.resolution),
        func=np.min)
    frontiers = env.find_frontier()
    env.explored_rate = env.evaluate_exploration_rate()

    # 仅以"到达 target_position"作为 done 判定（与原版 reward 中的 done 等价）
    done = bool(np.linalg.norm(next_position - env.target_position) < 1e-6)

    (env.node_coords, env.graph, env.node_utility,
     env.indicator, env.direction_vector) = env.graph_generator.update_graph(
        robot_position, env.robot_belief, env.old_robot_belief,
        frontiers, env.frontiers)
    env.old_robot_belief = copy.deepcopy(env.robot_belief)
    env.frontiers = frontiers

    return done, robot_position, travel_dist


# =========================================================================
# observation 构造（与 worker.py 等价；与 USE_LSTM 状态无关）
# =========================================================================
def build_observation(env: Env, robot_position: np.ndarray, device: torch.device):
    k_size = K_SIZE
    node_padding_size = NODE_PADDING_SIZE

    node_coords = copy.deepcopy(env.node_coords)
    graph = copy.deepcopy(env.graph)
    node_utility = copy.deepcopy(env.node_utility)
    indicator = copy.deepcopy(env.indicator)
    direction_vector = copy.deepcopy(env.direction_vector)

    node_coords_n = node_coords / 640
    node_utility_n = node_utility / 50
    n_nodes = node_coords_n.shape[0]
    node_utility_inputs = node_utility_n.reshape(n_nodes, 1)
    direction_vector_inputs = direction_vector.reshape(direction_vector.shape[0], 3)
    # mag 在 node.py 已 clamp 到 sensor_range=80，除以 80 把幅值归一化到 [0,1]，
    # 与训练端 worker.py:86 严格对齐（详见 TODO_FIXES.md #1）。
    direction_vector_inputs[:, 2] /= 80

    node_inputs = np.concatenate(
        (node_coords_n, node_utility_inputs, indicator, direction_vector_inputs), axis=1)
    node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(device)

    assert node_coords.shape[0] < node_padding_size
    pad = torch.nn.ZeroPad2d((0, 0, 0, node_padding_size - node_coords.shape[0]))
    node_inputs = pad(node_inputs)

    node_padding_mask = torch.zeros((1, 1, node_coords.shape[0]), dtype=torch.int64).to(device)
    node_padding = torch.ones((1, 1, node_padding_size - node_coords.shape[0]),
                              dtype=torch.int64).to(device)
    node_padding_mask = torch.cat((node_padding_mask, node_padding), dim=-1)

    current_node_index = env.find_index_from_coords(robot_position)
    current_index = torch.tensor([current_node_index]).unsqueeze(0).unsqueeze(0).to(device)

    graph_list = list(graph.values())
    edge_inputs_raw = [list(map(int, n)) for n in graph_list]
    adj = np.ones((len(edge_inputs_raw), len(edge_inputs_raw)))
    for i in range(len(edge_inputs_raw)):
        for j in range(len(edge_inputs_raw)):
            if j in edge_inputs_raw[i]:
                adj[i][j] = 0
    edge_mask = torch.from_numpy(adj).float().unsqueeze(0).to(device)
    pad_em = torch.nn.ConstantPad2d(
        (0, node_padding_size - len(edge_inputs_raw),
         0, node_padding_size - len(edge_inputs_raw)), 1)
    edge_mask = pad_em(edge_mask)

    edge = list(edge_inputs_raw[current_node_index])
    while len(edge) < k_size:
        edge.append(0)
    edge_inputs = torch.tensor(edge).unsqueeze(0).unsqueeze(0).to(device)

    edge_padding_mask = torch.zeros((1, 1, k_size), dtype=torch.int64).to(device)
    one = torch.ones_like(edge_padding_mask, dtype=torch.int64).to(device)
    edge_padding_mask = torch.where(edge_inputs == 0, one, edge_padding_mask)

    return (node_inputs, edge_inputs, current_index,
            node_padding_mask, edge_padding_mask, edge_mask)


# =========================================================================
# Ours (RL + 老权重)
# =========================================================================
def run_rl_episode(map_index: int, policy: PolicyNet, device: torch.device,
                   max_steps: int = 128, greedy: bool = True):
    env = Env(map_index=map_index, k_size=K_SIZE, plot=False, test=True)
    robot_position = env.start_position.copy()
    travel_dist = 0.0
    trajectory = [robot_position.copy()]
    done = False
    step = 0

    for step in range(max_steps):
        obs = build_observation(env, robot_position, device)
        with torch.no_grad():
            logp = policy(*obs)
        if greedy:
            action = torch.argmax(logp, dim=1).long()
        else:
            action = torch.multinomial(logp.exp(), 1).long().squeeze(1)

        next_node_idx = int(obs[1][0, 0, action.item()].item())
        next_position = env.node_coords[next_node_idx]

        done, robot_position, travel_dist = lite_step(
            env, robot_position, next_position, travel_dist)
        trajectory.append(robot_position.copy())
        if done:
            break

    return _pack_result(env, trajectory, travel_dist, done, step + 1)


# =========================================================================
# Frontier + A* baseline
# =========================================================================
def run_frontier_episode(map_index: int, max_steps: int = 128):
    env = Env(map_index=map_index, k_size=K_SIZE, plot=False, test=True)
    robot_position = env.start_position.copy()
    travel_dist = 0.0
    trajectory = [robot_position.copy()]
    done = False
    step = 0

    def _astar_next(env, src, dst):
        """沿 A* 路径走一格；不可达返回 None。"""
        try:
            _, route = env.graph_generator.find_shortest_path(
                src, dst, env.node_coords, env.graph)
            if route is None:
                return None
            if len(route) >= 2:
                return env.node_coords[int(route[1])]
            if len(route) == 1:
                return env.node_coords[int(route[0])]
        except (AssertionError, TypeError, Exception):
            return None
        return None

    for step in range(max_steps):
        # 优先级 1：直接 A* 到 target
        next_position = _astar_next(env, robot_position, env.target_position)

        # 优先级 2：最近 frontier
        if next_position is None and env.frontiers is not None and len(env.frontiers) > 0:
            dists = np.linalg.norm(env.frontiers - robot_position, axis=1)
            nearest_frontier = env.frontiers[int(np.argmin(dists))]
            node_dists = np.linalg.norm(env.node_coords - nearest_frontier, axis=1)
            target_node = env.node_coords[int(np.argmin(node_dists))]
            next_position = _astar_next(env, robot_position, target_node)

        # 优先级 3：utility 最高的节点（贪心 frontier 探索的另一种形式）
        if next_position is None and env.node_utility is not None and len(env.node_utility) > 0:
            best_idx = int(np.argmax(env.node_utility))
            next_position = _astar_next(env, robot_position, env.node_coords[best_idx])

        # 优先级 4：A* 全部失败时，直接走 robot 的图邻居（确保始终能推进）
        if next_position is None:
            cur_idx = env.find_index_from_coords(robot_position)
            neighbors = list(env.graph.values())[cur_idx]
            for nb in neighbors:
                pos = env.node_coords[int(nb)]
                if not np.allclose(pos, robot_position):
                    next_position = pos
                    break

        if next_position is None:
            break

        # 防原地停留
        if np.allclose(next_position, robot_position):
            cur_idx = env.find_index_from_coords(robot_position)
            neighbors = list(env.graph.values())[cur_idx]
            replaced = False
            for nb in neighbors:
                pos = env.node_coords[int(nb)]
                if not np.allclose(pos, robot_position):
                    next_position = pos
                    replaced = True
                    break
            if not replaced:
                break

        done, robot_position, travel_dist = lite_step(
            env, robot_position, next_position, travel_dist)
        trajectory.append(robot_position.copy())
        if done:
            break

    return _pack_result(env, trajectory, travel_dist, done, step + 1)


def _pack_result(env, trajectory, travel_dist, done, steps):
    return {
        'trajectory': np.array(trajectory),
        'belief': env.robot_belief.copy(),
        'ground_truth': env.ground_truth.copy(),
        'target': env.target_position.copy(),
        'start': env.start_position.copy(),
        'travel_dist': float(travel_dist),
        'done': bool(done),
        'steps': int(steps),
    }


# =========================================================================
# 绘图
# =========================================================================
def _plot_traj_panel(ax, result, title, traj_color):
    gt = result['ground_truth']
    ax.imshow(gt, cmap='gray', vmin=0, vmax=255, origin='upper')

    traj = result['trajectory']
    ax.plot(traj[:, 0], traj[:, 1],
            color=traj_color, linewidth=2.2, zorder=4, alpha=0.95)
    ax.scatter(*result['start'], s=130, c='#fbbf24', edgecolors='black',
               linewidths=1.0, zorder=6, label='Start')
    ax.scatter(*result['target'], s=160, c='#ef4444', edgecolors='black',
               linewidths=1.0, zorder=6, marker='*', label='Goal')
    ax.scatter(*traj[-1], s=90, c=traj_color, edgecolors='black',
               linewidths=1.0, zorder=5, marker='X', label='End')

    status = 'Success' if result['done'] else 'Fail'
    ax.set_title(f"{title}\n"
                 f"dist={result['travel_dist']:.0f}px  steps={result['steps']}  [{status}]",
                 fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect('equal')


def plot_fig42(maze_ours, maze_frontier, dead_ours, dead_frontier, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Fig. 4.2  Typical Trajectory Visualization (Ours vs. Frontier+A*)',
                 fontsize=14, y=0.98)

    _plot_traj_panel(axes[0, 0], maze_ours,     '(a) Maze - Ours',          '#2563eb')
    _plot_traj_panel(axes[0, 1], dead_ours,     '(b) Dead-end - Ours',      '#2563eb')
    _plot_traj_panel(axes[1, 0], maze_frontier, '(c) Maze - Frontier+A*',   '#ea580c')
    _plot_traj_panel(axes[1, 1], dead_frontier, '(d) Dead-end - Frontier+A*', '#ea580c')

    handles = [
        mpatches.Patch(color='#fbbf24', label='Start'),
        mpatches.Patch(color='#ef4444', label='Goal'),
        mpatches.Patch(color='#2563eb', label='Ours (RL) Trajectory'),
        mpatches.Patch(color='#ea580c', label='Frontier+A* Trajectory'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))

    png_path = out_path.replace('.pdf', '.png') if out_path.endswith('.pdf') else out_path
    pdf_path = out_path.replace('.png', '.pdf') if out_path.endswith('.png') else out_path
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    return png_path, pdf_path


# =========================================================================
# main
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description='生成图 4.2 典型轨迹可视化对比')
    parser.add_argument('--ckpt', type=str,
                        default=os.path.join(PROJECT_ROOT, 'checkpoints', 'backup', 'checkpoint.pth'),
                        help='checkpoint 路径')
    parser.add_argument('--maze-index', type=int, default=199,
                        help='迷宫场景的 map_index（默认 199 = 1.png）')
    parser.add_argument('--dead-index', type=int, default=197,
                        help='死胡同场景的 map_index（默认 197 = 100.png）')
    parser.add_argument('--max-steps', type=int, default=256)
    parser.add_argument('--out', type=str,
                        default=os.path.join(PROJECT_ROOT, 'outputs', 'figures',
                                             'fig42_trajectory.png'))
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    device = torch.device('cpu')
    print(f"[load] {args.ckpt}")
    policy = load_legacy_policy(args.ckpt, device)

    print(f"[run]  Maze (Ours, map_index={args.maze_index}) ...")
    maze_ours = run_rl_episode(args.maze_index, policy, device, args.max_steps)
    print(f"       dist={maze_ours['travel_dist']:.1f}px  steps={maze_ours['steps']}  done={maze_ours['done']}")

    print(f"[run]  Dead-end (Ours, map_index={args.dead_index}) ...")
    dead_ours = run_rl_episode(args.dead_index, policy, device, args.max_steps)
    print(f"       dist={dead_ours['travel_dist']:.1f}px  steps={dead_ours['steps']}  done={dead_ours['done']}")

    print(f"[run]  Maze (Frontier+A*, map_index={args.maze_index}) ...")
    maze_frontier = run_frontier_episode(args.maze_index, args.max_steps)
    print(f"       dist={maze_frontier['travel_dist']:.1f}px  steps={maze_frontier['steps']}  done={maze_frontier['done']}")

    print(f"[run]  Dead-end (Frontier+A*, map_index={args.dead_index}) ...")
    dead_frontier = run_frontier_episode(args.dead_index, args.max_steps)
    print(f"       dist={dead_frontier['travel_dist']:.1f}px  steps={dead_frontier['steps']}  done={dead_frontier['done']}")

    print(f"[plot] saving to {args.out}")
    png, pdf = plot_fig42(maze_ours, maze_frontier, dead_ours, dead_frontier, args.out)
    print(f"  PNG: {png}")
    print(f"  PDF: {pdf}")


if __name__ == '__main__':
    main()
