#!/usr/bin/env python3
"""汇报用规划效果图生成脚本。

复用 generate_fig42 的环境/网络/rollout 逻辑，用 checkpoints/backup/checkpoint.pth
（作者预训练权重）在多张测试地图上跑 RL 策略与 Frontier+A* 基线，产出两类图：

1. 轨迹画廊 (gallery)：一行多列，展示我们的 RL 策略在不同地图上的规划轨迹，
   背景为真值地图，叠加起点 / 目标 / 轨迹 / 终点，标注路程与步数。
2. 对比图 (compare)：对挑选出的若干地图，上行 Ours(RL)、下行 Frontier+A*，
   直观对比两种规划方式的路径效率。

运行（项目根目录，需 rl_nav 环境）：
    python scripts/visualizations/generate_report_figs.py
可选参数：
    --indices 0 24 60 72        指定地图 index 列表
    --auto-n 6                  自动从测试集中挑选 N 张可成功完成的地图
    --max-steps 256
    --outdir outputs/figures
"""
import os
import sys
import argparse
import copy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import imageio.v2 as imageio

from rl_navigation.env.sim_env import Env

# 复用 fig42 脚本里已经写好的全部逻辑，但把节点 padding 上限调大，
# 以容纳复杂地图在探索后期膨胀出的大量节点。
import scripts.visualizations.generate_fig42 as f42

f42.NODE_PADDING_SIZE = 2200  # 覆盖默认 720，避免大地图触发 assert


def safe_rl_episode(map_index, policy, device, max_steps):
    try:
        return f42.run_rl_episode(map_index, policy, device, max_steps)
    except AssertionError:
        return None
    except Exception as e:  # noqa: BLE001
        print(f"      [skip] idx={map_index} RL 失败: {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------------------
# 改进版 Frontier+A* 基线：带"防原地横跳"逻辑，轨迹会在地图上真正铺开，
# 而不是在相邻两个节点之间反复跳导致轨迹缩成一点、看不见。
#   - 维护最近若干步访问过的节点，禁止立刻回头；
#   - 提交式 frontier 目标：选定一个 frontier 后用 A* 持续逼近，
#     直到到达 / 失效才重新选，避免每步都翻来覆去换目标。
# ---------------------------------------------------------------------------
def run_frontier_episode_v2(map_index, max_steps=256, recent_block=30):
    env = Env(map_index=map_index, k_size=f42.K_SIZE, plot=False, test=True)
    robot_position = env.start_position.copy()
    travel_dist = 0.0
    trajectory = [robot_position.copy()]
    recent = []          # 最近访问的节点 index（防回头）
    goal_frontier = None  # 当前提交的 frontier 目标坐标
    done = False
    step = 0

    def astar_next(src, dst):
        try:
            _, route = env.graph_generator.find_shortest_path(
                src, dst, env.node_coords, env.graph)
            if route is None or len(route) < 1:
                return None
            ridx = 1 if len(route) >= 2 else 0
            return env.node_coords[int(route[ridx])]
        except Exception:  # noqa: BLE001
            return None

    for step in range(max_steps):
        cur_idx = int(env.find_index_from_coords(robot_position))
        recent.append(cur_idx)
        recent = recent[-recent_block:]

        # 1) 优先直接 A* 到目标（目标已被探索到时才会成功）
        next_position = astar_next(robot_position, env.target_position)

        # 2) 提交式 frontier 探索
        if next_position is None:
            frontiers = env.frontiers
            need_new = (goal_frontier is None)
            if (goal_frontier is not None and
                    np.linalg.norm(robot_position - goal_frontier) < 1e-6):
                need_new = True
            if (frontiers is not None and len(frontiers) > 0 and
                    goal_frontier is not None):
                # 目标 frontier 若已被探索消失，则重选
                if np.min(np.linalg.norm(frontiers - goal_frontier, axis=1)) > 1.0:
                    need_new = True
            if need_new and frontiers is not None and len(frontiers) > 0:
                d = np.linalg.norm(frontiers - robot_position, axis=1)
                goal_frontier = frontiers[int(np.argmax(d))].copy()  # 取最远 frontier，鼓励铺开
            if goal_frontier is not None:
                node_d = np.linalg.norm(env.node_coords - goal_frontier, axis=1)
                target_node = env.node_coords[int(np.argmin(node_d))]
                next_position = astar_next(robot_position, target_node)

        # 3) utility 最高节点兜底
        if next_position is None and env.node_utility is not None and len(env.node_utility) > 0:
            next_position = astar_next(
                robot_position, env.node_coords[int(np.argmax(env.node_utility))])

        # 4) 选邻居，且尽量避开最近访问过的节点（防横跳）
        neighbors = list(env.graph.values())[cur_idx]
        nb_positions = [(int(nb), env.node_coords[int(nb)]) for nb in neighbors]
        if next_position is not None:
            nidx = int(env.find_index_from_coords(next_position))
            if nidx in recent[:-1] and len(nb_positions) > 1:
                fresh = [(i, p) for i, p in nb_positions
                         if i not in recent and not np.allclose(p, robot_position)]
                if fresh:
                    next_position = fresh[0][1]
        if next_position is None or np.allclose(next_position, robot_position):
            cand = [p for i, p in nb_positions
                    if not np.allclose(p, robot_position) and i not in recent]
            if not cand:
                cand = [p for i, p in nb_positions if not np.allclose(p, robot_position)]
            if not cand:
                break
            next_position = cand[0]

        done, robot_position, travel_dist = f42.lite_step(
            env, robot_position, next_position, travel_dist)
        trajectory.append(robot_position.copy())
        if done:
            break

    return f42._pack_result(env, trajectory, travel_dist, done, step + 1)


def safe_frontier_episode(map_index, max_steps):
    try:
        return run_frontier_episode_v2(map_index, max_steps)
    except Exception as e:  # noqa: BLE001
        print(f"      [skip] idx={map_index} Frontier 失败: {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------------------
# 成功规划过程 GIF：复用 env.plot_env 的逐帧可视化（belief 地图 + 节点效用 +
# frontier + 路径），用 lite_step 推进避免 env.step 里 A* reward 的边界 bug。
# ---------------------------------------------------------------------------
def make_planning_gif(map_index, policy, device, out_path,
                      max_steps=128, fps=4):
    env = Env(map_index=map_index, k_size=f42.K_SIZE, plot=True, test=True)
    robot_position = env.start_position.copy()
    travel_dist = 0.0
    done = False

    frame_dir = out_path + '_frames'
    os.makedirs(frame_dir, exist_ok=True)
    frames = []

    def save_frame(step):
        # plot_env 依赖 self.xPoints/yPoints（plot=True 时已初始化），手动维护
        env.plot_env(map_index, frame_dir, step, travel_dist)
        frames.append(env.frame_files[-1])

    save_frame(0)
    for step in range(1, max_steps + 1):
        obs = f42.build_observation(env, robot_position, device)
        with torch.no_grad():
            logp = policy(*obs)
        action = torch.argmax(logp, dim=1).long()
        next_node_idx = int(obs[1][0, 0, action.item()].item())
        next_position = env.node_coords[next_node_idx]

        done, robot_position, travel_dist = f42.lite_step(
            env, robot_position, next_position, travel_dist)
        # 同步 plot_env 用到的轨迹缓存
        env.xPoints.append(robot_position[0])
        env.yPoints.append(robot_position[1])
        save_frame(step)
        if done:
            break

    # 末帧多停留几帧，方便观看
    with imageio.get_writer(out_path, mode='I', duration=1.0 / fps) as writer:
        for f in frames:
            writer.append_data(imageio.imread(f))
        for _ in range(fps * 2):  # 结尾停顿 2 秒
            writer.append_data(imageio.imread(frames[-1]))

    for f in frames:
        try:
            os.remove(f)
        except OSError:
            pass
    try:
        os.rmdir(frame_dir)
    except OSError:
        pass

    print(f"  [saved] {out_path}  (done={done}, dist={travel_dist:.0f}px, frames={len(frames)})")
    return done, travel_dist, len(frames)


# ---------------------------------------------------------------------------
# 画廊：单行/多行展示 Ours 轨迹
# ---------------------------------------------------------------------------
def plot_gallery(results, out_path, title='RL Planner — Trajectory Gallery'):
    n = len(results)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow))
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, (idx, res) in zip(axes, results):
        f42._plot_traj_panel(ax, res, f'Map #{idx}', '#2563eb')
    for ax in axes[len(results):]:
        ax.axis('off')

    fig.suptitle(title, fontsize=15, y=0.995)
    handles = [
        mpatches.Patch(color='#fbbf24', label='Start'),
        mpatches.Patch(color='#ef4444', label='Goal'),
        mpatches.Patch(color='#2563eb', label='RL Trajectory'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [saved] {out_path}")


# ---------------------------------------------------------------------------
# 对比：上行 Ours，下行 Frontier+A*
# ---------------------------------------------------------------------------
def _panel_with_waypoints(ax, result, title, traj_color):
    """在标准轨迹面板基础上叠加路点散点，确保即使轨迹原地打转也清晰可见。"""
    f42._plot_traj_panel(ax, result, title, traj_color)
    traj = result['trajectory']
    ax.scatter(traj[:, 0], traj[:, 1], s=14, c=traj_color,
               edgecolors='white', linewidths=0.3, alpha=0.7, zorder=4)


def plot_compare(pairs, out_path,
                 title='RL Planner vs. Frontier+A*'):
    n = len(pairs)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 8.4))
    axes = np.atleast_2d(axes)
    if axes.shape[0] == 1:
        axes = axes.reshape(2, n)

    for col, (idx, ours, frontier) in enumerate(pairs):
        _panel_with_waypoints(axes[0, col], ours, f'Map #{idx} — Ours (RL)', '#2563eb')
        _panel_with_waypoints(axes[1, col], frontier, f'Map #{idx} — Frontier+A*', '#ea580c')

    fig.suptitle(title, fontsize=15, y=0.995)
    handles = [
        mpatches.Patch(color='#fbbf24', label='Start'),
        mpatches.Patch(color='#ef4444', label='Goal'),
        mpatches.Patch(color='#2563eb', label='Ours (RL) Trajectory'),
        mpatches.Patch(color='#ea580c', label='Frontier+A* Trajectory'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [saved] {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(
        PROJECT_ROOT, 'checkpoints', 'backup', 'checkpoint.pth'))
    ap.add_argument('--indices', type=int, nargs='*', default=None,
                    help='手动指定地图 index 列表')
    ap.add_argument('--auto-n', type=int, default=6,
                    help='未指定 indices 时，自动挑选成功完成的 N 张地图')
    ap.add_argument('--candidate-step', type=int, default=7,
                    help='自动挑选时扫描 index 的步长')
    ap.add_argument('--max-steps', type=int, default=256)
    ap.add_argument('--outdir', default=os.path.join(PROJECT_ROOT, 'outputs', 'figures'))
    ap.add_argument('--mode', choices=['all', 'figs', 'gif'], default='all',
                    help='figs=只出静态图; gif=只出规划过程动图; all=两者都出')
    ap.add_argument('--gif-index', type=int, default=7,
                    help='生成 GIF 用的地图 index（默认 7，路径较长、过程清晰）')
    ap.add_argument('--gif-fps', type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device('cpu')
    print(f"[load] {args.ckpt}")
    policy = f42.load_legacy_policy(args.ckpt, device)

    # ---- GIF 模式 ----
    if args.mode in ('all', 'gif'):
        gif_dir = os.path.join(PROJECT_ROOT, 'outputs', 'gifs', 'report')
        os.makedirs(gif_dir, exist_ok=True)
        gif_path = os.path.join(gif_dir, f'rl_planning_map{args.gif_index}.gif')
        print(f"[gif] map_index={args.gif_index} ...")
        make_planning_gif(args.gif_index, policy, device, gif_path,
                          max_steps=128, fps=args.gif_fps)
        if args.mode == 'gif':
            return

    # ---- 收集 RL 成功完成的地图 ----
    results = []          # [(idx, rl_result), ...] 仅成功到达目标
    pairs = []            # [(idx, rl_result, frontier_result), ...]

    if args.indices:
        candidates = args.indices
        require_success = False
    else:
        candidates = list(range(0, 200, args.candidate_step))
        require_success = True

    for idx in candidates:
        print(f"[run] map_index={idx} ...")
        rl = safe_rl_episode(idx, policy, device, args.max_steps)
        if rl is None:
            continue
        ok = rl['done']
        print(f"      RL: dist={rl['travel_dist']:.0f}px steps={rl['steps']} done={ok}")
        if require_success and not ok:
            continue
        results.append((idx, rl))
        fr = safe_frontier_episode(idx, args.max_steps)
        if fr is not None:
            print(f"      Frontier: dist={fr['travel_dist']:.0f}px steps={fr['steps']} done={fr['done']}")
            pairs.append((idx, rl, fr))
        if len(results) >= args.auto_n:
            break

    if not results:
        print("[error] 没有可用的 episode，请调整 --indices / --max-steps")
        sys.exit(1)

    gallery_path = os.path.join(args.outdir, 'report_rl_gallery.png')
    plot_gallery(results, gallery_path)

    if pairs:
        # 对比图最多取前 4 张，避免过宽
        cmp_pairs = pairs[:4]
        compare_path = os.path.join(args.outdir, 'report_rl_vs_frontier.png')
        plot_compare(cmp_pairs, compare_path)

    # ---- 汇总指标表 ----
    print("\n===== 指标汇总 =====")
    print(f"{'map':>6} | {'RL dist':>8} {'RL steps':>8} {'RL ok':>6} | "
          f"{'FR dist':>8} {'FR steps':>8} {'FR ok':>6}")
    for idx, rl, fr in pairs:
        print(f"{idx:>6} | {rl['travel_dist']:>8.0f} {rl['steps']:>8} {str(rl['done']):>6} | "
              f"{fr['travel_dist']:>8.0f} {fr['steps']:>8} {str(fr['done']):>6}")


if __name__ == '__main__':
    main()
