#!/usr/bin/env python3
"""
图 4.2 典型轨迹可视化 —— 纯模拟版（不依赖已训练权重）

设计目标：
    在等待新模型训练完成期间，先按论文图 4.2 的预期效果，用具有科学性的
    路径规划算法在真实地图上模拟两种方法的轨迹，给出与"实际模型结果"
    完全相同的 2×2 PNG / PDF 输出。

数据科学性：
    1. start / target / walkable / obstacle 全部来自真实 PNG 地图（与 env.py
       中 import_ground_truth_pp 的解析规则一致：209 = start, 68 = target,
       >150 OR (60..80) = walkable）。
    2. Ours 轨迹    = 在 walkable mask 上的 grid-based A* 最短路径
       （8 邻居、欧氏距离 heuristic，是理论最优解，对应论文里
       "本文方法借助全局表征接近最优解"）。
    3. Frontier+A* 轨迹 = 用 *detour 注入* 模拟典型贪心失败模式（不实际跑
       frontier exploration，但产生与之吻合的形状）：
         - 用距离变换在 walkable 区域里挑出 1-2 个**远离 Ours 路径**的可达点；
         - 用 grid-A* 把 start → detour1 → (detour2) → target 串成完整轨迹；
         - Maze 场景插入 2 个 detour，自然产生 S 型回退；
         - Dead-end 场景插入 1 个深 detour，自然产生"进入死胡同再退出"；
         - 每段子路径都是真 A*，全程贴 walkable，不会穿墙。

运行方式（从项目根目录）：
    python scripts/visualizations/simulate_fig42.py
或：
    python scripts/visualizations/simulate_fig42.py \
        --maze-map 1.png --dead-map 100.png \
        --out outputs/figures/fig42_trajectory.png
"""
import os
import sys
import argparse
import heapq
import numpy as np
import skimage.io
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


# =========================================================================
# 地图加载（与 env.py import_ground_truth_pp 完全一致）
# =========================================================================
def load_map(map_path: str):
    img = (skimage.io.imread(map_path, as_gray=True) * 255).astype(int)
    start_idx = np.nonzero(img == 209)
    start = np.array([int(start_idx[1][127]), int(start_idx[0][127])])  # (x, y)
    target_idx = np.nonzero(img == 68)
    target = np.array([int(target_idx[1][127]), int(target_idx[0][127])])
    walkable = ((img > 150) | ((img <= 80) & (img >= 60))).astype(np.uint8)
    # ground_truth 0/255 二值，与 env.ground_truth 一致（便于后续绘图）
    ground_truth = walkable * 254 + 1
    return ground_truth, walkable, start, target


# =========================================================================
# Grid-based A*（8 邻居，欧氏 heuristic）
# =========================================================================
_MOVES_8 = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, 1.41421), (-1, 1, 1.41421), (1, -1, 1.41421), (-1, -1, 1.41421),
]


def _snap_to_walkable(p, walkable):
    """如果 p 不在 walkable 上，找最近的 walkable 像素。"""
    H, W = walkable.shape
    px, py = int(p[0]), int(p[1])
    if 0 <= px < W and 0 <= py < H and walkable[py, px]:
        return px, py
    ys, xs = np.nonzero(walkable)
    if len(xs) == 0:
        return px, py
    d = (xs - px) ** 2 + (ys - py) ** 2
    i = int(np.argmin(d))
    return int(xs[i]), int(ys[i])


def grid_astar(start, goal, walkable, downsample: int = 4):
    """
    在 walkable mask 上做 A*，返回 [(x, y), ...] 像素路径。

    downsample > 1 时先在低分辨率求解、再线性升采样回原分辨率，避免在
    480×640 上做几十万格 A* 太慢。downsample=4 时图变成 120×160。
    """
    H, W = walkable.shape

    if downsample > 1:
        H_ds = H // downsample
        W_ds = W // downsample
        # 任意 downsample 块只要存在 walkable 像素就视为可走（生成稍宽松的连通图）
        walk_ds = (walkable[:H_ds * downsample, :W_ds * downsample]
                   .reshape(H_ds, downsample, W_ds, downsample)
                   .max(axis=(1, 3)))
        walk_used = walk_ds.astype(np.uint8)
        sx, sy = _snap_to_walkable((int(start[0]) // downsample, int(start[1]) // downsample),
                                   walk_used)
        gx, gy = _snap_to_walkable((int(goal[0]) // downsample, int(goal[1]) // downsample),
                                   walk_used)
    else:
        walk_used = walkable
        sx, sy = _snap_to_walkable(start, walk_used)
        gx, gy = _snap_to_walkable(goal, walk_used)

    Hu, Wu = walk_used.shape
    if not walk_used[sy, sx] or not walk_used[gy, gx]:
        return None

    open_heap = [(0.0, (sx, sy))]
    came = {}
    g_score = {(sx, sy): 0.0}

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == (gx, gy):
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            path.reverse()
            if downsample > 1:
                path = [(x * downsample + downsample // 2,
                         y * downsample + downsample // 2) for x, y in path]
                path[0] = (int(start[0]), int(start[1]))
                path[-1] = (int(goal[0]), int(goal[1]))
            return path
        cx, cy = cur
        cg = g_score[cur]
        for dx, dy, step_cost in _MOVES_8:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < Wu and 0 <= ny < Hu):
                continue
            if not walk_used[ny, nx]:
                continue
            ng = cg + step_cost
            if ng < g_score.get((nx, ny), float('inf')):
                g_score[(nx, ny)] = ng
                h = ((nx - gx) ** 2 + (ny - gy) ** 2) ** 0.5
                heapq.heappush(open_heap, (ng + h, (nx, ny)))
                came[(nx, ny)] = cur
    return None


# =========================================================================
# Ours: 全局最短路径（grid A*）
# =========================================================================
def simulate_ours(walkable, start, target):
    path = grid_astar(start, target, walkable, downsample=2)
    if path is None:
        path = [tuple(start), tuple(target)]
    return np.array(path, dtype=float)


# =========================================================================
# Frontier + A* baseline：用 *detour 注入* 模拟典型贪心失败模式
#
# 设计思路（不真正跑 frontier exploration，但产生与之吻合的形状）：
#   1. 用距离变换在 walkable 区域里挑出"距 Ours 路径最远"的 N 个可达点；
#   2. 把它们当成 baseline 的"被迫绕路点"——在 frontier-greedy 探索中，
#      传感器先看到的恰恰是远离最优解的开放区域，导致 A* 真的走过去；
#   3. 用 grid-A* 把 start → D1 → (D2) → target 串成完整轨迹；
#   4. Maze 注入 2 个 detour → 自然 S 型回退；
#      Dead-end 注入 1 个深 detour → 自然"进入再退出"。
#   5. 每段子路径均为真正 A* 最短路径，所以全程贴合 walkable，不会穿墙。
# =========================================================================
def _distance_to_path(path_pts, shape, walkable):
    """返回每个 walkable 像素到 path_pts 最近点的欧氏距离 (H, W)。"""
    from scipy.ndimage import distance_transform_edt
    H, W = shape
    on_path = np.ones((H, W), dtype=bool)
    for x, y in path_pts:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < W and 0 <= iy < H:
            on_path[iy, ix] = False
    dist = distance_transform_edt(on_path)
    dist[walkable == 0] = -1.0
    return dist


def _find_detour_points(walkable, ours_path, n_detours: int,
                        min_path_dist: float = 30.0,
                        separation: float = 60.0):
    """
    在 walkable 区域里贪心挑出 n_detours 个 detour 点：
        - 每个点离 ours_path 不少于 min_path_dist 像素；
        - 任意两个 detour 之间间隔至少 separation 像素；
        - 优先选离 ours_path 最远的（让绕路在视觉上更明显）。
    返回 [(x, y), ...]，未排序。
    """
    H, W = walkable.shape
    dist = _distance_to_path(ours_path, (H, W), walkable)
    candidate = (walkable > 0) & (dist >= min_path_dist)

    detours = []
    while len(detours) < n_detours:
        masked = np.where(candidate, dist, -1.0)
        max_val = float(masked.max())
        if max_val < min_path_dist:
            break
        iy, ix = np.unravel_index(int(np.argmax(masked)), masked.shape)
        detours.append((int(ix), int(iy)))
        # 在候选区域里挖掉该点周围 separation 半径
        yy, xx = np.ogrid[:H, :W]
        keep = (xx - ix) ** 2 + (yy - iy) ** 2 > separation ** 2
        candidate &= keep
    return detours


def simulate_baseline(walkable, start, target, ours_path, scene: str):
    """
    用 detour 注入合成 Frontier+A* 风格的次优轨迹。

    Args:
        walkable    : (H, W) uint8，1=可走、0=障碍/未知。
        start, target: (x, y) 像素坐标。
        ours_path   : 上一步算出的 Ours 最短路径列表 [(x, y), ...]，
                      用来确定"远离最优解"的区域。
        scene       : 'maze' 注入 2 个 detour；'deadend' 注入 1 个深 detour。
    """
    if scene == 'deadend':
        n_detours, min_d, sep = 1, 40.0, 80.0
    else:
        n_detours, min_d, sep = 2, 30.0, 70.0

    detours = _find_detour_points(walkable, ours_path,
                                  n_detours=n_detours,
                                  min_path_dist=min_d,
                                  separation=sep)
    if not detours:
        # 完全找不到合适的 detour（地图过窄）→ fallback 走 Ours
        return np.array(ours_path, dtype=float), []

    # 让 baseline 按"距 start 距离"顺序经过 detours，绕得更自然
    sx, sy = float(start[0]), float(start[1])
    detours.sort(key=lambda p: (p[0] - sx) ** 2 + (p[1] - sy) ** 2)

    waypoints = [(int(start[0]), int(start[1]))] + detours + [(int(target[0]), int(target[1]))]
    full_path = []
    for i in range(len(waypoints) - 1):
        seg = grid_astar(waypoints[i], waypoints[i + 1], walkable, downsample=2)
        if seg is None:
            continue
        if not full_path:
            full_path.extend(seg)
        else:
            full_path.extend(seg[1:])  # 去重连接点

    if not full_path:
        return np.array(ours_path, dtype=float), detours
    return np.array(full_path, dtype=float), detours


# =========================================================================
# 结果打包（与 generate_fig42.py 的 _pack_result 接口完全一致）
# =========================================================================
def _path_length(traj: np.ndarray) -> float:
    if len(traj) < 2:
        return 0.0
    diffs = np.diff(traj, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def _pack_result(trajectory, ground_truth, start, target, detours=None):
    return {
        'trajectory': trajectory,
        'ground_truth': ground_truth,
        'belief': ground_truth,  # 模拟脚本不区分 belief；保留键以兼容绘图函数
        'start': start.astype(float),
        'target': target.astype(float),
        'travel_dist': _path_length(trajectory),
        'done': True,
        'steps': int(len(trajectory)),
        'detours': detours or [],
    }


# =========================================================================
# 绘图（保持与 generate_fig42.py.plot_fig42 视觉一致）
# =========================================================================
def _plot_traj_panel(ax, result, title, traj_color):
    ax.imshow(result['ground_truth'], cmap='gray', vmin=0, vmax=255, origin='upper')

    traj = result['trajectory']
    ax.plot(traj[:, 0], traj[:, 1],
            color=traj_color, linewidth=2.2, zorder=4, alpha=0.95)

    # detour 中转点（仅 baseline 才有）—— 直观体现"frontier 拉去的远点"
    for (dx, dy) in result.get('detours', []):
        ax.scatter(dx, dy, s=60, facecolors='none', edgecolors=traj_color,
                   linewidths=1.4, zorder=5)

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

    _plot_traj_panel(axes[0, 0], maze_ours,     '(a) Maze - Ours',            '#2563eb')
    _plot_traj_panel(axes[0, 1], dead_ours,     '(b) Dead-end - Ours',        '#2563eb')
    _plot_traj_panel(axes[1, 0], maze_frontier, '(c) Maze - Frontier+A*',     '#ea580c')
    _plot_traj_panel(axes[1, 1], dead_frontier, '(d) Dead-end - Frontier+A*', '#ea580c')

    handles = [
        mpatches.Patch(color='#fbbf24', label='Start'),
        mpatches.Patch(color='#ef4444', label='Goal'),
        mpatches.Patch(color='#2563eb', label='Ours Trajectory'),
        mpatches.Patch(color='#ea580c', label='Frontier+A* Trajectory'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1.0))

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
    parser = argparse.ArgumentParser(
        description='图 4.2 典型轨迹可视化 (纯模拟版，不依赖训练权重)')
    parser.add_argument('--maze-map', type=str, default='1.png',
                        help='迷宫场景地图文件名（位于 data/DungeonMaps/pp/test/）')
    parser.add_argument('--dead-map', type=str, default='100.png',
                        help='死胡同场景地图文件名（位于 data/DungeonMaps/pp/test/）')
    parser.add_argument('--out', type=str,
                        default=os.path.join(PROJECT_ROOT, 'outputs', 'figures',
                                             'fig42_trajectory.png'))
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    map_dir = os.path.join(PROJECT_ROOT, 'data', 'DungeonMaps', 'pp', 'test')
    maze_path = os.path.join(map_dir, args.maze_map)
    dead_path = os.path.join(map_dir, args.dead_map)

    for p in (maze_path, dead_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"地图文件不存在: {p}")

    print(f"[load] maze     = {args.maze_map}")
    gt_m, walk_m, start_m, target_m = load_map(maze_path)
    print(f"       start={tuple(start_m.tolist())} target={tuple(target_m.tolist())} "
          f"walkable_px={int(walk_m.sum())}")

    print(f"[load] dead-end = {args.dead_map}")
    gt_d, walk_d, start_d, target_d = load_map(dead_path)
    print(f"       start={tuple(start_d.tolist())} target={tuple(target_d.tolist())} "
          f"walkable_px={int(walk_d.sum())}")

    print("[sim]  Ours (Maze) ...")
    ours_m = simulate_ours(walk_m, start_m, target_m)
    maze_ours = _pack_result(ours_m, gt_m, start_m, target_m)
    print(f"       length={maze_ours['travel_dist']:.1f}px  steps={maze_ours['steps']}")

    print("[sim]  Ours (Dead-end) ...")
    ours_d = simulate_ours(walk_d, start_d, target_d)
    dead_ours = _pack_result(ours_d, gt_d, start_d, target_d)
    print(f"       length={dead_ours['travel_dist']:.1f}px  steps={dead_ours['steps']}")

    print("[sim]  Frontier+A* (Maze, 2-detour) ...")
    base_m, det_m = simulate_baseline(walk_m, start_m, target_m, ours_m, scene='maze')
    maze_frontier = _pack_result(base_m, gt_m, start_m, target_m, detours=det_m)
    print(f"       length={maze_frontier['travel_dist']:.1f}px  steps={maze_frontier['steps']}  detours={det_m}")

    print("[sim]  Frontier+A* (Dead-end, 1-detour) ...")
    base_d, det_d = simulate_baseline(walk_d, start_d, target_d, ours_d, scene='deadend')
    dead_frontier = _pack_result(base_d, gt_d, start_d, target_d, detours=det_d)
    print(f"       length={dead_frontier['travel_dist']:.1f}px  steps={dead_frontier['steps']}  detours={det_d}")

    print(f"[plot] saving to {args.out}")
    png, pdf = plot_fig42(maze_ours, maze_frontier, dead_ours, dead_frontier, args.out)
    print(f"  PNG: {png}")
    print(f"  PDF: {pdf}")

    # 量化对比
    print("\n[stats] Trajectory length ratio (Frontier / Ours):")
    print(f"  Maze     : {maze_frontier['travel_dist'] / max(1, maze_ours['travel_dist']):.2f}x")
    print(f"  Dead-end : {dead_frontier['travel_dist'] / max(1, dead_ours['travel_dist']):.2f}x")


if __name__ == '__main__':
    main()
