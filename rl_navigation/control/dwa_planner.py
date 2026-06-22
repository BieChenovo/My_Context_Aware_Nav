#!/usr/bin/env python3
"""
DWA (Dynamic Window Approach) 局部规划器
将 RL 输出的 Local Goal 转为平滑的 (v, omega) 指令，考虑运动学约束与避障。
参考: PythonRobotics (AtsushiSakai), 适配差速底盘与 robot_belief 栅格地图。
机器人参数统一由 test_parameter.py 管理，更换机器人只需改参数文件。
"""
import math
import numpy as np

from rl_navigation.config.inference_config import (
    ROBOT_RADIUS, ROBOT_MAX_SPEED, ROBOT_MIN_SPEED,
    ROBOT_MAX_YAW_RATE, ROBOT_MAX_ACCEL, ROBOT_MAX_DYAW,
    DWA_V_RESOLUTION, DWA_YAW_RESOLUTION, DWA_DT, DWA_PREDICT_TIME,
    DWA_GOAL_COST_GAIN, DWA_SPEED_COST_GAIN, DWA_OBSTACLE_COST_GAIN,
)


class DWAConfig:
    """从 test_parameter.py 读取参数；支持 kwargs 覆盖单个值。"""
    def __init__(self, **overrides):
        self.max_speed = ROBOT_MAX_SPEED
        self.min_speed = ROBOT_MIN_SPEED
        self.max_yaw_rate = ROBOT_MAX_YAW_RATE
        self.max_accel = ROBOT_MAX_ACCEL
        self.max_delta_yaw_rate = ROBOT_MAX_DYAW
        self.v_resolution = DWA_V_RESOLUTION
        self.yaw_rate_resolution = DWA_YAW_RESOLUTION
        self.dt = DWA_DT
        self.predict_time = DWA_PREDICT_TIME
        self.to_goal_cost_gain = DWA_GOAL_COST_GAIN
        self.speed_cost_gain = DWA_SPEED_COST_GAIN
        self.obstacle_cost_gain = DWA_OBSTACLE_COST_GAIN
        self.robot_radius = ROBOT_RADIUS
        for k, v in overrides.items():
            setattr(self, k, v)


def belief_to_obstacles(robot_belief, resolution, map_center, sample_step=4):
    """
    从 robot_belief 栅格提取障碍物世界坐标列表。
    robot_belief: [H, W], 1=障碍, 255=可行, 127=未知
    resolution: 米/像素
    map_center: (center_x, center_y) 像素，对应世界 (0,0)
    """
    obs_px = np.where(robot_belief == 1)
    if len(obs_px[0]) == 0:
        return np.array([[100, 100]])  # 远处虚拟障碍，避免空数组
    rows, cols = obs_px[0][::sample_step], obs_px[1][::sample_step]
    cx, cy = map_center
    world_x = (cols - cx) * resolution
    world_y = (rows - cy) * resolution
    return np.column_stack([world_x, world_y])


def motion(x, u, dt):
    """差速模型: x = [x, y, yaw, v, omega]"""
    x = np.array(x, dtype=float)
    x[2] += u[1] * dt
    x[0] += u[0] * math.cos(x[2]) * dt
    x[1] += u[0] * math.sin(x[2]) * dt
    x[3] = u[0]
    x[4] = u[1]
    return x


def calc_dynamic_window(x, config):
    """根据当前状态与加速度限制计算动态窗口"""
    Vs = [config.min_speed, config.max_speed,
          -config.max_yaw_rate, config.max_yaw_rate]
    Vd = [x[3] - config.max_accel * config.dt,
          x[3] + config.max_accel * config.dt,
          x[4] - config.max_delta_yaw_rate * config.dt,
          x[4] + config.max_delta_yaw_rate * config.dt]
    return [max(Vs[0], Vd[0]), min(Vs[1], Vd[1]),
            max(Vs[2], Vd[2]), min(Vs[3], Vd[3])]


def predict_trajectory(x_init, v, yaw_rate, config):
    """预测给定 (v, yaw_rate) 的轨迹"""
    x = np.array(x_init, dtype=float)
    trajectory = [x.copy()]
    for _ in range(int(config.predict_time / config.dt)):
        x = motion(x, [v, yaw_rate], config.dt)
        trajectory.append(x.copy())
    return np.array(trajectory)


def calc_obstacle_cost(trajectory, ob, config):
    """障碍物代价：碰撞=inf，否则 1/min_dist"""
    if ob is None or len(ob) == 0:
        return 0.0
    ox, oy = ob[:, 0], ob[:, 1]
    dx = trajectory[:, 0] - ox[:, None]
    dy = trajectory[:, 1] - oy[:, None]
    r = np.hypot(dx, dy)
    if np.any(r <= config.robot_radius):
        return float('inf')
    return 1.0 / np.min(r)


def calc_to_goal_cost(trajectory, goal):
    """目标代价：终点到目标的距离 + 终点朝向与目标方向的夹角"""
    dx = goal[0] - trajectory[-1, 0]
    dy = goal[1] - trajectory[-1, 1]
    dist = math.hypot(dx, dy)
    error_angle = math.atan2(dy, dx)
    cost_angle = error_angle - trajectory[-1, 2]
    cost_angle = abs(math.atan2(math.sin(cost_angle), math.cos(cost_angle)))
    return dist + 0.5 * cost_angle  # 距离优先，朝向次之


def dwa_control(x, goal, ob, config):
    """
    主接口：给定状态 x、目标 goal、障碍 ob，返回 (v, omega)。
    x: [x, y, yaw, v, omega]
    goal: [gx, gy]
    ob: (N, 2) 障碍物世界坐标
    """
    dw = calc_dynamic_window(x, config)
    best_u = [0.0, 0.0]
    min_cost = float('inf')

    for v in np.arange(dw[0], dw[1] + 1e-6, config.v_resolution):
        for y in np.arange(dw[2], dw[3] + 1e-6, config.yaw_rate_resolution):
            traj = predict_trajectory(x, v, y, config)
            to_goal = config.to_goal_cost_gain * calc_to_goal_cost(traj, goal)
            speed = config.speed_cost_gain * (config.max_speed - traj[-1, 3])
            obs = config.obstacle_cost_gain * calc_obstacle_cost(traj, ob, config)
            cost = to_goal + speed + obs
            if cost < min_cost:
                min_cost = cost
                best_u = [v, y]

    # 防卡住：v≈0 时朝目标方向转向，避免固定方向原地打转
    if abs(best_u[0]) < 0.01 and abs(x[3]) < 0.01:
        angle_to_goal = math.atan2(goal[1] - x[1], goal[0] - x[0])
        yaw_err = angle_to_goal - x[2]
        yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))
        turn_omega = np.clip(yaw_err * 2.0, -config.max_delta_yaw_rate, config.max_delta_yaw_rate)
        best_u[1] = turn_omega if abs(turn_omega) > 0.3 else (config.max_delta_yaw_rate if yaw_err > 0 else -config.max_delta_yaw_rate)

    return best_u
