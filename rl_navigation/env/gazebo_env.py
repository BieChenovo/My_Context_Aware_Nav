#!/usr/bin/env python3
import signal
import rospy
import numpy as np
import math
import copy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from tf.transformations import euler_from_quaternion
import math
import matplotlib.pyplot as plt
from skimage.measure import block_reduce

from rl_navigation.graph.generator import Graph_generator
from rl_navigation.graph.graph import a_star
from rl_navigation.graph.node import Node
from rl_navigation.control.dwa_planner import (
    DWAConfig,
    belief_to_obstacles,
    dwa_control,
)

# Ctrl+C 中断标志，供 move_robot_to 等循环检查
_interrupt_requested = False
# 用于 Ctrl+C 时立即发布停止指令，避免机器人继续执行最后的角速度
_stop_publisher = None

def _sigint_handler(sig, frame):
    global _interrupt_requested, _stop_publisher
    _interrupt_requested = True
    if _stop_publisher is not None:
        try:
            _stop_publisher.publish(Twist())
        except Exception:
            pass
    rospy.signal_shutdown('Ctrl+C received')


class GazeboEnv:
    def __init__(self, map_size=(400, 400), resolution=0.05, sensor_range_px=80, target_position=None,
                 obstacle_inflation_px=2, use_dwa=True, grid_points=None, sensor_max_range=3.5,
                 safety_margin_px=4):
        # 初始化 ROS
        rospy.init_node('rl_gazebo_bridge', anonymous=True)
        signal.signal(signal.SIGINT, _sigint_handler)

        # 核心参数
        self.resolution = resolution # 1像素 = 0.05米
        self.map_h, self.map_w = map_size
        self.sensor_range_px = sensor_range_px

        # 目标点：默认 (2, 2) 避免太靠近场地边缘
        if target_position is None:
            target_position = (2.0, 2.0)
        self.target_position = np.array(target_position, dtype=float)
        # 障碍膨胀半径（像素）：柱子等有物理宽度，单点会漏；4px≈0.2m 含机器人安全边距
        self.obstacle_inflation_px = obstacle_inflation_px
        # 控制模式：True=DWA 局部规划器，False=PID 直线追踪
        self.use_dwa = use_dwa
        self.dwa_config = DWAConfig() if use_dwa else None
        # 雷达最大有效视距 (m)：TurtleBot3 LDS-01 约 3.5m，超出的 inf 按此处理，避免墙外被标为可行
        self.sensor_max_range = sensor_max_range
        # 记录被判定为不可达的像素坐标，用于可视化
        self.unreachable_points = []
        # 记录轨迹和每步 RL 选择的目标点（像素坐标），用于可视化
        self.trajectory = []
        self.rl_targets = []

        # 初始化 robot_belief (全灰地图: 127)，这是一个 400x400 的数组，用来存机器人看到的地图
        self.robot_belief = np.ones((self.map_h, self.map_w)) * 127
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        
        # 机器人状态
        self.robot_pos_world = np.array([0.0, 0.0])  # 世界坐标 (米)
        self.robot_yaw = 0.0
        self.robot_vel_linear = 0.0   # 线速度 m/s (DWA 需要)
        self.robot_omega = 0.0        # 角速度 rad/s (DWA 需要)
        
        # 先计算一次 Frontiers
        self.frontiers = self.find_frontier()

        # 初始化原来的 Graph Generator，注意我们要把世界坐标转换成像素坐标传给它
        start_px = self.world_to_pixel(self.robot_pos_world)       
        target_px = self.world_to_pixel(self.target_position)  
        self.graph_generator = Graph_generator(
            map_size=map_size,
            k_size=20,
            sensor_range=self.sensor_range_px,
            target_position=target_px,
            plot=False,
            grid_points=grid_points,
            safety_margin_px=safety_margin_px
        )
        self.graph_generator.route_node.append(start_px)
        self.graph_generator.generate_graph(
            start_px, 
            self.robot_belief, # ground_truth 使用当前的 belief
            self.robot_belief, 
            self.frontiers
        )
        # 初始化 node_coords 等，供 GazeboTestWorker 的 get_observations 使用
        self.node_coords = self.graph_generator.node_coords
        self.graph = self.graph_generator.graph.edges
        self.node_utility = self.graph_generator.node_utility
        self.indicator = self.graph_generator.indicator
        self.direction_vector = self.graph_generator.direction_vector
        self.explored_rate = 0.0

        # ROS 接口
        self.pub_cmd = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.sub_odom = rospy.Subscriber('/odom', Odometry, self.odom_cb)
        self.sub_scan = rospy.Subscriber('/scan', LaserScan, self.scan_cb)

        global _stop_publisher
        _stop_publisher = self.pub_cmd
        rospy.on_shutdown(self._stop_robot_on_shutdown)

        print("Gazebo 环境初始化完成！")

    def initial_scan(self, duration=6.0, angular_speed=0.8):
        """启动前原地旋转扫描，建立初始地图，然后重新生成图。"""
        print(f"初始扫描中 (旋转 {duration}s) ...")
        cmd = Twist()
        cmd.angular.z = angular_speed
        t_end = rospy.get_time() + duration
        while rospy.get_time() < t_end and not rospy.is_shutdown():
            self.pub_cmd.publish(cmd)
            rospy.sleep(0.1)
        self.pub_cmd.publish(Twist())
        rospy.sleep(0.5)

        # 用扫描后的 belief 重建图
        start_px = self.world_to_pixel(self.robot_pos_world)
        self.frontiers = self.find_frontier()
        self.graph_generator.route_node = [start_px]
        self.graph_generator.nodes_list = []
        self.graph_generator.edge_clear_all_nodes()
        self.graph_generator.generate_graph(
            start_px, self.robot_belief, self.robot_belief, self.frontiers
        )
        self.node_coords = self.graph_generator.node_coords
        self.graph = self.graph_generator.graph.edges
        self.node_utility = self.graph_generator.node_utility
        self.indicator = self.graph_generator.indicator
        self.direction_vector = self.graph_generator.direction_vector
        self.old_robot_belief = copy.deepcopy(self.robot_belief)

        n = len(self.node_coords) if self.node_coords is not None else 0
        print(f"初始扫描完成，地图已建立，生成 {n} 个节点")

    def _stop_robot_on_shutdown(self):
        """节点关闭时立即停止机器人，避免 Ctrl+C 后继续旋转"""
        try:
            self.pub_cmd.publish(Twist())
        except Exception:
            pass

    def world_to_pixel(self, world_pos):
        # 把 Gazebo 的 (x, y) 米 转换成 像素坐标 (row, col)
        # 假设地图中心是 (0,0)
        # x -> col, y -> row
        center_x = self.map_w // 2
        center_y = self.map_h // 2
        
        px_x = int(world_pos[0] / self.resolution) + center_x
        px_y = int(world_pos[1] / self.resolution) + center_y
        return np.array([px_x, px_y])

    def pixel_to_world(self, px_pos):
        center_x = self.map_w // 2
        center_y = self.map_h // 2
        
        world_x = (px_pos[0] - center_x) * self.resolution
        world_y = (px_pos[1] - center_y) * self.resolution
        return np.array([world_x, world_y])

    def find_index_from_coords(self, position):
        """根据像素坐标找到最近的图节点索引（与 env.py 保持一致）"""
        return np.argmin(np.linalg.norm(self.node_coords - position, axis=1))

    def odom_cb(self, msg):
        # 更新机器人位置
        self.robot_pos_world[0] = msg.pose.pose.position.x
        self.robot_pos_world[1] = msg.pose.pose.position.y

        # 更新朝向
        orientation = msg.pose.pose.orientation
        (_, _, yaw) = euler_from_quaternion([orientation.x, orientation.y, orientation.z, orientation.w])
        self.robot_yaw = yaw

        # 更新速度（DWA 需要）
        self.robot_vel_linear = msg.twist.twist.linear.x
        self.robot_omega = msg.twist.twist.angular.z

    def scan_cb(self, msg):
        # 1. 获取机器人当前的像素位置
        robot_px = self.world_to_pixel(self.robot_pos_world)
        rx, ry = robot_px[0], robot_px[1]
        
        # 2. 遍历雷达的每一束光
        # TurtleBot3 LDS-01: 360 束, 1°/束。
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment

        for i in range(len(msg.ranges)):
            dist = msg.ranges[i]

            if dist == float('inf') or dist > self.sensor_max_range:
                dist = self.sensor_max_range
            elif dist < 0.1:
                continue

            theta = self.robot_yaw + angle_min + i * angle_increment

            ox = self.robot_pos_world[0] + dist * math.cos(theta)
            oy = self.robot_pos_world[1] + dist * math.sin(theta)

            obstacle_px = self.world_to_pixel(np.array([ox, oy]))
            ox_px, oy_px = obstacle_px[0], obstacle_px[1]

            if not (0 <= ox_px < self.map_w and 0 <= oy_px < self.map_h):
                continue
            if not (0 <= rx < self.map_w and 0 <= ry < self.map_h):
                continue

            hit_obstacle = dist < self.sensor_max_range - 0.05

            # Bresenham 画自由空间，但不覆盖已标记的障碍像素
            line_points = bresenham((rx, ry), (ox_px, oy_px))
            for pt in line_points:
                if 0 <= pt[0] < self.map_w and 0 <= pt[1] < self.map_h:
                    if self.robot_belief[pt[1], pt[0]] != 1:
                        self.robot_belief[pt[1], pt[0]] = 255

            if hit_obstacle:
                _mark_obstacle_inflated(self.robot_belief, ox_px, oy_px, self.map_w, self.map_h,
                                        inflation_radius_px=self.obstacle_inflation_px)
        try:
            # 存到当前目录下，文件名固定，每次覆盖
            plt.imsave('debug_view.png', self.robot_belief, cmap='gray')
            # 打印一个 "+" 号表示地图更新了一次
            print("+", end="", flush=True) 
        except Exception as e:
            pass

    def _plan_waypoints(self, target_node_px):
        """
        用 A* 在图上规划从当前位置到目标节点的路径，返回中间 waypoint 的像素坐标列表。
        如果 A* 失败或目标就是邻居，退化为直接前往目标。
        """
        current_px = self.world_to_pixel(self.robot_pos_world)
        current_idx = self.find_index_from_coords(current_px)
        target_idx = self.find_index_from_coords(target_node_px)

        if current_idx == target_idx:
            return [np.array(target_node_px, dtype=float)]

        try:
            path, cost = a_star(current_idx, target_idx,
                                self.node_coords, self.graph_generator.graph)
        except Exception as e:
            print(f"  A* 规划失败: {e}，退化为直线")
            path = None

        if path is None or len(path) <= 1:
            return [np.array(target_node_px, dtype=float)]

        waypoints = [self.node_coords[idx].astype(float) for idx in path[1:]]
        if len(waypoints) > 1:
            wp_world = [self.pixel_to_world(wp) for wp in waypoints]
            wp_str = " → ".join([f"({w[0]:.1f},{w[1]:.1f})" for w in wp_world])
            print(f"  A* 路径 ({len(waypoints)} 步): {wp_str}")
        return waypoints

    def step(self, next_node_px):
        """
        这是 RL 调用的主函数
        input: next_node_px (RL 想要去的下一个像素点)
        output: reward, done, current_pos_px, travel_dist
        """
        # 0. 记录 RL 目标点和当前位置（轨迹）
        self.rl_targets.append(np.array(next_node_px, dtype=float))
        self.trajectory.append(self.world_to_pixel(self.robot_pos_world).astype(float))

        # 1. 用 A* 规划路径，然后逐段用 DWA/PID 行走
        waypoints = self._plan_waypoints(next_node_px)
        target_world = self.pixel_to_world(next_node_px)
        mode_str = 'DWA' if self.use_dwa else 'PID'
        print(f"正在前往: {target_world} ... ({mode_str})")

        status = 'arrived'
        for i, wp_px in enumerate(waypoints):
            wp_world = self.pixel_to_world(wp_px)
            if self.use_dwa:
                status = self.move_robot_to_dwa(wp_world)
            else:
                status = self.move_robot_to(wp_world)
            if status != 'arrived':
                break
    
        # 2. 获取当前的像素坐标
        current_px = self.world_to_pixel(self.robot_pos_world)

        # 2.5a 标记已访问
        self.graph_generator.route_node.append(current_px)
        visited_index = self.find_index_from_coords(next_node_px)
        if visited_index < len(self.graph_generator.nodes_list):
            self.graph_generator.nodes_list[visited_index].set_visited()

        # 2.5b 卡住时记入不可达黑名单（不污染 robot_belief 地图）
        #      update_graph 之后会过滤掉黑名单附近的节点
        if status == 'stuck':
            pt = np.array([int(next_node_px[0]), int(next_node_px[1])])
            self.unreachable_points.append(pt)
            print(f"  ✗ 卡住，节点 ({pt[0]},{pt[1]}) 已加入不可达黑名单")
        elif status == 'timeout':
            print(f"  ⏱ 超时未到达")

        # 3. 更新 Frontiers (探索边界)
        # 计算探索率：已探索 = 可行(255) + 障碍(1)，未探索 = 灰色(127)
        self.explored_rate = np.sum(self.robot_belief != 127) / (self.map_w * self.map_h)

        # 4. 调用原来的 Graph Generator 更新图
        # update_graph 需要比较 "这一步看到的" 和 "上一步看到的" 区别
        frontiers = self.find_frontier()       
        try:
            # 调用 update_graph
            self.node_coords, self.graph, self.node_utility, self.indicator, self.direction_vector = \
                self.graph_generator.update_graph(
                    current_px, 
                    self.robot_belief, 
                    self.old_robot_belief, 
                    frontiers,      # 新的边界
                    self.frontiers  # 旧的边界
                )
        except Exception as e:
            print(f"Graph生成出错: {e}")
            pass

        # 不可达节点的排除由 gazebo_test_worker.select_node 的 excluded_positions 处理
        # 不在此处过滤 node_coords，避免与 graph edges 维度不一致导致模型崩溃

        # 更新 old_belief 为下一次做准备
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        self.frontiers = frontiers

        # 5. [可视化] 把生成的节点画在图上
        self.save_debug_map_with_nodes()

        # 6. 计算奖励
        dist_to_goal = np.linalg.norm(self.robot_pos_world - self.target_position)
        reward = -0.1
        done = False
        if dist_to_goal < 0.5:
            reward = 20
            done = True
            print("到达目标！")
            
        return reward, done, current_px, 0.0

    def save_debug_map_with_nodes(self):
        try:
            import matplotlib.pyplot as plt

            plt.clf()
            plt.imshow(self.robot_belief, cmap='gray', origin='upper')

            # 1. 图节点
            if self.graph_generator.node_coords is not None:
                nodes = self.graph_generator.node_coords
                plt.scatter(nodes[:, 0], nodes[:, 1], c='red', s=5, label='Nodes', zorder=2)

            # 2. 机器人轨迹（蓝色连线 + 小圆点）
            if len(self.trajectory) >= 2:
                traj = np.array(self.trajectory)
                plt.plot(traj[:, 0], traj[:, 1], c='deepskyblue', linewidth=1.2,
                         alpha=0.7, zorder=3)
                plt.scatter(traj[:, 0], traj[:, 1], c='deepskyblue', s=8,
                            zorder=4, label='Trajectory')

            # 3. RL 每步选择的目标点（橙色三角，按步骤编号）
            if self.rl_targets:
                rt = np.array(self.rl_targets)
                plt.scatter(rt[:, 0], rt[:, 1], c='orange', s=25, marker='^',
                            zorder=5, label='RL Goals')
                for idx, pt in enumerate(rt):
                    plt.annotate(str(idx + 1), (pt[0], pt[1]), fontsize=5,
                                 color='orange', ha='center', va='bottom',
                                 xytext=(0, 3), textcoords='offset points', zorder=5)

            # 4. 不可达点
            if self.unreachable_points:
                up = np.array(self.unreachable_points)
                plt.scatter(up[:, 0], up[:, 1], c='yellow', s=30, marker='x',
                            linewidths=1.5, zorder=6, label='Unreachable')

            # 5. 最终目标
            target_px = self.world_to_pixel(self.target_position)
            plt.scatter(target_px[0], target_px[1], c='lime', s=50, marker='*',
                        zorder=7, label='Target')

            # 6. 机器人当前位置
            robot_px = self.world_to_pixel(self.robot_pos_world)
            plt.scatter(robot_px[0], robot_px[1], c='blue', s=25, zorder=8, label='Robot')

            plt.legend(fontsize=6, loc='upper right')
            plt.savefig('debug_nodes.png', dpi=150)
            print("Graph可视化已保存至 debug_nodes.png")

        except Exception as e:
            print(f"画图失败: {e}")
    
    def find_frontier(self):
        # 1. 先对地图进行降采样 (把 400x400 变成 100x100)，加快计算
        # resolution = 4
        downsampled_belief = block_reduce(self.robot_belief.copy(), block_size=(4, 4), func=np.min)
        
        # 2. 边缘检测算法
        y_len = downsampled_belief.shape[0]
        x_len = downsampled_belief.shape[1]
        mapping = (downsampled_belief == 127) * 1 # 找出未知区域
        mapping = np.pad(mapping, ((1, 1), (1, 1)), 'constant', constant_values=0)
        
        # 卷积操作找边缘
        fro_map = mapping[2:][:, 1:x_len + 1] + mapping[:y_len][:, 1:x_len + 1] + mapping[1:y_len + 1][:, 2:] + \
                  mapping[1:y_len + 1][:, :x_len] + mapping[:y_len][:, 2:] + mapping[2:][:, :x_len] + mapping[2:][:, 2:] + \
                  mapping[:y_len][:, :x_len]
        
        ind_free = np.where(downsampled_belief.ravel(order='F') == 255)[0]
        ind_fron_1 = np.where(1 < fro_map.ravel(order='F'))[0]
        ind_fron_2 = np.where(fro_map.ravel(order='F') < 8)[0]
        ind_fron = np.intersect1d(ind_fron_1, ind_fron_2)
        ind_to = np.intersect1d(ind_free, ind_fron)
        
        # 3. 还原坐标
        map_x = x_len
        map_y = y_len
        x = np.linspace(0, map_x - 1, map_x)
        y = np.linspace(0, map_y - 1, map_y)
        t1, t2 = np.meshgrid(x, y)
        points = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
        f = points[ind_to]
        f = f.astype(int)
        f = f * 4 # 乘回分辨率
        
        # 防止为空导致报错
        if len(f) == 0:
            return np.array([[0, 0]])
            
        return f
    
    def move_robot_to(self, target_world, arrival_dist=0.15, control_hz=20,
                      kp_ang=2.0, ki_ang=0.1, kd_ang=0.05,
                      kp_lin=0.5, max_linear=0.22, max_angular=2.84,
                      timeout=15.0, stuck_threshold=0.04, stuck_time=4.0):
        """
        使用 PID 控制让 TurtleBot3 平滑行驶到目标点。
        Returns True if arrived, False if stuck/timeout.
        """
        global _interrupt_requested
        rate = rospy.Rate(control_hz)
        t_start = rospy.get_time()
        last_pos = np.copy(self.robot_pos_world)
        stuck_t_start = rospy.get_time()
        integral_ang = 0.0
        prev_yaw_error = None

        while not (_interrupt_requested or rospy.is_shutdown()):
            t_now = rospy.get_time()
            if t_now - t_start > timeout:
                rospy.logwarn(f"move_robot_to 超时 ({timeout}s)，停止")
                self.pub_cmd.publish(Twist())
                return 'timeout'
            if _interrupt_requested:
                self.pub_cmd.publish(Twist())
                return 'timeout'

            dx = target_world[0] - self.robot_pos_world[0]
            dy = target_world[1] - self.robot_pos_world[1]
            dist = math.hypot(dx, dy)

            if dist < arrival_dist:
                self.pub_cmd.publish(Twist())
                return 'arrived'

            angle_to_goal = math.atan2(dy, dx)
            yaw_error = angle_to_goal - self.robot_yaw
            yaw_error = math.atan2(math.sin(yaw_error), math.cos(yaw_error))

            dt = 1.0 / control_hz
            integral_ang += yaw_error * dt
            integral_ang = np.clip(integral_ang, -1.0, 1.0)
            derivative_ang = (yaw_error - prev_yaw_error) / dt if prev_yaw_error is not None else 0.0
            prev_yaw_error = yaw_error

            ang_cmd = kp_ang * yaw_error + ki_ang * integral_ang + kd_ang * derivative_ang
            ang_cmd = np.clip(ang_cmd, -max_angular, max_angular)

            abs_yaw_err = abs(yaw_error)
            if abs_yaw_err < 0.15:
                lin_factor = min(1.0, dist / 0.5)
                lin_cmd = kp_lin * lin_factor * min(dist, 1.0)
            elif abs_yaw_err < 0.5:
                lin_cmd = kp_lin * 0.3 * (1.0 - abs_yaw_err / 0.5)
            else:
                lin_cmd = 0.0

            lin_cmd = np.clip(lin_cmd, 0.0, max_linear)

            cmd = Twist()
            cmd.linear.x = float(lin_cmd)
            cmd.angular.z = float(ang_cmd)
            self.pub_cmd.publish(cmd)

            disp = np.linalg.norm(self.robot_pos_world - last_pos)
            if disp >= stuck_threshold:
                stuck_t_start = t_now
                last_pos = np.copy(self.robot_pos_world)
            elif t_now - stuck_t_start > stuck_time:
                rospy.logwarn("PID 检测到卡住，停止移动")
                self.pub_cmd.publish(Twist())
                return 'stuck'

            rate.sleep()
        return 'timeout'

    def move_robot_to_dwa(self, target_world, arrival_dist=0.15, control_hz=20,
                          timeout=15.0, stuck_threshold=0.04, stuck_time=4.0):
        """
        使用 DWA 局部规划器将 TurtleBot3 平滑行驶到目标点。
        Returns True if arrived, False if stuck/timeout.
        """
        global _interrupt_requested
        rate = rospy.Rate(control_hz)
        t_start = rospy.get_time()
        last_pos = np.copy(self.robot_pos_world)
        stuck_t_start = rospy.get_time()
        config = self.dwa_config
        map_center = (self.map_w // 2, self.map_h // 2)

        while not (_interrupt_requested or rospy.is_shutdown()):
            t_now = rospy.get_time()
            if t_now - t_start > timeout:
                rospy.logwarn(f"move_robot_to_dwa 超时 ({timeout}s)，停止")
                self.pub_cmd.publish(Twist())
                return 'timeout'
            if _interrupt_requested:
                self.pub_cmd.publish(Twist())
                return 'timeout'

            dx = target_world[0] - self.robot_pos_world[0]
            dy = target_world[1] - self.robot_pos_world[1]
            dist = math.hypot(dx, dy)

            if dist < arrival_dist:
                self.pub_cmd.publish(Twist())
                return 'arrived'

            x = np.array([
                self.robot_pos_world[0], self.robot_pos_world[1],
                self.robot_yaw,
                self.robot_vel_linear, self.robot_omega
            ])
            goal = np.array([target_world[0], target_world[1]])
            ob = belief_to_obstacles(self.robot_belief, self.resolution, map_center, sample_step=4)

            v, omega = dwa_control(x, goal, ob, config)

            cmd = Twist()
            cmd.linear.x = float(v)
            cmd.angular.z = float(omega)
            self.pub_cmd.publish(cmd)

            disp = np.linalg.norm(self.robot_pos_world - last_pos)
            if disp >= stuck_threshold:
                stuck_t_start = t_now
                last_pos = np.copy(self.robot_pos_world)
            elif t_now - stuck_t_start > stuck_time:
                rospy.logwarn("DWA 检测到卡住，停止移动")
                self.pub_cmd.publish(Twist())
                return 'stuck'

            rate.sleep()
        return 'timeout'

def _mark_obstacle_inflated(belief, cx, cy, map_w, map_h, inflation_radius_px=4):
    """
    将障碍物膨胀为圆盘区域，避免柱子等只记单点导致图节点穿过障碍、小车卡墙。
    cx, cy: 障碍中心像素 (col, row)
    inflation_radius_px: 膨胀半径（像素），~0.2m=4px 可覆盖柱子+机器人安全边距
    """
    r = inflation_radius_px
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                px, py = cx + dx, cy + dy
                if 0 <= px < map_w and 0 <= py < map_h:
                    belief[py, px] = 1


def bresenham(start, end):
    """
    Bresenham's Line Algorithm
    Produces a list of tuples from start and end
    """
    # Setup initial conditions
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
 
    # Determine how steep the line is
    is_steep = abs(dy) > abs(dx)
 
    # Rotate line
    if is_steep:
        x1, y1 = y1, x1
        x2, y2 = y2, x2
 
    # Swap start and end points if necessary and store swap state
    swapped = False
    if x1 > x2:
        x1, x2 = x2, x1
        y1, y2 = y2, y1
        swapped = True
 
    # Recalculate differentials
    dx = x2 - x1
    dy = y2 - y1
 
    # Calculate error
    error = int(dx / 2.0)
    ystep = 1 if y1 < y2 else -1
 
    # Iterate over bounding box generating points between start and end
    y = y1
    points = []
    for x in range(x1, x2 + 1):
        coord = (y, x) if is_steep else (x, y)
        points.append(coord)
        error -= abs(dy)
        if error < 0:
            y += ystep
            error += dx
 
    # Reverse the list if the coordinates were swapped
    if swapped:
        points.reverse()
    return points

if __name__ == '__main__':
    env = GazeboEnv()
    
    # 1. 先原地转圈扫描一下（让地图变白，否则没地方生成点）
    print("正在初始化扫描...")
    cmd = Twist()
    cmd.angular.z = 0.5
    t_end = rospy.get_time() + 5
    while rospy.get_time() < t_end:
        env.pub_cmd.publish(cmd)
        rospy.sleep(0.1)
    env.pub_cmd.publish(Twist()) # 停车
    
    # 2. 假装 RL 告诉我们要去前面某个点
    # 注意：这时候因为地图白了，step 里调用 update_graph 应该会生成很多点
    print("尝试执行一步 Step 并生成图...")
    
    # 假设往正前方移动一点点
    # 获取当前像素
    curr_px = env.world_to_pixel(env.robot_pos_world)
    # 目标设为当前位置
    env.step(curr_px)