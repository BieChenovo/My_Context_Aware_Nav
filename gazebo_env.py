#!/usr/bin/env python3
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

from graph_generator import Graph_generator
from node import Node

class GazeboEnv:
    def __init__(self, map_size=(400, 400), resolution=0.05, sensor_range_px=80):
        # 初始化 ROS
        rospy.init_node('rl_gazebo_bridge', anonymous=True)
        
        # 核心参数
        self.resolution = resolution # 1像素 = 0.05米
        self.map_h, self.map_w = map_size
        self.sensor_range_px = sensor_range_px
        
        # 初始化 robot_belief (全灰地图: 127)，这是一个 400x400 的数组，用来存机器人看到的地图
        self.robot_belief = np.ones((self.map_h, self.map_w)) * 127
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        
        # 机器人状态
        self.robot_pos_world = np.array([0.0, 0.0]) # 世界坐标 (米)
        self.robot_yaw = 0.0
        self.target_position = np.array([5.0, 5.0]) # 假设目标在 (5m, 5m)
        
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
            plot=False
        )
        self.graph_generator.generate_graph(
            start_px, 
            self.robot_belief, # 假装 ground_truth 也是当前的 belief
            self.robot_belief, 
            self.frontiers
        )

        # ROS 接口
        self.pub_cmd = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.sub_odom = rospy.Subscriber('/odom', Odometry, self.odom_cb)
        self.sub_scan = rospy.Subscriber('/scan', LaserScan, self.scan_cb)
        
        print("Gazebo 环境初始化完成！")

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

    def odom_cb(self, msg):
        # 更新机器人位置
        self.robot_pos_world[0] = msg.pose.pose.position.x
        self.robot_pos_world[1] = msg.pose.pose.position.y
        
        # 更新朝向
        orientation = msg.pose.pose.orientation
        (_, _, yaw) = euler_from_quaternion([orientation.x, orientation.y, orientation.z, orientation.w])
        self.robot_yaw = yaw

    def scan_cb(self, msg):
        # 1. 获取机器人当前的像素位置
        robot_px = self.world_to_pixel(self.robot_pos_world)
        rx, ry = robot_px[0], robot_px[1]
        
        # 2. 遍历雷达的每一束光
        # Gazebo 的雷达默认可能是 360 个点或者更多
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment
        
        # 为了性能，我们不必处理每一束光，可以跳着处理 (比如每隔3个处理一个)
        for i in range(0, len(msg.ranges), 3): 
            dist = msg.ranges[i]
            
            # 过滤无效数据 (inf 代表无穷远，或者太近)
            if dist == float('inf') or dist > 10.0:
                dist = 10.0 # 限制最大视距
            elif dist < 0.1:
                continue

            # 3. 计算障碍物的世界坐标
            # 这里的角度 = 机器人当前朝向 + 激光束的角度
            theta = self.robot_yaw + angle_min + i * angle_increment
            
            ox = self.robot_pos_world[0] + dist * math.cos(theta)
            oy = self.robot_pos_world[1] + dist * math.sin(theta)
            
            # 4. 转换成像素坐标
            obstacle_px = self.world_to_pixel(np.array([ox, oy]))
            ox_px, oy_px = obstacle_px[0], obstacle_px[1]
            
            # 5. 边界检查 (防止数组越界报错)
            if not (0 <= ox_px < self.map_w and 0 <= oy_px < self.map_h):
                continue
            if not (0 <= rx < self.map_w and 0 <= ry < self.map_h):
                continue

            # 6. 使用 Bresenham 算法画线
            # 从机器人位置(rx, ry) 到 障碍物位置(ox_px, oy_px)
            line_points = bresenham((rx, ry), (ox_px, oy_px))
            
            for pt in line_points:
                # 这一路上的点都是空气 (Free Space) -> 设为 255 (白)
                if 0 <= pt[0] < self.map_w and 0 <= pt[1] < self.map_h:
                    self.robot_belief[pt[1], pt[0]] = 255
            
            # 7. 标出障碍物 (Obstacle) -> 设为 1 (黑)
            # 只有当距离确实小于最大量程时，才认为是墙
            if dist < 9.9:
                self.robot_belief[oy_px, ox_px] = 1 
        try:
            # 存到当前目录下，文件名固定，每次覆盖
            plt.imsave('debug_view.png', self.robot_belief, cmap='gray')
            # 打印一个 "+" 号表示地图更新了一次
            print("+", end="", flush=True) 
        except Exception as e:
            pass

    def step(self, next_node_px):
        """
        这是 RL 调用的主函数
        input: next_node_px (RL 想要去的下一个像素点)
        output: reward, done, current_pos_px, travel_dist
        """
        # 1. 把像素目标转成世界坐标，并开过去
        target_world = self.pixel_to_world(next_node_px)
        print(f"正在前往: {target_world} ...")
        self.move_robot_to(target_world)
    
        # 2. 到达后，获取当前的像素坐标
        current_px = self.world_to_pixel(self.robot_pos_world)
        
        # 3. 更新 Frontiers (探索边界)
        # 计算探索率（只是为了看进度）
        explored_rate = np.sum(self.robot_belief == 255) / (self.map_w * self.map_h)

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

        # 更新 old_belief 为下一次做准备
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        self.frontiers = frontiers

        # 5. [可视化] 把生成的节点画在图上！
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
            
            # 1. 绘制底图 (Robot Belief)
            plt.clf() # 清除旧图
            plt.imshow(self.robot_belief, cmap='gray', origin='upper')
            
            # 2. 绘制生成的节点 (Node Coords)
            if self.graph_generator.node_coords is not None:
                nodes = self.graph_generator.node_coords
                plt.scatter(nodes[:, 0], nodes[:, 1], c='red', s=5, label='Nodes')
            
            # 3. 绘制机器人位置
            robot_px = self.world_to_pixel(self.robot_pos_world)
            plt.scatter(robot_px[0], robot_px[1], c='blue', s=20, label='Robot')
            
            plt.legend()
            plt.savefig('debug_nodes.png')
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
    
    def move_robot_to(self, target_world):
        # 这是一个简单的 P 控制器，让机器人转弯并直走
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            dx = target_world[0] - self.robot_pos_world[0]
            dy = target_world[1] - self.robot_pos_world[1]
            dist = math.hypot(dx, dy)
            
            if dist < 0.2: # 到达阈值
                self.pub_cmd.publish(Twist()) # 停车
                break
                
            angle_to_goal = math.atan2(dy, dx)
            yaw_error = angle_to_goal - self.robot_yaw
            
            # 简单的控制逻辑
            cmd = Twist()
            cmd.angular.z = 1.0 * yaw_error # P 控制转向
            if abs(yaw_error) < 0.5:
                cmd.linear.x = 0.2 # 对准了再走
            else:
                cmd.linear.x = 0.0 # 没对准原地转
                
            self.pub_cmd.publish(cmd)
            rate.sleep()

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