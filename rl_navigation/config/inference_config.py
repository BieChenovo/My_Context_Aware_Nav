from rl_navigation.paths import (
    CHECKPOINTS_DIR, GIFS_DIR, TRAJECTORY_DIR, LENGTH_DIR,
)

FOLDER_NAME = 'backup'
model_path = str(CHECKPOINTS_DIR / FOLDER_NAME)
gifs_path = str(GIFS_DIR / FOLDER_NAME)
trajectory_path = str(TRAJECTORY_DIR)
length_path = str(LENGTH_DIR)
INPUT_DIM = 7
EMBEDDING_DIM = 128
K_SIZE = 20  # the number of neighbors
# 2D 仿真测试安全走廊像素：点机器人设 0，与训练端 train_config.SIM_SAFETY_MARGIN_PX 保持一致。
# 注意：这与下方 Gazebo 专用的 SAFETY_MARGIN_PX(=3) 是两个不同的量，不要混用。
SIM_SAFETY_MARGIN_PX = 0

# ═══════════════════════════════════════════════════════════════
#  LSTM 时序记忆（必须与训练时 parameter.py 中的设置保持一致）
#  注意：USE_LSTM=True 时若加载老 checkpoint（不含 graph_lstm.*）
#  会用随机初始化 LSTM，等价于无时序记忆；建议训练好新权重后再开启。
# ═══════════════════════════════════════════════════════════════
USE_LSTM = True               # 是否启用 PolicyNet 的 LSTM
LSTM_HIDDEN_DIM = None        # None 表示与 EMBEDDING_DIM 一致
LSTM_LAYERS = 1
CHECKPOINT_STRICT_LOAD = False  # 加载 checkpoint 时是否严格匹配 keys
                                # False：兼容老权重（缺 LSTM 子模块时只警告不报错）
USE_GPU = False  # do you want to use GPUS?
NUM_GPU = 0 # the number of GPUs
NUM_META_AGENT = 1  # the number of processes
NUM_TEST = 100
NUM_RUN = 1
SAVE_GIFS = True  # do you want to save GIFs
SAVE_TRAJECTORY = True  # do you want to save per-step metrics
SAVE_LENGTH = True  # do you want to save per-episode metrics

# ═══════════════════════════════════════════════════════════════
#  机器人物理参数（更换机器人只需修改此区域）
# ═══════════════════════════════════════════════════════════════
ROBOT_RADIUS = 0.12           # 机器人半径 [m]（TurtleBot3 Burger ≈ 0.12m）
ROBOT_MAX_SPEED = 0.22        # 最大线速度 [m/s]
ROBOT_MIN_SPEED = 0.0         # 最小线速度 [m/s]
ROBOT_MAX_YAW_RATE = 2.84     # 最大角速度 [rad/s]
ROBOT_MAX_ACCEL = 0.2         # 最大线加速度 [m/s²]
ROBOT_MAX_DYAW = 1.5          # 最大角加速度 [rad/s²]

# ═══════════════════════════════════════════════════════════════
#  传感器参数
# ═══════════════════════════════════════════════════════════════
SENSOR_MAX_RANGE = 3.5        # 雷达最大有效视距 [m]（TurtleBot3 LDS-01 ≈ 3.5m）
SENSOR_RANGE_PX = 80          # 传感器视距对应的像素数

# ═══════════════════════════════════════════════════════════════
#  地图 / 环境参数
# ═══════════════════════════════════════════════════════════════
MAP_SIZE = (400, 400)         # 栅格地图尺寸 [H, W] (像素)
MAP_RESOLUTION = 0.05         # 地图分辨率 [m/px]

# ═══════════════════════════════════════════════════════════════
#  DWA 规划器参数
# ═══════════════════════════════════════════════════════════════
DWA_V_RESOLUTION = 0.02       # 线速度采样步长 [m/s]
DWA_YAW_RESOLUTION = 0.1      # 角速度采样步长 [rad/s]
DWA_DT = 0.1                  # 仿真步长 [s]
DWA_PREDICT_TIME = 1.5        # 轨迹预测时长 [s]
DWA_GOAL_COST_GAIN = 2.5      # 目标代价权重
DWA_SPEED_COST_GAIN = 0.2     # 速度代价权重
DWA_OBSTACLE_COST_GAIN = 0.1  # 障碍代价权重

# ═══════════════════════════════════════════════════════════════
#  Gazebo 专用参数
# ═══════════════════════════════════════════════════════════════
GAZEBO_TARGET_POSITION = (2.0, 0.5)
GAZEBO_OBSTACLE_INFLATION_PX = 2
USE_DWA = True
GRID_POINTS = 55
SAFETY_MARGIN_PX = 3          # 安全间距 [px]，≈ ROBOT_RADIUS(0.12m) / MAP_RESOLUTION（0.05m/px） + 余量