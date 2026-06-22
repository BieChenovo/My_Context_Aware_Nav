from rl_navigation.paths import CHECKPOINTS_DIR, RUNS_DIR, GIFS_DIR

# ════════════════════════════════════════════════════════════════════
#  训练产物目录
#  - FOLDER_NAME：本次训练【保存】权重 / 日志 / gif 的子目录名。
#    每开一次新实验请改成一个新名字（如 run02、ours_lstm_icm 等），
#    避免覆盖已有权重。注意：作者预训练权重在 checkpoints/backup/，
#    只要 FOLDER_NAME != 'backup' 就不会被覆盖。
#  - LOAD_FOLDER_NAME：断点续训时【加载】权重的来源目录（仅 LOAD_MODEL=True 时使用），
#    与保存目录解耦，可从 backup 续训而把新权重存到 FOLDER_NAME。
# ════════════════════════════════════════════════════════════════════
FOLDER_NAME = 'run01'
LOAD_FOLDER_NAME = 'backup'
model_path = str(CHECKPOINTS_DIR / FOLDER_NAME)
load_model_path = str(CHECKPOINTS_DIR / LOAD_FOLDER_NAME)
train_path = str(RUNS_DIR / FOLDER_NAME)
gifs_path = str(GIFS_DIR / FOLDER_NAME)
REPLAY_SIZE = 10000 # the size of replay buffer
MINIMUM_BUFFER_SIZE = 2000  # the minimum size of replay buffer before training
BATCH_SIZE = 64 
INPUT_DIM = 7   # the dimension of policy network input
EMBEDDING_DIM = 128 # the dimension of embedding vector
NODE_PADDING_SIZE = 360  # the number of nodes will be padded to this value
NORMALIZE_UTILITY = False # do you want to normalize the utility of nodes
K_SIZE = 20  # the number of neighboring nodes
GRID_POINTS = 55  # 均匀撒点网格密度 (30=稀疏, 55=中等, 80=稠密)，狭窄通道需提高
# 2D 仿真安全走廊像素：点机器人验证设 0（与原版 CoRL 一致），避免贴墙节点被隔离。
# 机器人物理半径仅在 Gazebo 端处理（见 inference_config.SAFETY_MARGIN_PX + DWA）。
SIM_SAFETY_MARGIN_PX = 0
USE_GPU = False  # do you want to collect training data using GPUs
USE_GPU_GLOBAL = True  # do you want to train the network using GPUs
NUM_GPU = 0 # the number of GPUs you want to use
NUM_META_AGENT = 4 # the number of meta agents
LR = 1e-5   # learning rate
GAMMA = 1   # discount factor
DECAY_STEP = 256  # not use
SUMMARY_WINDOW = 50
LOAD_MODEL = False  # do you want to load the model trained before
SAVE_IMG_GAP = 500  # save image every SAVE_IMG_GAP episodes

# ============================================================
# 改造：LSTM 时序记忆
# ============================================================
USE_LSTM = True              # 是否启用 PolicyNet 的 LSTM 记忆（消融时设 False 退化为原版）
USE_LSTM_QNET = False        # Critic 默认无状态；如确实需要时序 Q 值可打开
LSTM_HIDDEN_DIM = None       # None 表示与 EMBEDDING_DIM 一致
LSTM_LAYERS = 1              # LSTM 层数

# ============================================================
# 改造：ICM 内在好奇心
# ============================================================
USE_ICM = True               # 是否启用 ICM
ICM_BETA = 0.2               # ICM 总损失中 forward loss 的权重: beta*Lf + (1-beta)*Li
ICM_ETA = 1.0                # 内在奖励放缩: r_i = eta * 0.5 * ||pred - next||^2
ICM_HIDDEN_DIM = 256         # ICM forward / inverse MLP 隐藏维度
ICM_LR = 1e-4                # ICM 独立优化器学习率
INTRINSIC_REWARD_SCALE = 1.0 # 内在奖励融合到 SAC reward 时的额外缩放（便于退火/消融）