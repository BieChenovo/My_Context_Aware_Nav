"""集中管理项目所有目录路径。

所有路径均基于项目根目录解析为绝对路径，避免依赖当前工作目录（cwd）。
配置文件与各模块统一从这里 import，目录结构如有调整只需改动本文件。
"""
from pathlib import Path

# rl_navigation/paths.py -> rl_navigation/ -> 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 数据
DATA_DIR = PROJECT_ROOT / "data"
DUNGEON_MAPS_DIR = DATA_DIR / "DungeonMaps" / "pp"

# 模型权重
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# 输出（运行产物）
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"          # tensorboard 日志
GIFS_DIR = OUTPUTS_DIR / "gifs"          # 训练 / 推理可视化 gif
TRAJECTORY_DIR = OUTPUTS_DIR / "trajectory"
LENGTH_DIR = OUTPUTS_DIR / "length"
FIGURES_DIR = OUTPUTS_DIR / "figures"    # 论文图

# 文档
DOCS_DIR = PROJECT_ROOT / "docs"


def ensure_dir(path) -> Path:
    """确保目录存在并返回 Path。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
