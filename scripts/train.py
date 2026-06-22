#!/usr/bin/env python3
"""训练入口（SAC + 图注意力 + 可选 LSTM/ICM）。

用法（项目根目录）：
    python scripts/train.py
"""
import os
import sys

# 屏蔽 ray 2.1.0 内部 import pkg_resources 触发的 setuptools 弃用 UserWarning。
# 必须在 import ray 之前设置环境变量，raylet 子进程才会继承并生效。
os.environ.setdefault("PYTHONWARNINGS", "ignore:pkg_resources is deprecated as an API")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rl_navigation.training.driver import main

if __name__ == '__main__':
    main()
