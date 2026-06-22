#!/usr/bin/env python3
"""2D 仿真测试入口。

用法（项目根目录）：
    python scripts/test_sim.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import ray

from rl_navigation.config.inference_config import NUM_RUN
from rl_navigation.inference.test_driver import run_test

if __name__ == '__main__':
    ray.init()
    for _ in range(NUM_RUN):
        run_test()
