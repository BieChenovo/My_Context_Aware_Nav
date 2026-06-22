#!/usr/bin/env python3
"""Gazebo / ROS 真机推理入口。

用法（项目根目录，需已 source ROS 环境）：
    python scripts/test_gazebo.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rl_navigation.inference.gazebo_test_worker import main

if __name__ == '__main__':
    main()
