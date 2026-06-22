from setuptools import setup, find_packages

setup(
    name="rl_navigation",
    version="0.1.0",
    description="基于图注意力 + 强化学习的无地图导航",
    packages=find_packages(include=["rl_navigation", "rl_navigation.*"]),
    python_requires=">=3.8",
)
