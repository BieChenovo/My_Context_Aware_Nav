# Context-Aware Navigation (RL_Navigation)

基于上下文感知深度强化学习的未知环境自主导航。本仓库在原论文
<a href="https://openreview.net/pdf?id=kSXh83gWWy">Context-Aware Deep Reinforcement Learning for Autonomous Robotic Navigation in Unknown Area</a>
(CoRL 2023) 的开源代码基础上，重构了工程结构，并扩展了 LSTM 时序记忆、ICM 内在好奇心，以及 Gazebo / ROS 真机推理支持。

核心思路：智能体在随探索不断扩展的局部地图图结构上，用基于注意力的网络对多空间尺度的信念进行推理，形成上下文嵌入，再据此对“下一个要前往的路点”做出反应式决策，以最大化找到通往目标最短路径的概率。

<center class="half">
    <img src="docs/assets/model.png"/>
</center>

## Demos

<div style="text-align: center;">
   <img src="docs/assets/demo1.gif" width="370"/><img src="docs/assets/demo2.gif" width="370"/>
</div>

## 项目结构

```
RL_Navigation/
├── rl_navigation/               # 主包
│   ├── paths.py                 # 集中路径管理（所有目录均为基于项目根的绝对路径）
│   ├── config/                  # 配置
│   │   ├── train_config.py      #   训练参数（含权重保存/加载目录）
│   │   └── inference_config.py  #   推理/测试参数 + 机器人/传感器/DWA 参数
│   ├── env/                     # 环境层
│   │   ├── sim_env.py           #   2D 仿真环境
│   │   └── gazebo_env.py        #   Gazebo / ROS 真机环境
│   ├── graph/                   # 图构建层
│   │   ├── graph.py             #   图结构 + A*
│   │   ├── generator.py         #   局部信念图生成/更新
│   │   └── node.py              #   节点效用与方向向量
│   ├── network/                 # 神经网络
│   │   └── model.py             #   PolicyNet / QNet / ICM / GraphLSTM / Attention
│   ├── training/                # 训练管线
│   │   ├── driver.py            #   SAC 训练主循环（维护并更新全局网络）
│   │   ├── worker.py            #   与环境交互、采集 rollout
│   │   └── runner.py            #   Ray 分布式 worker 封装
│   ├── inference/               # 推理/测试
│   │   ├── test_driver.py       #   仿真测试入口逻辑
│   │   ├── sim_test_worker.py   #   2D 仿真推理 worker
│   │   └── gazebo_test_worker.py#   Gazebo 推理 worker
│   ├── control/                 # 底层控制
│   │   └── dwa_planner.py       #   DWA 局部规划器
│   └── utils/                   # 共享工具
│       └── sensor.py            #   LiDAR 传感器仿真
├── scripts/                     # 命令行入口
│   ├── train.py                 #   训练入口
│   ├── test_sim.py              #   2D 仿真测试入口
│   ├── test_gazebo.py           #   Gazebo 推理入口
│   └── visualizations/          #   论文图表生成脚本
├── data/DungeonMaps/            # 训练/测试地图
├── checkpoints/                 # 模型权重（backup = 作者预训练权重）
├── outputs/                     # 运行产物：runs(tensorboard)/gifs/figures/trajectory/length
└── docs/                        # 文档（DATA_FLOW / DEV_LOG / TODO_FIXES）+ 资源 + 论文
```

## 安装

推荐使用 conda 环境（已验证可运行的版本见 `requirements.txt`）：

```bash
conda create -n rl_nav python=3.10 -y
conda activate rl_nav
pip install -r requirements.txt
# 可选：以可编辑模式安装本包，则任意目录均可 import rl_navigation
pip install -e .
```

主要依赖：

* `python == 3.10`
* `torch == 1.12.0`
* `ray == 2.1.0`
* `scikit-image == 0.19.3`
* `scikit-learn == 1.2.0`
* `scipy == 1.9.3`
* `numpy == 1.25.2`
* `matplotlib == 3.6.2`

> Gazebo / ROS 真机推理额外依赖 `rospy`、`geometry_msgs`、`nav_msgs`、`sensor_msgs`、`tf`，
> 这些由 ROS 发行版提供，不通过 pip 安装。

## 使用

所有入口脚本均可从项目根目录直接运行，无需 `pip install`（脚本内部会把项目根加入 `sys.path`）。

### 训练

1. 在 `rl_navigation/config/train_config.py` 中设置训练参数。
   - **`FOLDER_NAME`**：本次训练保存权重/日志/gif 的子目录名。每开一个新实验请改成新名字
     （如 `run02`、`ours_lstm_icm`），训练产物会写入 `checkpoints/<FOLDER_NAME>/`、
     `outputs/runs/<FOLDER_NAME>/`、`outputs/gifs/<FOLDER_NAME>/`。
   - 作者预训练权重位于 `checkpoints/backup/`。只要 `FOLDER_NAME != 'backup'` 就不会被覆盖；
     此外 `driver.py` 内置防覆盖护栏：若目标目录已存在 `checkpoint.pth` 且未开启续训会直接报错。
2. 运行：

```bash
python scripts/train.py
```

#### 断点续训

在 `train_config.py` 中设 `LOAD_MODEL = True`，并用 `LOAD_FOLDER_NAME` 指定加载来源目录
（默认为 `backup`）。加载来源与保存目录（`FOLDER_NAME`）相互独立，因此可以从 `backup`
续训，同时把新权重保存到一个全新的 `FOLDER_NAME`。

### 仿真评估

1. 在 `rl_navigation/config/inference_config.py` 中设置测试参数（`FOLDER_NAME` 指定加载哪个权重目录，默认 `backup`）。
2. 运行：

```bash
python scripts/test_sim.py
```

### Gazebo / 真机推理

1. 启动 Gazebo 仿真或连接真实机器人（TurtleBot3），并 source 对应 ROS 环境。
2. 在 `inference_config.py` 中按需调整机器人/传感器/DWA/目标点参数。
3. 运行：

```bash
python scripts/test_gazebo.py
```

### 可视化

```bash
python scripts/visualizations/generate_fig42.py     # 需要 checkpoints/backup/checkpoint.pth
python scripts/visualizations/simulate_fig42.py      # 纯模拟，不依赖训练权重
python scripts/visualizations/generate_comparison_chart.py
```

输出统一保存到 `outputs/figures/`。

## Citation

If you find our work helpful or enlightening, feel free to cite the original paper:

```
@inproceedings{liang2023context,
  title={Context-Aware Deep Reinforcement Learning for Autonomous Robotic Navigation in Unknown Area},
  author={Liang, Jingsong and Wang, Zhichen and Cao, Yuhong and Chiun, Jimmy and Zhang, Mengqi and Sartoretti, Guillaume Adrien},
  booktitle={Conference on Robot Learning},
  pages={1425--1436},
  year={2023},
  organization={PMLR}
}
```

## Authors

[Jingsong Liang](https://github.com/JingsongLiang),
[Zhichen Wang](),
[Yuhong Cao](https://github.com/caoyuhong001),
[Jimmy Chiun](),
[Mengqi Zhang](),
[Guillaume Sartoretti](https://github.com/gsartoretti)
