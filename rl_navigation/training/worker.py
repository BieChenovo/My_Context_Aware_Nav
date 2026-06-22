import copy
import os
import imageio
import numpy as np
import torch
from rl_navigation.env.sim_env import Env
from rl_navigation.config.train_config import *


# episode_buffer slot 约定（与 driver.py 训练循环对齐）：
#   0  node_inputs              5  edge_mask           10 next_edge_inputs        15 lstm_h_in
#   1  edge_inputs              6  action              11 next_current_index      16 lstm_c_in
#   2  current_index            7  reward              12 next_node_padding_mask  17 next_lstm_h_in
#   3  node_padding_mask        8  done                13 next_edge_padding_mask  18 next_lstm_c_in
#   4  edge_padding_mask        9  next_node_inputs    14 next_edge_mask
# 15-18 始终存在，关闭 LSTM 时填零张量以保持 buffer 形状对齐。
NUM_BUFFER_SLOTS = 19


class Worker:
    def __init__(self, meta_agent_id, policy_net, q_net, global_step, device='cuda',
                 greedy=False, save_image=True):
        self.device = device
        self.greedy = greedy
        self.metaAgentID = meta_agent_id
        self.global_step = global_step
        self.node_padding_size = NODE_PADDING_SIZE
        self.k_size = K_SIZE
        self.save_image = save_image

        self.env = Env(map_index=self.global_step, k_size=self.k_size, plot=save_image,
                       safety_margin_px=SIM_SAFETY_MARGIN_PX)
        self.local_policy_net = policy_net
        self.local_q_net = q_net

        # LSTM 时序记忆设置 ---------------------------------------------------
        self.use_lstm = USE_LSTM
        self.lstm_layers = LSTM_LAYERS
        self.lstm_hidden_dim = LSTM_HIDDEN_DIM if LSTM_HIDDEN_DIM is not None else EMBEDDING_DIM
        # batch-first hidden: (1, layers, hdim)；None 表示尚未传过 forward，按零张量看待
        self.lstm_hidden = None
        # --------------------------------------------------------------------

        self.current_node_index = 0
        self.travel_dist = 0
        self.robot_position = self.env.start_position

        self.episode_buffer = [[] for _ in range(NUM_BUFFER_SLOTS)]
        self.perf_metrics = dict()

    # ------------------------------------------------------------------
    # LSTM hidden state 工具
    # ------------------------------------------------------------------
    def _zero_hidden(self, batch_size=1):
        """batch-first 零 hidden: (B, layers, hdim)."""
        h = torch.zeros(batch_size, self.lstm_layers, self.lstm_hidden_dim,
                        device=self.device)
        c = torch.zeros(batch_size, self.lstm_layers, self.lstm_hidden_dim,
                        device=self.device)
        return h, c

    def _resolve_hidden_in(self):
        """获取本步即将喂给 policy 的 hidden（batch-first, B=1）。"""
        if not self.use_lstm:
            return None
        if self.lstm_hidden is None:
            return self._zero_hidden(batch_size=1)
        return self.lstm_hidden

    # ------------------------------------------------------------------
    # 观测构造（与旧版完全一致，未做改动）
    # ------------------------------------------------------------------
    def get_observations(self):
        # get observations
        node_coords = copy.deepcopy(self.env.node_coords)
        graph = copy.deepcopy(self.env.graph)
        node_utility = copy.deepcopy(self.env.node_utility)
        indicator = copy.deepcopy(self.env.indicator)
        direction_vector = copy.deepcopy(self.env.direction_vector)
        # normalize observations
        node_coords = node_coords / 640
        node_utility = node_utility / 50
        n_nodes = node_coords.shape[0]
        node_utility_inputs = node_utility.reshape(n_nodes, 1)
        direction_nums = direction_vector.shape[0]
        direction_vector_inputs = direction_vector.reshape(direction_nums, 3)
        direction_vector_inputs[:, 2] /= 80
        node_inputs = np.concatenate(
            (node_coords, node_utility_inputs, indicator, direction_vector_inputs), axis=1)
        node_inputs = torch.FloatTensor(node_inputs).unsqueeze(0).to(self.device)
        assert node_coords.shape[0] < self.node_padding_size
        padding = torch.nn.ZeroPad2d((0, 0, 0, self.node_padding_size - node_coords.shape[0]))
        node_inputs = padding(node_inputs)
        # calculate a mask to padded nodes
        node_padding_mask = torch.zeros((1, 1, node_coords.shape[0]), dtype=torch.int64).to(self.device)
        node_padding = torch.ones((1, 1, self.node_padding_size - node_coords.shape[0]),
                                  dtype=torch.int64).to(self.device)
        node_padding_mask = torch.cat((node_padding_mask, node_padding), dim=-1)
        # get the node index of the current robot position
        current_node_index = self.env.find_index_from_coords(self.robot_position)
        current_index = torch.tensor([current_node_index]).unsqueeze(0).unsqueeze(0).to(self.device)
        # prepare the adjacent list as padded edge inputs and the adjacent matrix as the edge mask
        graph = list(graph.values())
        edge_inputs = []
        for node in graph:
            node_edges = list(map(int, node))
            edge_inputs.append(node_edges)

        adjacent_matrix = self.calculate_edge_mask(edge_inputs)
        edge_mask = torch.from_numpy(adjacent_matrix).float().unsqueeze(0).to(self.device)
        assert len(edge_inputs) < self.node_padding_size
        padding = torch.nn.ConstantPad2d(
            (0, self.node_padding_size - len(edge_inputs), 0, self.node_padding_size - len(edge_inputs)), 1)
        edge_mask = padding(edge_mask)
        edge = edge_inputs[current_index]
        while len(edge) < self.k_size:
            edge.append(0)
        edge_inputs = torch.tensor(edge).unsqueeze(0).unsqueeze(0).to(self.device)
        # calculate a mask for the padded edges (denoted by 0)
        edge_padding_mask = torch.zeros((1, 1, K_SIZE), dtype=torch.int64).to(self.device)
        one = torch.ones_like(edge_padding_mask, dtype=torch.int64).to(self.device)
        edge_padding_mask = torch.where(edge_inputs == 0, one, edge_padding_mask)

        observations = node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        return observations

    # ------------------------------------------------------------------
    # 决策：policy 一次前向；返回本步用的 hidden_in 与输出的 new_hidden
    # ------------------------------------------------------------------
    def select_node(self, observations):
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask = observations

        hidden_in = self._resolve_hidden_in()  # batch-first (1, L, H) 或 None

        with torch.no_grad():
            if self.use_lstm:
                logp_list, new_hidden = self.local_policy_net(
                    node_inputs, edge_inputs, current_index,
                    node_padding_mask, edge_padding_mask, edge_mask,
                    lstm_hidden=hidden_in, return_hidden=True)
            else:
                logp_list = self.local_policy_net(
                    node_inputs, edge_inputs, current_index,
                    node_padding_mask, edge_padding_mask, edge_mask)
                new_hidden = None

        if self.greedy:
            action_index = torch.argmax(logp_list, dim=1).long()
        else:
            action_index = torch.multinomial(logp_list.exp(), 1).long().squeeze(1)
        next_node_index = edge_inputs[0, 0, action_index.item()]
        next_position = self.env.node_coords[next_node_index]

        # 更新 worker 内部状态：下次 select_node 时 hidden_in 就是 new_hidden
        if self.use_lstm and new_hidden is not None:
            self.lstm_hidden = (new_hidden[0].detach(), new_hidden[1].detach())

        return next_position, action_index, hidden_in, new_hidden

    # ------------------------------------------------------------------
    # episode_buffer 写入
    # ------------------------------------------------------------------
    def save_observations(self, observations):
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask = observations
        self.episode_buffer[0] += copy.deepcopy(node_inputs)
        self.episode_buffer[1] += copy.deepcopy(edge_inputs)
        self.episode_buffer[2] += copy.deepcopy(current_index)
        self.episode_buffer[3] += copy.deepcopy(node_padding_mask)
        self.episode_buffer[4] += copy.deepcopy(edge_padding_mask)
        self.episode_buffer[5] += copy.deepcopy(edge_mask)

    def save_action(self, action_index):
        self.episode_buffer[6] += action_index.unsqueeze(0).unsqueeze(0)

    def save_reward_done(self, reward, done):
        self.episode_buffer[7] += copy.deepcopy(torch.FloatTensor([[[reward]]]).to(self.device))
        self.episode_buffer[8] += copy.deepcopy(torch.tensor([[[(int(done))]]]).to(self.device))

    def save_next_observations(self, observations):
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask = observations
        self.episode_buffer[9] += copy.deepcopy(node_inputs)
        self.episode_buffer[10] += copy.deepcopy(edge_inputs)
        self.episode_buffer[11] += copy.deepcopy(current_index)
        self.episode_buffer[12] += copy.deepcopy(node_padding_mask)
        self.episode_buffer[13] += copy.deepcopy(edge_padding_mask)
        self.episode_buffer[14] += copy.deepcopy(edge_mask)

    def _save_hidden(self, slot_h: int, slot_c: int, hidden):
        """把 batch-first hidden (1, L, H) 拆成 (L, H) 存入 buffer。
        None 时填零，保证 buffer 结构对齐。"""
        if hidden is None or not self.use_lstm:
            h = torch.zeros(self.lstm_layers, self.lstm_hidden_dim, device=self.device)
            c = torch.zeros(self.lstm_layers, self.lstm_hidden_dim, device=self.device)
        else:
            h = hidden[0].squeeze(0).detach()
            c = hidden[1].squeeze(0).detach()
        self.episode_buffer[slot_h].append(h)
        self.episode_buffer[slot_c].append(c)

    def save_lstm_hidden_in(self, hidden_in):
        self._save_hidden(15, 16, hidden_in)

    def save_lstm_next_hidden_in(self, next_hidden_in):
        self._save_hidden(17, 18, next_hidden_in)

    # ------------------------------------------------------------------
    # Episode 主循环
    # ------------------------------------------------------------------
    def run_episode(self, curr_episode):
        done = False
        # 每个 episode 重置 LSTM 记忆
        self.lstm_hidden = None

        observations = self.get_observations()
        for i in range(128):
            self.save_observations(observations)

            next_position, action_index, hidden_in, new_hidden = self.select_node(observations)

            self.save_action(action_index)
            self.save_lstm_hidden_in(hidden_in)

            reward, done, self.robot_position, self.travel_dist = self.env.step(
                self.robot_position, next_position, self.travel_dist)
            self.save_reward_done(reward, done)

            observations = self.get_observations()
            self.save_next_observations(observations)
            # new_hidden 即下一步 policy 将使用的 hidden_in
            self.save_lstm_next_hidden_in(new_hidden)

            if self.save_image:
                if not os.path.exists(gifs_path):
                    os.makedirs(gifs_path)
                self.env.plot_env(self.global_step, gifs_path, i, self.travel_dist)
            if done:
                break

        self.perf_metrics['travel_dist'] = self.travel_dist
        self.perf_metrics['explored_rate'] = self.env.explored_rate
        self.perf_metrics['success_rate'] = done
        if self.save_image:
            path = gifs_path
            self.make_gif(path, curr_episode)

    def work(self, currEpisode):
        self.run_episode(currEpisode)

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def calculate_edge_mask(self, edge_inputs):
        size = len(edge_inputs)
        bias_matrix = np.ones((size, size))
        for i in range(size):
            for j in range(size):
                if j in edge_inputs[i]:
                    bias_matrix[i][j] = 0
        return bias_matrix

    def make_gif(self, path, n):
        with imageio.get_writer(
                '{}/{}_explored_rate_{:.4g}.gif'.format(path, n, self.env.explored_rate),
                mode='I', duration=0.5) as writer:
            for frame in self.env.frame_files:
                image = imageio.imread(frame)
                writer.append_data(image)
        print('gif complete\n')
        for filename in self.env.frame_files[:-1]:
            os.remove(filename)
