import os
import random

import numpy as np
import ray
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from rl_navigation.network.model import PolicyNet, QNet, IntrinsicCuriosityModule
from rl_navigation.training.runner import RLRunner
from rl_navigation.config.train_config import *

ray.init()
print("Welcome to Reactive Autonomous Navigation!")

# 防覆盖护栏：未开启续训(LOAD_MODEL=False)时，若保存目录已存在 checkpoint，
# 说明该 FOLDER_NAME 下已有训练好的权重，直接报错提示改名，避免误覆盖。
_existing_ckpt = os.path.join(model_path, 'checkpoint.pth')
if not LOAD_MODEL and os.path.exists(_existing_ckpt):
    raise FileExistsError(
        f"目标目录已存在权重: {_existing_ckpt}\n"
        f"为避免覆盖，请在 train_config.py 中把 FOLDER_NAME 改成一个新名字"
        f"（当前为 '{FOLDER_NAME}'）；若要在该权重基础上续训，请设 LOAD_MODEL=True。"
    )

writer = SummaryWriter(train_path)
if not os.path.exists(model_path):
    os.makedirs(model_path)
if not os.path.exists(gifs_path):
    os.makedirs(gifs_path)


# episode_buffer slot 数量（worker.py 与 driver.py 必须保持一致）
NUM_BUFFER_SLOTS = 19


def writeToTensorBoard(writer, tensorboardData, curr_episode):
    tensorboardData = np.array(tensorboardData)
    tensorboardData = list(np.nanmean(tensorboardData, axis=0))
    (reward, value, policyLoss, qValueLoss, entropy, policyGradNorm,
     qValueGradNorm, log_alpha, alphaLoss,
     icmForwardLoss, icmInverseLoss, intrinsicReward,
     travel_dist, success_rate, explored_rate) = tensorboardData

    writer.add_scalar('Losses/Value', value, curr_episode)
    writer.add_scalar('Losses/Policy Loss', policyLoss, curr_episode)
    writer.add_scalar('Losses/Alpha Loss', alphaLoss, curr_episode)
    writer.add_scalar('Losses/Q Value Loss', qValueLoss, curr_episode)
    writer.add_scalar('Losses/Entropy', entropy, curr_episode)
    writer.add_scalar('Losses/Policy Grad Norm', policyGradNorm, curr_episode)
    writer.add_scalar('Losses/Q Value Grad Norm', qValueGradNorm, curr_episode)
    writer.add_scalar('Losses/Log Alpha', log_alpha, curr_episode)
    writer.add_scalar('Losses/ICM Forward', icmForwardLoss, curr_episode)
    writer.add_scalar('Losses/ICM Inverse', icmInverseLoss, curr_episode)
    writer.add_scalar('Perf/Intrinsic Reward', intrinsicReward, curr_episode)
    writer.add_scalar('Perf/Reward', reward, curr_episode)
    writer.add_scalar('Perf/Travel Distance', travel_dist, curr_episode)
    writer.add_scalar('Perf/Explored Rate', explored_rate, curr_episode)
    writer.add_scalar('Perf/Success Rate', success_rate, curr_episode)


# ----------------------------------------------------------------------
# Hidden state 工具
# ----------------------------------------------------------------------
def _stack_lstm_hidden(slot_h_list, slot_c_list, device):
    """把 buffer 中 (L, H) 形状的 hidden 列表 stack 成 batch-first (B, L, H)。"""
    h = torch.stack(slot_h_list).to(device)
    c = torch.stack(slot_c_list).to(device)
    return h, c


def _action_indices_from_batch(action_batch):
    """action_batch shape (B, 1, 1) -> (B,) long."""
    return action_batch.view(-1).long()


def main():
    device = torch.device('cuda') if USE_GPU_GLOBAL else torch.device('cpu')
    local_device = torch.device('cuda') if USE_GPU else torch.device('cpu')

    # ------------------------------------------------------------------
    # 网络构建
    # ------------------------------------------------------------------
    policy_kwargs = dict(use_lstm=USE_LSTM,
                         lstm_hidden_dim=LSTM_HIDDEN_DIM,
                         lstm_layers=LSTM_LAYERS)
    qnet_kwargs = dict(use_lstm=USE_LSTM_QNET,
                       lstm_hidden_dim=LSTM_HIDDEN_DIM,
                       lstm_layers=LSTM_LAYERS)

    global_policy_net = PolicyNet(INPUT_DIM, EMBEDDING_DIM, **policy_kwargs).to(device)
    global_q_net1 = QNet(INPUT_DIM, EMBEDDING_DIM, **qnet_kwargs).to(device)
    global_q_net2 = QNet(INPUT_DIM, EMBEDDING_DIM, **qnet_kwargs).to(device)
    log_alpha = torch.FloatTensor([-2]).to(device)
    log_alpha.requires_grad = True

    global_target_q_net1 = QNet(INPUT_DIM, EMBEDDING_DIM, **qnet_kwargs).to(device)
    global_target_q_net2 = QNet(INPUT_DIM, EMBEDDING_DIM, **qnet_kwargs).to(device)

    global_icm = None
    if USE_ICM:
        global_icm = IntrinsicCuriosityModule(
            state_dim=EMBEDDING_DIM,
            action_dim=K_SIZE,
            hidden_dim=ICM_HIDDEN_DIM,
            beta=ICM_BETA,
            eta=ICM_ETA,
        ).to(device)

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    global_policy_optimizer = optim.Adam(global_policy_net.parameters(), lr=LR)
    global_q_net1_optimizer = optim.Adam(global_q_net1.parameters(), lr=2e-5)
    global_q_net2_optimizer = optim.Adam(global_q_net2.parameters(), lr=2e-5)
    log_alpha_optimizer = optim.Adam([log_alpha], lr=1e-4)

    policy_lr_decay = optim.lr_scheduler.StepLR(global_policy_optimizer, step_size=DECAY_STEP, gamma=0.96)
    q_net1_lr_decay = optim.lr_scheduler.StepLR(global_q_net1_optimizer, step_size=DECAY_STEP, gamma=0.96)
    q_net2_lr_decay = optim.lr_scheduler.StepLR(global_q_net2_optimizer, step_size=DECAY_STEP, gamma=0.96)
    log_alpha_lr_decay = optim.lr_scheduler.StepLR(log_alpha_optimizer, step_size=DECAY_STEP, gamma=0.96)

    icm_optimizer = None
    if USE_ICM:
        icm_optimizer = optim.Adam(global_icm.parameters(), lr=ICM_LR)

    entropy_target = 0.01 * (-np.log(1 / K_SIZE))
    curr_episode = 0
    target_q_update_counter = 1

    # ------------------------------------------------------------------
    # 断点恢复
    # ------------------------------------------------------------------
    if LOAD_MODEL:
        print(f'Loading Model from {load_model_path} ...')
        checkpoint = torch.load(load_model_path + '/checkpoint.pth')
        global_policy_net.load_state_dict(checkpoint['policy_model'])
        global_q_net1.load_state_dict(checkpoint['q_net1_model'])
        global_q_net2.load_state_dict(checkpoint['q_net2_model'])
        global_policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        global_q_net1_optimizer.load_state_dict(checkpoint['q_net1_optimizer'])
        global_q_net2_optimizer.load_state_dict(checkpoint['q_net2_optimizer'])
        log_alpha_optimizer.load_state_dict(checkpoint['log_alpha_optimizer'])
        policy_lr_decay.load_state_dict(checkpoint['policy_lr_decay'])
        q_net1_lr_decay.load_state_dict(checkpoint['q_net1_lr_decay'])
        q_net2_lr_decay.load_state_dict(checkpoint['q_net2_lr_decay'])
        log_alpha_lr_decay.load_state_dict(checkpoint['log_alpha_lr_decay'])
        curr_episode = checkpoint['episode']

        if USE_ICM and 'icm_model' in checkpoint:
            global_icm.load_state_dict(checkpoint['icm_model'])
            icm_optimizer.load_state_dict(checkpoint['icm_optimizer'])

        print("curr_episode set to ", curr_episode)
        print(log_alpha)
        print(global_policy_optimizer.state_dict()['param_groups'][0]['lr'])

    global_target_q_net1.load_state_dict(global_q_net1.state_dict())
    global_target_q_net2.load_state_dict(global_q_net2.state_dict())
    global_target_q_net1.eval()
    global_target_q_net2.eval()

    # ------------------------------------------------------------------
    # 启动 Ray 工人
    # ------------------------------------------------------------------
    meta_agents = [RLRunner.remote(i) for i in range(NUM_META_AGENT)]

    weights_set = []
    if device != local_device:
        policy_weights = global_policy_net.to(local_device).state_dict()
        q_net1_weights = global_q_net1.to(local_device).state_dict()
        global_policy_net.to(device)
        global_q_net1.to(device)
    else:
        policy_weights = global_policy_net.to(local_device).state_dict()
        q_net1_weights = global_q_net1.to(local_device).state_dict()
    weights_set.append(policy_weights)
    weights_set.append(q_net1_weights)

    dp_policy = nn.DataParallel(global_policy_net)
    dp_q_net1 = nn.DataParallel(global_q_net1)
    dp_q_net2 = nn.DataParallel(global_q_net2)
    dp_target_q_net1 = nn.DataParallel(global_target_q_net1)
    dp_target_q_net2 = nn.DataParallel(global_target_q_net2)

    job_list = []
    for i, meta_agent in enumerate(meta_agents):
        curr_episode += 1
        job_list.append(meta_agent.job.remote(weights_set, curr_episode))

    metric_name = ['travel_dist', 'success_rate', 'explored_rate']
    training_data = []
    perf_metrics = {n: [] for n in metric_name}

    experience_buffer = [[] for _ in range(NUM_BUFFER_SLOTS)]

    # ==================================================================
    # 主训练循环
    # ==================================================================
    try:
        while True:
            done_id, job_list = ray.wait(job_list)
            done_jobs = ray.get(done_id)

            for job in done_jobs:
                job_results, metrics, info = job
                for i in range(len(experience_buffer)):
                    experience_buffer[i] += job_results[i]
                for n in metric_name:
                    perf_metrics[n].append(metrics[n])

            curr_episode += 1
            job_list.append(meta_agents[info['id']].job.remote(weights_set, curr_episode))

            if curr_episode % 1 == 0 and len(experience_buffer[0]) >= MINIMUM_BUFFER_SIZE:
                print("training")

                if len(experience_buffer[0]) >= REPLAY_SIZE:
                    for i in range(len(experience_buffer)):
                        experience_buffer[i] = experience_buffer[i][-REPLAY_SIZE:]

                indices = range(len(experience_buffer[0]))

                for j in range(8):
                    sample_indices = random.sample(indices, BATCH_SIZE)
                    rollouts = [[experience_buffer[i][idx] for idx in sample_indices]
                                for i in range(len(experience_buffer))]

                    # ----- 主观测 -----
                    node_inputs_batch = torch.stack(rollouts[0]).to(device)
                    edge_inputs_batch = torch.stack(rollouts[1]).to(device)
                    current_inputs_batch = torch.stack(rollouts[2]).to(device)
                    node_padding_mask_batch = torch.stack(rollouts[3]).to(device)
                    edge_padding_mask_batch = torch.stack(rollouts[4]).to(device)
                    edge_mask_batch = torch.stack(rollouts[5]).to(device)
                    action_batch = torch.stack(rollouts[6]).to(device)
                    reward_batch = torch.stack(rollouts[7]).to(device)
                    done_batch = torch.stack(rollouts[8]).to(device)
                    next_node_inputs_batch = torch.stack(rollouts[9]).to(device)
                    next_edge_inputs_batch = torch.stack(rollouts[10]).to(device)
                    next_current_inputs_batch = torch.stack(rollouts[11]).to(device)
                    next_node_padding_mask_batch = torch.stack(rollouts[12]).to(device)
                    next_edge_padding_mask_batch = torch.stack(rollouts[13]).to(device)
                    next_edge_mask_batch = torch.stack(rollouts[14]).to(device)

                    # ----- LSTM stored hidden states (R2D2 风格) -----
                    if USE_LSTM:
                        lstm_hidden_in = _stack_lstm_hidden(rollouts[15], rollouts[16], device)
                        lstm_next_hidden_in = _stack_lstm_hidden(rollouts[17], rollouts[18], device)
                    else:
                        lstm_hidden_in = None
                        lstm_next_hidden_in = None

                    # ----- ICM: intrinsic reward 注入 -----
                    icm_forward_loss_val = 0.0
                    icm_inverse_loss_val = 0.0
                    intrinsic_reward_mean = 0.0
                    if USE_ICM:
                        state = global_policy_net.extract_graph_state(
                            node_inputs_batch, node_padding_mask_batch, edge_mask_batch)
                        next_state = global_policy_net.extract_graph_state(
                            next_node_inputs_batch, next_node_padding_mask_batch, next_edge_mask_batch)
                        action_idx = _action_indices_from_batch(action_batch)

                        icm_out = global_icm(state, next_state, action_idx)
                        icm_optimizer.zero_grad()
                        icm_out['total_loss'].backward()
                        icm_optimizer.step()

                        icm_forward_loss_val = icm_out['forward_loss'].mean().item()
                        icm_inverse_loss_val = icm_out['inverse_loss'].mean().item()

                        # 复用同一次 forward 算出的 intrinsic_reward（已 detach），叠加到 SAC reward 上
                        intrinsic_scaled = INTRINSIC_REWARD_SCALE * icm_out['intrinsic_reward']
                        intrinsic_reward_mean = intrinsic_scaled.mean().item()
                        # reward_batch shape (B, 1, 1)
                        reward_batch = reward_batch + intrinsic_scaled.view(-1, 1, 1)

                    # ----- SAC: Policy / Q-target -----
                    with torch.no_grad():
                        q_values1, _ = dp_q_net1(
                            node_inputs_batch, edge_inputs_batch, current_inputs_batch,
                            node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                        q_values2, _ = dp_q_net2(
                            node_inputs_batch, edge_inputs_batch, current_inputs_batch,
                            node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                        q_values = torch.min(q_values1, q_values2)

                    if USE_LSTM:
                        logp = dp_policy(
                            node_inputs_batch, edge_inputs_batch, current_inputs_batch,
                            node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch,
                            lstm_hidden_in)
                    else:
                        logp = dp_policy(
                            node_inputs_batch, edge_inputs_batch, current_inputs_batch,
                            node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)

                    policy_loss = torch.sum(
                        (logp.exp().unsqueeze(2) *
                         (log_alpha.exp().detach() * logp.unsqueeze(2) - q_values.detach())),
                        dim=1
                    ).mean()

                    with torch.no_grad():
                        if USE_LSTM:
                            next_logp = dp_policy(
                                next_node_inputs_batch, next_edge_inputs_batch, next_current_inputs_batch,
                                next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch,
                                lstm_next_hidden_in)
                        else:
                            next_logp = dp_policy(
                                next_node_inputs_batch, next_edge_inputs_batch, next_current_inputs_batch,
                                next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch)
                        next_q_values1, _ = dp_target_q_net1(
                            next_node_inputs_batch, next_edge_inputs_batch, next_current_inputs_batch,
                            next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch)
                        next_q_values2, _ = dp_target_q_net2(
                            next_node_inputs_batch, next_edge_inputs_batch, next_current_inputs_batch,
                            next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch)
                        next_q_values = torch.min(next_q_values1, next_q_values2)
                        value_prime_batch = torch.sum(
                            next_logp.unsqueeze(2).exp() *
                            (next_q_values - log_alpha.exp() * next_logp.unsqueeze(2)),
                            dim=1
                        ).unsqueeze(1)
                        target_q_batch = reward_batch + GAMMA * (1 - done_batch) * value_prime_batch

                    q_values1, _ = dp_q_net1(
                        node_inputs_batch, edge_inputs_batch, current_inputs_batch,
                        node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                    q_values2, _ = dp_q_net2(
                        node_inputs_batch, edge_inputs_batch, current_inputs_batch,
                        node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                    q1 = torch.gather(q_values1, 1, action_batch)
                    q2 = torch.gather(q_values2, 1, action_batch)
                    mse_loss = nn.MSELoss()
                    q1_loss = mse_loss(q1, target_q_batch.detach()).mean()
                    q2_loss = mse_loss(q2, target_q_batch.detach()).mean()

                    global_policy_optimizer.zero_grad()
                    policy_loss.backward()
                    policy_grad_norm = torch.nn.utils.clip_grad_norm_(
                        global_policy_net.parameters(), max_norm=100, norm_type=2)
                    global_policy_optimizer.step()

                    global_q_net1_optimizer.zero_grad()
                    q1_loss.backward()
                    q_grad_norm = torch.nn.utils.clip_grad_norm_(
                        global_q_net1.parameters(), max_norm=20000, norm_type=2)
                    global_q_net1_optimizer.step()

                    global_q_net2_optimizer.zero_grad()
                    q2_loss.backward()
                    q_grad_norm = torch.nn.utils.clip_grad_norm_(
                        global_q_net2.parameters(), max_norm=20000, norm_type=2)
                    global_q_net2_optimizer.step()

                    entropy = (logp * logp.exp()).sum(dim=-1)
                    alpha_loss = -(log_alpha * (entropy.detach() + entropy_target)).mean()

                    log_alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    log_alpha_optimizer.step()

                    target_q_update_counter += 1

                policy_lr_decay.step()
                q_net1_lr_decay.step()
                q_net2_lr_decay.step()

                perf_data = [np.nanmean(perf_metrics[n]) for n in metric_name]
                data = [reward_batch.mean().item(),
                        value_prime_batch.mean().item(),
                        policy_loss.item(),
                        q1_loss.item(),
                        entropy.mean().item(),
                        policy_grad_norm.item(),
                        q_grad_norm.item(),
                        log_alpha.item(),
                        alpha_loss.item(),
                        icm_forward_loss_val,
                        icm_inverse_loss_val,
                        intrinsic_reward_mean,
                        *perf_data]
                training_data.append(data)

            if len(training_data) >= SUMMARY_WINDOW:
                writeToTensorBoard(writer, training_data, curr_episode)
                training_data = []
                perf_metrics = {n: [] for n in metric_name}

            weights_set = []
            if device != local_device:
                policy_weights = global_policy_net.to(local_device).state_dict()
                q_net1_weights = global_q_net1.to(local_device).state_dict()
                global_policy_net.to(device)
                global_q_net1.to(device)
            else:
                policy_weights = global_policy_net.to(local_device).state_dict()
                q_net1_weights = global_q_net1.to(local_device).state_dict()
            weights_set.append(policy_weights)
            weights_set.append(q_net1_weights)

            if target_q_update_counter > 64:
                print("update target q net")
                target_q_update_counter = 1
                global_target_q_net1.load_state_dict(global_q_net1.state_dict())
                global_target_q_net2.load_state_dict(global_q_net2.state_dict())
                global_target_q_net1.eval()
                global_target_q_net2.eval()

            if curr_episode % 32 == 0:
                print('Saving model', end='\n')
                checkpoint = {
                    "policy_model": global_policy_net.state_dict(),
                    "q_net1_model": global_q_net1.state_dict(),
                    "q_net2_model": global_q_net2.state_dict(),
                    "log_alpha": log_alpha,
                    "policy_optimizer": global_policy_optimizer.state_dict(),
                    "q_net1_optimizer": global_q_net1_optimizer.state_dict(),
                    "q_net2_optimizer": global_q_net2_optimizer.state_dict(),
                    "log_alpha_optimizer": log_alpha_optimizer.state_dict(),
                    "episode": curr_episode,
                    "policy_lr_decay": policy_lr_decay.state_dict(),
                    "q_net1_lr_decay": q_net1_lr_decay.state_dict(),
                    "q_net2_lr_decay": q_net2_lr_decay.state_dict(),
                    "log_alpha_lr_decay": log_alpha_lr_decay.state_dict(),
                }
                if USE_ICM:
                    checkpoint["icm_model"] = global_icm.state_dict()
                    checkpoint["icm_optimizer"] = icm_optimizer.state_dict()
                path_checkpoint = model_path + "/checkpoint.pth"
                torch.save(checkpoint, path_checkpoint)
                print('Saved model', end='\n')

    except KeyboardInterrupt:
        print("CTRL_C pressed. Killing remote workers")
        for a in meta_agents:
            ray.kill(a)


if __name__ == "__main__":
    main()
