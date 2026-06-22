"""
model.py — RL_Navigation 网络模型 (Redesigned)

对应 DEV_LOG.md「阶段二：认知架构改造与好奇心机制」。

整体数据流（PolicyNet / QNet 通用）：

    node_inputs ─► initial_embedding ─► GAT Encoder ─► masked mean pooling
                                                        │
                                                        ▼
                                                 GraphLSTM (时序记忆)
                                                        │
                                                        ▼ (memory 广播回节点)
                              enhanced_node_feature + memory ─► Decoder ─► Pointer / Q-Head

主要变化：
1. 在原有 Encoder 之后、Decoder 之前串联 LSTM，让网络具备时序记忆，应对部分可观测环境。
2. `forward` 新增 `lstm_hidden` / `return_hidden` 参数：
   - 默认 `return_hidden=False`，签名、返回值与旧版完全一致（driver.py 无需修改即可运行）；
   - worker / test_worker 可显式传 `return_hidden=True` 在 rollout 中跨步骤累积 hidden state。
3. 新增 `IntrinsicCuriosityModule`：独立的 ICM 模块（Forward + Inverse model），
   `compute_intrinsic_reward` 直接给出每条样本的内在奖励，可加到 SAC 的 reward 中。
4. `extract_graph_state` 提供给 ICM 使用的图级 state 表征。

备注：
- 关闭 LSTM（构造时 `use_lstm=False`）时模型行为与原版完全一致，便于做消融实验 (Base / Base+LSTM / Base+ICM / Ours)。
- 在 replay buffer 中训练 LSTM 推荐的进阶做法是采样轨迹片段并做 burn-in；当前实现允许在
  `lstm_hidden=None` 时退化为单步训练，方便平滑切换。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 工具函数
# ============================================================================
def masked_mean(node_features: torch.Tensor,
                node_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """对节点特征做 mask-aware 的平均池化，得到图级摘要。

    Args:
        node_features:     (B, N, D) Encoder 输出
        node_padding_mask: (B, 1, N) 1 表示 padding 节点（与原代码 key_padding_mask 一致）

    Returns:
        graph_summary:     (B, D)
    """
    if node_padding_mask is None:
        return node_features.mean(dim=1)

    valid = (1 - node_padding_mask.squeeze(1).float()).unsqueeze(-1)  # (B, N, 1)
    summed = (node_features * valid).sum(dim=1)                       # (B, D)
    count = valid.sum(dim=1).clamp(min=1.0)                           # (B, 1)
    return summed / count


# ============================================================================
# Attention building blocks（保留原作者实现，但更安全）
# ============================================================================
class SingleHeadAttention(nn.Module):
    """Pointer Network 用的单头注意力，输出 log-softmax 概率。"""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = embedding_dim
        self.key_dim = self.value_dim
        self.tanh_clipping = 10
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.empty(self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.empty(self.input_dim, self.key_dim))
        self._init_parameters()

    def _init_parameters(self) -> None:
        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)

        k_flat = k.reshape(-1, n_dim)
        q_flat = q.reshape(-1, n_dim)

        Q = torch.matmul(q_flat, self.w_query).view(n_batch, n_query, -1)
        K = torch.matmul(k_flat, self.w_key).view(n_batch, n_key, -1)

        U = self.norm_factor * torch.matmul(Q, K.transpose(1, 2))
        U = self.tanh_clipping * torch.tanh(U)

        if mask is not None:
            U = U.masked_fill(mask == 1, -1e8)
        return torch.log_softmax(U, dim=-1)


class MultiHeadAttention(nn.Module):
    """标准多头注意力，作为 Encoder/Decoder 的核心算子。"""

    def __init__(self, embedding_dim: int, n_heads: int = 8):
        super().__init__()
        assert embedding_dim % n_heads == 0, "embedding_dim 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = embedding_dim // n_heads
        self.key_dim = self.value_dim
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.empty(n_heads, self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.empty(n_heads, self.input_dim, self.key_dim))
        self.w_value = nn.Parameter(torch.empty(n_heads, self.input_dim, self.value_dim))
        self.w_out = nn.Parameter(torch.empty(n_heads, self.value_dim, self.embedding_dim))
        self._init_parameters()

    def _init_parameters(self) -> None:
        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q: torch.Tensor,
                k: Optional[torch.Tensor] = None,
                v: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        if k is None:
            k = q
        if v is None:
            v = q

        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)
        n_value = v.size(1)

        k_flat = k.contiguous().view(-1, n_dim)
        v_flat = v.contiguous().view(-1, n_dim)
        q_flat = q.contiguous().view(-1, n_dim)

        Q = torch.matmul(q_flat, self.w_query).view(self.n_heads, n_batch, n_query, -1)
        K = torch.matmul(k_flat, self.w_key).view(self.n_heads, n_batch, n_key, -1)
        V = torch.matmul(v_flat, self.w_value).view(self.n_heads, n_batch, n_value, -1)

        U = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))

        mask = None
        if attn_mask is not None:
            attn_mask = attn_mask.view(1, n_batch, n_query, n_key).expand_as(U)
            mask = attn_mask
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.repeat(1, n_query, 1) \
                .view(1, n_batch, n_query, n_key).expand_as(U)
            mask = key_padding_mask if mask is None else mask + key_padding_mask

        if mask is not None:
            U = U.masked_fill(mask > 0, -1e8)
        attention = torch.softmax(U, dim=-1)

        heads = torch.matmul(attention, V)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).reshape(-1, self.n_heads * self.value_dim),
            self.w_out.view(-1, self.embedding_dim),
        ).view(-1, n_query, self.embedding_dim)
        return out, attention


class Normalization(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.normalizer = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer(x.view(-1, x.size(-1))).view(*x.size())


# ============================================================================
# Encoder / Decoder
# ============================================================================
class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, n_head: int, ff_dim: int = 512):
        super().__init__()
        self.attn = MultiHeadAttention(embedding_dim, n_head)
        self.norm1 = Normalization(embedding_dim)
        self.ff = nn.Sequential(
            nn.Linear(embedding_dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, embedding_dim),
        )
        self.norm2 = Normalization(embedding_dim)

    def forward(self, src: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(src)
        h, _ = self.attn(q=h, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        h = h + src
        residual = h
        h = self.norm2(h)
        h = self.ff(h)
        return h + residual


class DecoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, n_head: int, ff_dim: int = 512):
        super().__init__()
        self.attn = MultiHeadAttention(embedding_dim, n_head)
        self.norm1 = Normalization(embedding_dim)
        self.ff = nn.Sequential(
            nn.Linear(embedding_dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, embedding_dim),
        )
        self.norm2 = Normalization(embedding_dim)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        tgt_n = self.norm1(tgt)
        mem_n = self.norm1(memory)
        h, attn_w = self.attn(q=tgt_n, k=mem_n, v=mem_n,
                              key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        h = h + tgt
        residual = h
        h = self.norm2(h)
        h = self.ff(h)
        return h + residual, attn_w


class Encoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, n_head: int = 8, n_layer: int = 1):
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderLayer(embedding_dim, n_head) for _ in range(n_layer)
        )

    def forward(self, src: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            src = layer(src, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return src


class Decoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, n_head: int = 8, n_layer: int = 1):
        super().__init__()
        self.layers = nn.ModuleList(
            DecoderLayer(embedding_dim, n_head) for _ in range(n_layer)
        )

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_w = None
        for layer in self.layers:
            tgt, attn_w = layer(tgt, memory,
                                key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return tgt, attn_w


# ============================================================================
# LSTM 时序记忆模块（Encoder 与 Decoder 之间）
# ============================================================================
class GraphLSTM(nn.Module):
    """对图级摘要做时序记忆。

    对外暴露 **batch-first hidden state**：
        h, c shape = (B, num_layers, hidden_dim)
    这与 PyTorch LSTM 原生 (num_layers, B, hidden_dim) 不同，
    但 dim=0 是 batch，可以无缝走 `nn.DataParallel` 的 dim=0 scatter。
    内部在喂给 nn.LSTM 之前 permute 回原生格式，输出再 permute 回 batch-first。
    """

    def __init__(self, embedding_dim: int, hidden_dim: Optional[int] = None,
                 num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or embedding_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = (nn.Linear(hidden_dim, embedding_dim)
                     if hidden_dim != embedding_dim else nn.Identity())

    @staticmethod
    def _to_lstm_format(hidden_bf: Optional[Tuple[torch.Tensor, torch.Tensor]]
                        ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if hidden_bf is None:
            return None
        h_bf, c_bf = hidden_bf
        # (B, layers, hdim) -> (layers, B, hdim)
        return h_bf.permute(1, 0, 2).contiguous(), c_bf.permute(1, 0, 2).contiguous()

    @staticmethod
    def _to_batch_first(hidden: Tuple[torch.Tensor, torch.Tensor]
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, c = hidden
        # (layers, B, hdim) -> (B, layers, hdim)
        return h.permute(1, 0, 2).contiguous(), c.permute(1, 0, 2).contiguous()

    def forward(self, graph_summary: torch.Tensor,
                hidden_bf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # (B, D) -> (B, 1, D)
        x = graph_summary.unsqueeze(1)
        out, new_hidden = self.lstm(x, self._to_lstm_format(hidden_bf))
        memory = self.proj(out.squeeze(1))  # (B, D)
        new_hidden_bf = self._to_batch_first(new_hidden)
        return memory, new_hidden_bf

    def init_hidden(self, batch_size: int, device: torch.device
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """batch-first 零初始化 hidden。"""
        h = torch.zeros(batch_size, self.num_layers, self.hidden_dim, device=device)
        c = torch.zeros(batch_size, self.num_layers, self.hidden_dim, device=device)
        return h, c


# ============================================================================
# Policy Network (Actor)
# ============================================================================
class PolicyNet(nn.Module):
    """Actor 网络：根据当前图状态输出邻居选择的对数概率。

    Args:
        input_dim:    节点输入特征维度（参考 parameter.INPUT_DIM）
        embedding_dim: 内部嵌入维度（参考 parameter.EMBEDDING_DIM）
        use_lstm:      是否启用 LSTM 时序记忆（默认开启；关闭后等价原版网络，便于消融）
        lstm_hidden_dim / lstm_layers: LSTM 的容量与层数
        encoder_layers / decoder_layers / n_head: GAT 容量
    """

    def __init__(self, input_dim: int, embedding_dim: int,
                 encoder_layers: int = 6, decoder_layers: int = 1, n_head: int = 8,
                 use_lstm: bool = True,
                 lstm_hidden_dim: Optional[int] = None, lstm_layers: int = 1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_lstm = use_lstm

        self.initial_embedding = nn.Linear(input_dim, embedding_dim)
        self.current_embedding = nn.Linear(embedding_dim * 2, embedding_dim)

        self.encoder = Encoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=encoder_layers)
        self.decoder = Decoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=decoder_layers)
        self.pointer = SingleHeadAttention(embedding_dim)

        if use_lstm:
            self.graph_lstm = GraphLSTM(embedding_dim, lstm_hidden_dim, lstm_layers)
        else:
            self.graph_lstm = None

    # ------------------------------------------------------------------
    # 核心模块
    # ------------------------------------------------------------------
    def encode_graph(self, node_inputs: torch.Tensor,
                     node_padding_mask: Optional[torch.Tensor],
                     edge_mask: Optional[torch.Tensor]) -> torch.Tensor:
        node_feature = self.initial_embedding(node_inputs)
        return self.encoder(src=node_feature,
                            key_padding_mask=node_padding_mask, attn_mask=edge_mask)

    def apply_memory(self, enhanced_node_feature: torch.Tensor,
                     node_padding_mask: Optional[torch.Tensor],
                     lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]]
                     ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """把 LSTM 输出的 memory 残差广播回所有节点。"""
        if self.graph_lstm is None:
            return enhanced_node_feature, None
        graph_summary = masked_mean(enhanced_node_feature, node_padding_mask)   # (B, D)
        memory, new_hidden = self.graph_lstm(graph_summary, lstm_hidden)         # (B, D)
        enhanced = enhanced_node_feature + memory.unsqueeze(1)
        return enhanced, new_hidden

    def output_policy(self, enhanced_node_feature: torch.Tensor,
                      edge_inputs: torch.Tensor, current_index: torch.Tensor,
                      edge_padding_mask: Optional[torch.Tensor],
                      node_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        current_edge = edge_inputs.permute(0, 2, 1)
        embedding_dim = enhanced_node_feature.size(-1)

        neighboring_feature = torch.gather(
            enhanced_node_feature, 1, current_edge.repeat(1, 1, embedding_dim))
        current_node_feature = torch.gather(
            enhanced_node_feature, 1, current_index.repeat(1, 1, embedding_dim))

        current_mask = edge_padding_mask.clone() if edge_padding_mask is not None else None
        if current_mask is not None:
            current_mask[:, :, 0] = 1  # 禁止原地停留

        enhanced_current, _ = self.decoder(current_node_feature,
                                           enhanced_node_feature, node_padding_mask)
        enhanced_current = self.current_embedding(
            torch.cat((enhanced_current, current_node_feature), dim=-1))
        logp = self.pointer(enhanced_current, neighboring_feature, current_mask)
        return logp.squeeze(1)

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def forward(self, node_inputs: torch.Tensor, edge_inputs: torch.Tensor,
                current_index: torch.Tensor,
                node_padding_mask: Optional[torch.Tensor] = None,
                edge_padding_mask: Optional[torch.Tensor] = None,
                edge_mask: Optional[torch.Tensor] = None,
                lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                return_hidden: bool = False):
        """主前向。

        - return_hidden=False（默认，向后兼容）：返回 logp。
        - return_hidden=True：返回 (logp, new_lstm_hidden)，用于跨步骤累积记忆。
        """
        enhanced = self.encode_graph(node_inputs, node_padding_mask, edge_mask)
        enhanced, new_hidden = self.apply_memory(enhanced, node_padding_mask, lstm_hidden)
        logp = self.output_policy(enhanced, edge_inputs, current_index,
                                  edge_padding_mask, node_padding_mask)
        if return_hidden:
            return logp, new_hidden
        return logp

    @torch.no_grad()
    def extract_graph_state(self, node_inputs: torch.Tensor,
                            node_padding_mask: Optional[torch.Tensor] = None,
                            edge_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """提取图级 state 表征 (mask-aware mean of encoder output)，供 ICM 使用。"""
        enhanced = self.encode_graph(node_inputs, node_padding_mask, edge_mask)
        return masked_mean(enhanced, node_padding_mask)


# ============================================================================
# Q Network (Critic)
# ============================================================================
class QNet(nn.Module):
    """Critic 网络：对每个邻居动作给出 Q 值。"""

    def __init__(self, input_dim: int, embedding_dim: int,
                 encoder_layers: int = 6, decoder_layers: int = 1, n_head: int = 8,
                 use_lstm: bool = True,
                 lstm_hidden_dim: Optional[int] = None, lstm_layers: int = 1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_lstm = use_lstm

        self.initial_embedding = nn.Linear(input_dim, embedding_dim)
        self.action_embedding = nn.Linear(embedding_dim * 3, embedding_dim)

        self.encoder = Encoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=encoder_layers)
        self.decoder = Decoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=decoder_layers)
        self.q_values_layer = nn.Linear(embedding_dim, 1)

        if use_lstm:
            self.graph_lstm = GraphLSTM(embedding_dim, lstm_hidden_dim, lstm_layers)
        else:
            self.graph_lstm = None

    def encode_graph(self, node_inputs: torch.Tensor,
                     node_padding_mask: Optional[torch.Tensor],
                     edge_mask: Optional[torch.Tensor]) -> torch.Tensor:
        feat = self.initial_embedding(node_inputs)
        return self.encoder(src=feat, key_padding_mask=node_padding_mask, attn_mask=edge_mask)

    def apply_memory(self, enhanced_node_feature: torch.Tensor,
                     node_padding_mask: Optional[torch.Tensor],
                     lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]]
                     ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        if self.graph_lstm is None:
            return enhanced_node_feature, None
        graph_summary = masked_mean(enhanced_node_feature, node_padding_mask)
        memory, new_hidden = self.graph_lstm(graph_summary, lstm_hidden)
        return enhanced_node_feature + memory.unsqueeze(1), new_hidden

    def output_q_values(self, enhanced_node_feature: torch.Tensor,
                        edge_inputs: torch.Tensor, current_index: torch.Tensor,
                        edge_padding_mask: Optional[torch.Tensor],
                        node_padding_mask: Optional[torch.Tensor]
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_size = edge_inputs.size(2)
        current_edge = edge_inputs.permute(0, 2, 1)
        embedding_dim = enhanced_node_feature.size(-1)

        neighboring_feature = torch.gather(
            enhanced_node_feature, 1, current_edge.repeat(1, 1, embedding_dim))
        current_node_feature = torch.gather(
            enhanced_node_feature, 1, current_index.repeat(1, 1, embedding_dim))

        enhanced_current, attn_w = self.decoder(
            current_node_feature, enhanced_node_feature, node_padding_mask)
        action_features = torch.cat(
            (enhanced_current.repeat(1, k_size, 1),
             current_node_feature.repeat(1, k_size, 1),
             neighboring_feature), dim=-1)
        action_features = self.action_embedding(action_features)
        q_values = self.q_values_layer(action_features)

        current_mask = edge_padding_mask.clone() if edge_padding_mask is not None else None
        if current_mask is not None:
            current_mask[:, :, 0] = 1
            current_mask = current_mask.permute(0, 2, 1)
            q_values = torch.where(current_mask == 1,
                                   torch.zeros_like(q_values), q_values)
        return q_values, attn_w

    def forward(self, node_inputs: torch.Tensor, edge_inputs: torch.Tensor,
                current_index: torch.Tensor,
                node_padding_mask: Optional[torch.Tensor] = None,
                edge_padding_mask: Optional[torch.Tensor] = None,
                edge_mask: Optional[torch.Tensor] = None,
                lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                return_hidden: bool = False):
        enhanced = self.encode_graph(node_inputs, node_padding_mask, edge_mask)
        enhanced, new_hidden = self.apply_memory(enhanced, node_padding_mask, lstm_hidden)
        q_values, attn_w = self.output_q_values(
            enhanced, edge_inputs, current_index, edge_padding_mask, node_padding_mask)
        if return_hidden:
            return q_values, attn_w, new_hidden
        return q_values, attn_w

    @torch.no_grad()
    def extract_graph_state(self, node_inputs: torch.Tensor,
                            node_padding_mask: Optional[torch.Tensor] = None,
                            edge_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        enhanced = self.encode_graph(node_inputs, node_padding_mask, edge_mask)
        return masked_mean(enhanced, node_padding_mask)


# ============================================================================
# Intrinsic Curiosity Module (ICM)
# ============================================================================
class IntrinsicCuriosityModule(nn.Module):
    """ICM：基于 (state, action) 预测 next_state；MSE 即内在奖励。

    设计：
        - Forward Model:  (state, one-hot action) → predicted_next_state
        - Inverse Model:  (state, next_state)     → predicted_action_logits
        - 总损失：beta * forward_loss + (1 - beta) * inverse_loss
        - 内在奖励：r_i = eta * 0.5 * ||pred_next - next_state||^2  （detach，no grad）

    使用示例（在 driver.py / worker 中）：
        >>> icm = IntrinsicCuriosityModule(state_dim=EMBEDDING_DIM, action_dim=K_SIZE).to(device)
        >>> state      = policy.extract_graph_state(node_inputs,      node_pad_mask, edge_mask)
        >>> next_state = policy.extract_graph_state(next_node_inputs, next_node_pad_mask, next_edge_mask)
        >>> # 训练 ICM 自身
        >>> out = icm(state, next_state, action_idx)
        >>> icm_optimizer.zero_grad(); out['total_loss'].backward(); icm_optimizer.step()
        >>> # 把内在奖励加到 SAC reward 上
        >>> reward = extrinsic_reward + out['intrinsic_reward'].detach()
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = 256, beta: float = 0.2, eta: float = 1.0):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.beta = beta
        self.eta = eta

        self.forward_model = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim),
        )
        self.inverse_model = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def _to_one_hot(self, action_idx: torch.Tensor) -> torch.Tensor:
        idx = action_idx.view(-1).long()
        return F.one_hot(idx, num_classes=self.action_dim).float()

    def predict_next_state(self, state: torch.Tensor,
                           action_idx: torch.Tensor) -> torch.Tensor:
        a = self._to_one_hot(action_idx)
        return self.forward_model(torch.cat([state, a], dim=-1))

    def predict_action_logits(self, state: torch.Tensor,
                              next_state: torch.Tensor) -> torch.Tensor:
        return self.inverse_model(torch.cat([state, next_state], dim=-1))

    def forward(self, state: torch.Tensor, next_state: torch.Tensor,
                action_idx: torch.Tensor) -> dict:
        """同时计算前向 / 反向损失与内在奖励。

        Returns dict 包含：
            pred_next_state, pred_action_logits,
            forward_loss (per-sample),
            inverse_loss (per-sample),
            intrinsic_reward (per-sample, detached),
            total_loss (scalar, 用于 ICM 优化器 backprop)
        """
        a = self._to_one_hot(action_idx)
        pred_next_state = self.forward_model(torch.cat([state, a], dim=-1))
        forward_loss = 0.5 * (pred_next_state - next_state.detach()).pow(2).sum(dim=-1)

        pred_action_logits = self.inverse_model(torch.cat([state, next_state], dim=-1))
        inverse_loss = F.cross_entropy(
            pred_action_logits, action_idx.view(-1).long(), reduction='none')

        intrinsic_reward = (self.eta * forward_loss).detach()

        total_loss = self.beta * forward_loss.mean() + (1 - self.beta) * inverse_loss.mean()

        return {
            'pred_next_state': pred_next_state,
            'pred_action_logits': pred_action_logits,
            'forward_loss': forward_loss,
            'inverse_loss': inverse_loss,
            'intrinsic_reward': intrinsic_reward,
            'total_loss': total_loss,
        }

    @torch.no_grad()
    def compute_intrinsic_reward(self, state: torch.Tensor,
                                 next_state: torch.Tensor,
                                 action_idx: torch.Tensor) -> torch.Tensor:
        """仅评估内在奖励（不进 backprop），供 rollout / SAC reward 注入用。"""
        a = self._to_one_hot(action_idx)
        pred_next = self.forward_model(torch.cat([state, a], dim=-1))
        return self.eta * 0.5 * (pred_next - next_state).pow(2).sum(dim=-1)


__all__ = [
    'masked_mean',
    'SingleHeadAttention', 'MultiHeadAttention', 'Normalization',
    'EncoderLayer', 'DecoderLayer', 'Encoder', 'Decoder',
    'GraphLSTM',
    'PolicyNet', 'QNet',
    'IntrinsicCuriosityModule',
]
