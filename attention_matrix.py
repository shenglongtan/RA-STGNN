#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F

from torch import nn


class GetAttMatrix(nn.Module):
    def __init__(self,
                 series_num: int,
                 window_size: int,
                 dropout_rate: float = 0.5,
                 leaky_rate: float = 0.2):
        super(GetAttMatrix, self).__init__()
        self.series_num = series_num
        self.window_size = window_size

        # Self-Attention参数矩阵定义及其初始化.
        self.weight_key = nn.Parameter(torch.zeros(size=(self.series_num, 1)))
        self.weight_query = nn.Parameter(torch.zeros(size=(self.series_num, 1)))
        nn.init.xavier_uniform_(self.weight_key.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_query.data, gain=1.414)

        self.dropout = nn.Dropout(p=dropout_rate)  # Dropout 层
        self.GRU = nn.GRU(self.window_size, self.series_num)
        self.leaky_relu = nn.LeakyReLU(leaky_rate)  # 激活函数 Leaky ReLU

    def latent_correlation_layer(self, x):
        """
        潜在相关层(Latent Correlation Layer)计算.
        :param x: 数据矩阵, [batch_size, window_size, series_num].
        :return: mul_l: 多阶Chebyshev拉普拉斯矩阵, shape: [4, series_num, series_num];
                 attention: 注意力矩阵, shape: [series_num, series_num].
        """
        gru_x, _ = self.GRU(x.permute(2, 0, 1).contiguous())
        gru_x = gru_x.permute(1, 0, 2).contiguous()
        attention = self.self_graph_attention(gru_x)  # shape: [32, 140, 140]
        attention = torch.mean(attention, dim=0)

        degree = torch.sum(attention, dim=1)  # 度矩阵(向量形式), shape: [140, 1], [series_num, 1]
        degree_l = torch.diag(degree)  # 度矩阵, shape: [140, 140], [series_num, series_num]
        attention = 0.5 * (attention + attention.T)  # 将attention变为对称矩阵
        diagonal_degree_hat = torch.diag(1 / (torch.sqrt(degree) + 1e-7))  # 归一化度矩阵
        laplacian = torch.matmul(diagonal_degree_hat,
                                 torch.matmul(degree_l - attention, diagonal_degree_hat))

        # ==========================  4.计算拉普拉斯矩阵的多阶切比雪夫多项式  ========================
        mul_l = self.cheb_polynomial(laplacian)  # [4, series_num, series_num]

        return mul_l, attention

    def self_graph_attention(self, x):
        """
        从数据矩阵 x 中学习 Self-Attention.
        :param x: Latent Correlation Matrix, shape: [batch_size, series_num, series_num(由window_size特征变换得到)].
        :return: attention: 潜在相关矩阵(Latent Correlation Matrix), shape: [batch_size, series_num_tr, series_num_tr].
        """
        x = x.permute(0, 2, 1).contiguous()
        batch_size, series_num_tr, _ = x.size()

        key = torch.matmul(x, self.weight_key)
        query = torch.matmul(x, self.weight_query)

        data = (key.repeat(1, 1, series_num_tr).view(batch_size, series_num_tr * series_num_tr, 1) +
                query.repeat(1, series_num_tr, 1))
        data = data.squeeze(2)  # [batch_size, series_num_tr*series_num_tr]
        data = data.view(batch_size, series_num_tr, -1)  # [batch_size, series_num_tr, series_num_tr]
        data = self.leaky_relu(data)
        attention = F.softmax(data, dim=2)
        attention = self.dropout(attention)
        return attention  # [batch_size, series_num_tr, series_num_tr]

    @staticmethod
    def cheb_polynomial(laplacian):
        """
        Compute the Chebyshev Polynomial, according to the graph laplacian.
        :param laplacian: the graph laplacian, [N, N].
        :return: the multi order Chebyshev laplacian, [K, N, N].
        """
        node_num = laplacian.size(0)  # [N, N]
        laplacian = laplacian.unsqueeze(0)
        first_laplacian = torch.zeros([1, node_num, node_num], device=laplacian.device, dtype=torch.float)
        second_laplacian = laplacian
        third_laplacian = (2 * torch.matmul(laplacian, second_laplacian)) - first_laplacian
        forth_laplacian = 2 * torch.matmul(laplacian, third_laplacian) - second_laplacian
        multi_order_laplacian = torch.cat([first_laplacian, second_laplacian, third_laplacian, forth_laplacian], dim=0)
        return multi_order_laplacian

    def forward(self, x):
        mul_l, attention = self.latent_correlation_layer(x)
        return mul_l, attention


class GetAttMatrixV2(nn.Module):
    """
    动态构图（注意力版）- 升级改造：
    - 输入形状自适配：支持 [B, T, N] 或 [B, C, N, T]
    - 多通道融合：可学习通道权重，将多特征融合后再做注意力
    - 温度参数 tau：控制 softmax 的尖锐度
    - 稀疏化：支持 top-k 稀疏化或 sparsemax（可二选一）
    - 图稳定性：对称化 + 自环 + D^{-1/2} A D^{-1/2} 归一化
    - EMA 平滑：缓解 batch 抖动，推理时更稳
    - 切比雪夫多项式：阶数 K 可配置（默认4阶，与原实现兼容）
    """

    def __init__(self,
                 series_num: int,
                 window_size: int,
                 feature_num: int = None,  # 若输入用 [B, C, N, T]，请传 C；若 [B, T, N] 可不填
                 K: int = 4,  # 切比雪夫多项式阶数（含 T0），默认4
                 dropout_rate: float = 0.1,
                 leaky_rate: float = 0.2,
                 tau: float = 0.7,  # softmax 温度，越小越尖锐
                 add_self_loop: bool = True,
                 symmetrize: bool = True,
                 normalize: str = "sym",  # {"sym","row","none"}
                 sparsify: str = "topk",  # {"topk","sparsemax","none"}
                 topk: int = 20,  # 稀疏化取前 k（行内）
                 ema_momentum: float = 0.9,  # EMA 平滑动量，越大代表越“慢”
                 use_ema_during_train: bool = False,  # 训练时也可选择用 EMA 图
                 device: str = "cpu"):
        super().__init__()

        self.N = series_num
        self.T = window_size
        self.C = feature_num
        self.K = K
        self.dropout = nn.Dropout(p=dropout_rate)
        self.leaky_relu = nn.LeakyReLU(leaky_rate)
        self.tau = tau
        self.add_self_loop = add_self_loop
        self.symmetrize = symmetrize
        self.normalize = normalize
        self.sparsify = sparsify
        self.topk = topk
        self.ema_momentum = ema_momentum
        self.use_ema_during_train = use_ema_during_train

        # ========= 表示学习 =========
        # 多通道融合权重（若 C is not None）
        if self.C is not None:
            self.channel_weight = nn.Parameter(torch.ones(self.C) / max(1, self.C))
        else:
            self.channel_weight = None

        # GRU 将每个节点的时间窗映射到隐藏维 N（与原版保持一致思路）
        self.GRU = nn.GRU(input_size=self.T, hidden_size=self.N, batch_first=False)

        # 注意力“参数化”权重（按节点维）
        self.weight_key = nn.Parameter(torch.zeros(size=(self.N, 1)))
        self.weight_query = nn.Parameter(torch.zeros(size=(self.N, 1)))
        nn.init.xavier_uniform_(self.weight_key.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_query.data, gain=1.414)

        # 维护一个 EMA 图（运行时更稳）
        self.register_buffer("ema_A", torch.eye(self.N, device=device))

        self.to(device)

    # ======== 工具函数 ========
    @staticmethod
    def _sparsemax(logits, dim=-1, eps=1e-12):
        # 参考 sparsemax (Martins & Astudillo, 2016) 的简洁实现
        z = logits
        z_sorted, _ = torch.sort(z, dim=dim, descending=True)
        dim_sz = z.size(dim)
        range_vals = torch.arange(1, dim_sz + 1, device=z.device, dtype=z.dtype).view(
            *([1] * (z.dim() - 1)), dim_sz
        ).transpose(-1, dim)
        # 判断阈值 k
        cumsum = torch.cumsum(z_sorted, dim=dim)
        k = torch.sum((1 + range_vals * z_sorted) > cumsum, dim=dim, keepdim=True)
        # 计算 tau
        tau = (torch.gather(cumsum, dim, k - 1) - 1) / k.clamp(min=1)
        p = torch.clamp(z - tau, min=0)
        # 数值稳定
        p = p / (p.sum(dim=dim, keepdim=True) + eps)
        return p

    @staticmethod
    def _row_normalize(A, eps=1e-12):
        d = A.sum(dim=1, keepdim=True)
        return A / (d + eps)

    @staticmethod
    def _sym_normalize(A, eps=1e-12):
        d = A.sum(dim=1)
        d_hat = torch.diag(1.0 / torch.sqrt(d + eps))
        return d_hat @ A @ d_hat

    def _normalize_adj(self, A):
        if self.normalize == "none":
            return A
        elif self.normalize == "row":
            return self._row_normalize(A)
        elif self.normalize == "sym":
            return self._sym_normalize(A)
        else:
            raise ValueError("normalize must be one of {'sym','row','none'}")

    def _cheb_polynomial(self, L, K):
        """
        生成 K 阶切比雪夫多项式: [T0=I, T1=L, T2=2L^2-I, ...]
        返回 [K, N, N]
        """
        N = L.size(0)
        T_list = []
        T0 = torch.eye(N, device=L.device, dtype=L.dtype)
        T1 = L
        T_list.append(T0)
        if K == 1:
            return torch.stack(T_list, dim=0)
        T_list.append(T1)
        for _ in range(2, K):
            T_next = 2 * (L @ T1) - T0
            T_list.append(T_next)
            T0, T1 = T1, T_next
        return torch.stack(T_list, dim=0)

    def _ema_update(self, A):
        with torch.no_grad():
            self.ema_A = self.ema_momentum * self.ema_A + (1 - self.ema_momentum) * A

    # ======== 主流程 ========
    def _unify_input(self, x):
        """
        将输入统一为 [B, N, T_fused]，其中 T_fused == window_size
        支持两种输入：
          1) [B, T, N]
          2) [B, C, N, T]  (此时会做通道加权融合)
        """
        if x.dim() == 3:
            # [B, T, N] -> [B, N, T]
            assert x.size(1) == self.T and x.size(2) == self.N, \
                f"Expected [B, T={self.T}, N={self.N}], got {list(x.shape)}"
            x_use = x.permute(0, 2, 1).contiguous()
        elif x.dim() == 4:
            # [B, C, N, T] -> 通道融合 -> [B, N, T]
            B, C, N, T = x.shape
            assert N == self.N and T == self.T, f"Expected N={self.N}, T={self.T}, got {N}, {T}"
            assert self.C is None or C == self.C, \
                f"feature_num mismatch: expected {self.C}, got {C}"
            if self.channel_weight is None:
                # 平均融合
                w = torch.ones(C, device=x.device) / C
            else:
                w = torch.softmax(self.channel_weight, dim=0)  # 可学习通道权重
            # 加权和： [B, C, N, T] * [C] -> [B, N, T]
            x_use = torch.tensordot(x, w, dims=([1], [0]))  # [B, N, T]
        else:
            raise ValueError("x must be [B,T,N] or [B,C,N,T]")
        return x_use  # [B, N, T]

    def _attention(self, H):
        """
        从 GRU 隐表征 H 构建注意力图
        输入: H: [B, N, N]  # 因 GRU hidden_size = N
        输出: A_raw: [B, N, N]（行归一/稀疏化前）
        """
        B, N, _ = H.shape
        # 将节点维度当作“特征序列”，沿最后一维做一层线性对齐
        # 我们复用你原来的 parameterization： per-node scalars (N×1)
        # 先转置到 [B, N, N] -> [B, N, N] 形状已合适
        key = H @ self.weight_key  # [B, N, 1]
        query = H @ self.weight_query  # [B, N, 1]

        # 组装 pair-wise 打分：key_i + query_j
        # broadcast: key -> [B, N, N], query -> [B, N, N]
        data = key.repeat(1, 1, N) + query.transpose(1, 2).repeat(1, N, 1)  # [B, N, N]
        data = self.leaky_relu(data)
        data = data / max(1e-6, self.tau)  # 温度缩放

        if self.sparsify == "sparsemax":
            A_b = self._sparsemax(data, dim=2)  # 行归一且稀疏
        else:
            # 先 softmax 得到权重
            A_b = F.softmax(data, dim=2)
            if self.sparsify == "topk" and self.topk is not None and self.topk > 0 and self.topk < N:
                # 行内 TopK 稀疏化（直通估计）
                topk_vals, topk_idx = torch.topk(A_b, k=self.topk, dim=2)
                mask = torch.zeros_like(A_b)
                mask.scatter_(2, topk_idx, 1.0)
                A_b = A_b * mask
                # 重新归一化
                A_b = A_b / (A_b.sum(dim=2, keepdim=True) + 1e-12)

        A_b = self.dropout(A_b)
        return A_b  # [B, N, N]

    def forward(self, x, use_ema: bool = None, return_all: bool = False):
        """
        x: [B, T, N] 或 [B, C, N, T]
        use_ema: None -> 训练时使用 self.use_ema_during_train；评估时恒用 EMA
        return:
          - mul_cheb: [K, N, N]
          - A_hat:    [N, N]  （规范化后的图，用于卷积）
          - A_raw:    [N, N]  （对称化、加自环、归一化前的 batch 均值）
          若 return_all=True，会再返回 {"A_batch": [B,N,N], "L": [N,N]}
        """
        x_use = self._unify_input(x)  # [B, N, T]
        B, N, T = x_use.shape

        # GRU 期望 [T, B, N]
        gru_in = x_use.permute(1, 0, 2).contiguous()  # [N, B, T]  ← 每个“时间步”是一个 T 维向量
        H, _ = self.GRU(gru_in)  # [N, B, N]  ← hidden_size = N
        H_bnn = H.permute(1, 2, 0).contiguous()  # [B, N, N]
        A_batch = self._attention(H_bnn)  # 直接用 [B,N,N] 做注意力

        # batch 内平均
        A = A_batch.mean(dim=0)  # [N, N]

        # 对称化
        if self.symmetrize:
            A = 0.5 * (A + A.T)

        # 加自环
        if self.add_self_loop:
            A = A + torch.eye(N, device=A.device, dtype=A.dtype)

        # 归一化（注意先做对称化与自环）
        A_hat = self._normalize_adj(A)

        # 维护 EMA（先更新，再决定用哪个）
        self._ema_update(A_hat.detach())

        if use_ema is None:
            use_ema = (not self.training) or self.use_ema_during_train

        A_used = (self.ema_A if use_ema else A_hat)  # [N, N]

        # Laplacian（对称规范化下可用 L = I - A_used；更一般也可用 D - A）
        if self.normalize == "sym":
            L = torch.eye(N, device=A_used.device, dtype=A_used.dtype) - A_used
        elif self.normalize == "row":
            # row-norm 下的 L 不再严格对称，依旧可用 I - A 作为“近似拉普拉斯”
            L = torch.eye(N, device=A_used.device, dtype=A_used.dtype) - A_used
        else:
            # 未归一化：用 D - A
            d = A_used.sum(dim=1)
            D = torch.diag(d)
            L = D - A_used

        # 切比雪夫多项式
        mul_cheb = self._cheb_polynomial(L, self.K)  # [K, N, N]

        if return_all:
            return mul_cheb, A_used, A, {"A_batch": A_batch, "L": L}
        else:
            return mul_cheb, A_used


if __name__ == '__main__':
    ...
