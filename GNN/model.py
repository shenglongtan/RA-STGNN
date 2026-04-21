#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import division
from GNN.layer import *
from attention_matrix import GetAttMatrix, GetAttMatrixV2

import torch.nn.functional as nn_f

from typing import List, Tuple


class GraphConstructor(nn.Module):
    """
    Constructor of adjacency matrices.
    """

    def __init__(self, node_num, ebd_num, device, alpha: int = 3, node_feature=None, top_k: int = 0):
        """
        The function of Class object initialization.
        @param node_num: The number of nodes(time series).
        @param top_k: The number of top_k means returning the index of the top-k largest values of a vector.
                      top_k==0 means return a full adjacency matrices.
        @param ebd_num:
        @param device: The device to use.
        @param alpha: A hyper-parameter for controlling the saturation rate of the activation function.
        @param node_feature: The feature of every node(such as location), the shape is [node_num, feature_num].
        """
        super(GraphConstructor, self).__init__()

        self.node_feature = node_feature
        if self.node_feature is None:
            # 嵌入层: 公式(1), (2)中的E_1, E_2.
            self.emb_0 = nn.Embedding(node_num, ebd_num)
            self.emb_1 = nn.Embedding(node_num, ebd_num)
            self.linear_0 = nn.Linear(ebd_num, ebd_num)
            self.linear_1 = nn.Linear(ebd_num, ebd_num)
        else:
            self.node_feature = self.node_feature.to(device)
            self.linear_0 = nn.Linear(node_feature.shape[1], ebd_num)
            self.linear_1 = nn.Linear(node_feature.shape[1], ebd_num)

        self.top_k = top_k
        self.alpha = alpha
        self.device = device

    def forward(self, indices):
        # 公式(1): $M1 = \tanh(\alpha \cdot E1 \cdot \Theta_1)$, 公式(2): M2 = \tanh(\alpha \cdot E2 \cdot \Theta_2).
        # The shape of emb_v_0 and emb_v_1: [len(indices), feature_num] → [len(indices), emb_num]
        if self.node_feature is None:
            emb_v_0 = self.emb_0(indices)
            emb_v_1 = self.emb_1(indices)
        else:
            emb_v_0 = self.node_feature[indices, :]
            emb_v_1 = emb_v_0
        emb_v_0 = torch.tanh(self.alpha * self.linear_0(emb_v_0))
        emb_v_1 = torch.tanh(self.alpha * self.linear_1(emb_v_1))

        # 公式(3): A = \text{ReLU}(\tanh(\alpha \cdot (M1 \cdot M2^T - M2 \cdot M1^T))).
        # The shape of a: [len(indices), len(indices)]
        a = torch.mm(emb_v_0, emb_v_1.transpose(1, 0)) - torch.mm(emb_v_1, emb_v_0.transpose(1, 0))
        adj = nn_f.relu(torch.tanh(self.alpha * a))  # 源代码
        # adj = torch.tanh(self.alpha * a)  # 如果 adj 中有负数, MixHopLayer 类中对 adj 归一化过程中 d = adj_m.sum(1) 可能出现0.

        if self.top_k > 0:  # Return an adjacency matrices filtered by top k.
            # 公式(4), (5), (6).
            # The mask is a matrix that only top k values are 1, all others are 0 in each row.
            mask = torch.zeros(indices.size(0), indices.size(0)).to(self.device)
            # mask.fill_(float('0'))
            top_k_v, top_k_i = (adj + torch.rand_like(adj) * 0.01).topk(self.top_k, 1)
            mask.scatter_(1, top_k_i, top_k_v.fill_(1))
            return adj * mask, adj
        else:  # Return a full adjacency matrices.
            return adj, adj


class DilatedInceptionLayer(nn.Module):
    """
    Dilated inception layer.
    """

    def __init__(self, c_in_num: int, c_out_num: int, dl_factor: int = 2):
        """
        The function of Class object initialization.
        @param c_in_num: The number of input channels(residual_channels).
        @param c_out_num: The number of output channels(conv_channels).
        @param dl_factor: The dilation factor.
        """
        super(DilatedInceptionLayer, self).__init__()
        self.layers = nn.ModuleList()
        self.kernel_size = [2, 3, 6, 7]
        c_out_num = int(c_out_num / len(self.kernel_size))
        for kern in self.kernel_size:
            self.layers.append(nn.Conv2d(c_in_num, c_out_num, (1, kern), dilation=(1, dl_factor)))

    def forward(self, input_x: torch.Tensor) -> torch.Tensor:
        """
        The forward function of Dilated inception layer.
        @param input_x: The shape of x is
                        [batch_size, feature_num(residual_channels), node_num, window_size(receptive_field)].
        @return: The shape of x is [batch_size, conv_channels, node_num, W_out],
                 W_out = (window_size - dl_factor*(kern[-1]-1)-1)+1.
        """
        x = []
        for i in range(len(self.kernel_size)):
            # The shape of x[i] is [batch_size, c_out_num, node_num, W_out].
            # W_out = (window_size - dl_factor*(kern-1)-1)+1
            x.append(self.layers[i](input_x))
        for i in range(len(self.kernel_size)):
            x[i] = x[i][..., -x[-1].size(3):]  # x[-1].size(3)也就是W_out最小.
        x = torch.cat(x, dim=1)
        return x


class GraphConvLayer(nn.Module):
    """
    Graph convolution layer.
    """

    def __init__(self):
        """
        The function of Class object initialization.
        """
        super(GraphConvLayer, self).__init__()

    @staticmethod
    def forward(input_x, adj_m):
        """
        The forward function of Graph convolution layer.
        @param input_x: [batch_size, conv_channels, node_num, W_out], W_out =
                        (window_size - dl_factor*(kern[-1]-1)-1)+1.
        @param adj_m: Adjacency matrices(with self-loop), the shape is [node_num, node_num].
        @return: shape: [batch_size, conv_channels, node_num, W_out].
        """
        output_x = torch.einsum('ncwl,vw->ncvl', (input_x, adj_m))
        return output_x.contiguous()


class MixHopLayer(nn.Module):
    """
    Mix-hop propagation layer.
    """

    def __init__(self, c_in_num: int, c_out_num: int, layer_num, alpha):
        """
        The function of Class object initialization.
        @param c_in_num: conv_channels.
        @param c_out_num: residual_channels.
        @param layer_num: The number of layer of mix-hop propagation.
        @param alpha: A hyper-parameter, which controls the ratio of retaining the root node’s original states.
        """
        super(MixHopLayer, self).__init__()
        self.GraphConvLayer = GraphConvLayer()
        self.linear = linear((layer_num + 1) * c_in_num, c_out_num)
        self.layer_num = layer_num
        self.alpha = alpha

    def forward(self, x, adj_m):
        """
        The forward function of Mix-hop propagation layer.
        @param x: [batch_size, conv_channels, node_num, W_out], W_out = (window_size - dl_factor*(kern[-1]-1)-1)+1.
        @param adj_m: [node_num, node_num]
        @return:
        """
        adj_m = adj_m + torch.eye(adj_m.size(0)).to(x.device)  # Make afj_m becoming a self-loop adjacency matrices.
        d = adj_m.sum(1)  # Normalize adjacency matrices.
        norm_adj_m = adj_m / d.view(-1, 1)
        h = x
        out = [h]

        # 公式7, 每一步都要加上self.alpha * x, 是为了防止过平滑问题.
        for i in range(self.layer_num):
            h = self.alpha * x + (1 - self.alpha) * self.GraphConvLayer(h, norm_adj_m)
            out.append(h)
        ho = torch.cat(out, dim=1)
        ho = self.linear(ho)
        if torch.isnan(ho.sum()).item():
            print('ho: ', out)
        return ho


class MTGNN(nn.Module):
    """
    Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks.
    GiHub: https://github.com/nnzhan/MTGNN
    ArXiv: https://arxiv.org/abs/2005.11650
    """

    def __init__(
            self,
            device,
            node_num: int,
            feature_num: int,
            pd_a: torch.tensor = None,
            node_feature=None,
            mix_hop_depth: int = 2,
            drop_rate: float = 0.3,
            top_k: int = 20,
            ebd_num: int = 40,
            dl_exp: int = 1,
            conv_channels: int = 32,
            residual_channels: int = 32,
            skip_channels: int = 64,
            end_channels: int = 128,
            window_size: int = 12,
            horizon_size: int = 12,
            layer_num: int = 3,
            prop_alpha: float = 0.05,
            tanh_alpha: int = 3,
            layer_norm_affline: bool = True,
            save_adj: bool = False,
            adj_method: str = 'embedding'
    ):
        """
        The function of Class object initialization.
        @param mix_hop_depth: The depth of graph convolution and mix-hop propagation layer(Figure 4 in the paper).
                              If mix_hop_depth != 0, self.use_gcn = True.
        @param node_num: The number of nodes(time series) in graph.
        @param device: The device to use(CPU or GPU).
        @param pd_a: Predefined adjacency matrices.
                     if pd_a is None, model will construct adaptive adjacency matrix.
        @param node_feature: The feature matrix of nodes, the shape is [node_num, feature_size].
        @param drop_rate: The dropout probability.
        @param top_k: Select the top k nodes to consider.
        @param ebd_num: The dimension in randomly initialized node embeddings.
        @param dl_exp:
        @param conv_channels:
        @param residual_channels:
        @param skip_channels:
        @param end_channels:
        @param window_size: The window size of feature dataset.
        @param horizon_size: The horizon size of target dataset.
        @param feature_num: The number node's feature.
        @param layer_num: The number of layers in the model.
        @param prop_alpha:
        @param tanh_alpha: A hyper-parameter for controlling the saturation rate of the activation function.
        @param layer_norm_affline:
        """
        super(MTGNN, self).__init__()
        self.node_num = node_num
        self.drop_rate = drop_rate
        self.pd_a = pd_a
        self.window_size = window_size
        self.layer_num = layer_num
        self.adj_method = adj_method
        self.use_gcn = True if mix_hop_depth else False  # if mix_hop_depth != 0, it means to use GCN layer.
        self.filter_conv = nn.ModuleList()
        self.gate_conv = nn.ModuleList()
        self.residual_conv = nn.ModuleList()
        self.skip_conv = nn.ModuleList()
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.start_conv = nn.Conv2d(
            in_channels=feature_num,
            out_channels=residual_channels,
            kernel_size=(1, 1)
        )
        self.create_adj_m = GraphConstructor(node_num, ebd_num, device, tanh_alpha,
                                             node_feature, top_k)
        kernel_size = 7
        if dl_exp > 1:
            self.receptive_field = int(
                1 + (kernel_size - 1) * (dl_exp ** self.layer_num - 1) / (dl_exp - 1))
        else:
            self.receptive_field = self.layer_num * (kernel_size - 1) + 1

        for i in range(1):
            if dl_exp > 1:
                rf_size_i = int(
                    1 + i * (kernel_size - 1) * (dl_exp ** self.layer_num - 1) / (
                            dl_exp - 1))
            else:
                rf_size_i = i * self.layer_num * (kernel_size - 1) + 1
            new_dilation = 1
            for j in range(1, self.layer_num + 1):
                if dl_exp > 1:
                    rf_size_j = int(
                        rf_size_i + (kernel_size - 1) * (dl_exp ** j - 1) / (dl_exp - 1))
                else:
                    rf_size_j = rf_size_i + j * (kernel_size - 1)

                self.filter_conv.append(
                    DilatedInceptionLayer(residual_channels, conv_channels, dl_factor=new_dilation))
                self.gate_conv.append(
                    DilatedInceptionLayer(residual_channels, conv_channels, dl_factor=new_dilation))

                self.residual_conv.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=residual_channels,
                                                    kernel_size=(1, 1)))
                if self.window_size > self.receptive_field:
                    self.skip_conv.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=skip_channels,
                                                    kernel_size=(1, self.window_size - rf_size_j + 1)))
                else:
                    self.skip_conv.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=skip_channels,
                                                    kernel_size=(1, self.receptive_field - rf_size_j + 1)))

                if self.use_gcn:
                    self.gconv1.append(
                        MixHopLayer(conv_channels, residual_channels, mix_hop_depth, prop_alpha))
                    self.gconv2.append(
                        MixHopLayer(conv_channels, residual_channels, mix_hop_depth, prop_alpha))

                if self.window_size > self.receptive_field:
                    self.norm.append(LayerNorm((residual_channels, node_num, self.window_size - rf_size_j + 1),
                                               elementwise_affine=layer_norm_affline))
                else:
                    self.norm.append(LayerNorm((residual_channels, node_num, self.receptive_field - rf_size_j + 1),
                                               elementwise_affine=layer_norm_affline))

                new_dilation *= dl_exp

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 1),
                                    bias=True)
        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=horizon_size,
                                    kernel_size=(1, 1),
                                    bias=True)
        if self.window_size > self.receptive_field:
            self.skip0 = nn.Conv2d(in_channels=feature_num, out_channels=skip_channels,
                                   kernel_size=(1, self.window_size),
                                   bias=True)
            self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels,
                                   kernel_size=(1, self.window_size - self.receptive_field + 1), bias=True)

        else:
            self.skip0 = nn.Conv2d(in_channels=feature_num, out_channels=skip_channels,
                                   kernel_size=(1, self.receptive_field), bias=True)
            self.skipE = nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, 1),
                                   bias=True)

        self.indices = torch.arange(self.node_num).to(device)

        # 保存邻接矩阵
        self.save_adj = save_adj

        # 注意力矩阵生成方式
        if self.adj_method == 'embedding':
            ...
        elif self.adj_method == 'attention':
            self.latent_correlation = GetAttMatrix(
                series_num=node_num,
                window_size=window_size
            )
        elif self.adj_method == 'attention_v2':
            self.latent_correlation = GetAttMatrixV2(
                series_num=node_num,
                window_size=window_size,
                feature_num=feature_num,  # 若 input 是 [B, C, N, T]，这里传 C；若你只喂第0通道就传 None
                K=4,
                # K=node_num,
                tau=0.7,
                # tau=1,
                sparsify="topk",  # 也可 "sparsemax" / "none"
                # sparsify='none',
                topk=top_k,  # 复用你的 k
                add_self_loop=True,
                symmetrize=True,
                normalize="sym",
                # add_self_loop=False,
                # symmetrize=False,
                # normalize='none',
                ema_momentum=0.95,
                use_ema_during_train=False,
                device=device
            )
        else:
            raise ValueError('adj_method must be "attention" or "attention_v2"!!!')

    def forward(self, input_m: torch.tensor, indices=None):
        """
        Forward propagation function.
        @param input_m: The input matrix made from dataloader.
                        The shape is [batch_size, feature_num, node_num, window_size].
        @param indices: Maybe The model will be inputted the sub-graph's information.
        @return:
        """
        # ======================================  0. Check the Input.  ======================================
        assert input_m.size(3) == self.window_size, 'The input_m.size(3) is not equal to model.window_size!'

        if self.window_size < self.receptive_field:  # [batch_size, feature_num, node_num, window_size(receptive_field)]
            input_m = nn.functional.pad(input_m, (self.receptive_field - self.window_size, 0, 0, 0))

        # ================================  1. Create Adjacency Matrices.  ==================================
        # Whether to use the GCN layer.
        if self.adj_method == 'embedding':  # # [node_num, node_num], node_num = len(indices)
            if self.pd_a is not None:  # If there is a predefined adjacency matrices.
                adj_m = self.pd_a  # adj_m is an adjacency matrices without self-loop.
                adj_m_save = adj_m
            else:
                # if indices is None:
                #     adj_m, adj_m_save = self.create_adj_m(self.indices)
                # else:
                #     adj_m, adj_m_save = self.create_adj_m(indices)
                adj_m, adj_m_save = self.create_adj_m(self.indices) if indices is None else self.create_adj_m(indices)
        elif self.adj_method == 'attention':
            _, adj_m = self.latent_correlation(input_m[:, 0, :, :].permute(0, 2, 1).contiguous())
            adj_m_save = adj_m
        elif self.adj_method == 'attention_v2':
            mul_l, adj_m = self.latent_correlation(input_m)
            adj_m_save = adj_m
        else:
            raise ValueError('adj_method must be "embedding" or "attention"!!!')

        # ==============================  1. First 2D Convolutional Layer.  =================================
        # nn.Conv2d(in_channels=feature_num, out_channels=residual_channels, kernel_size=(1, 1))

        # nn.Conv2d: Input shape: [N, C_in, H_in, W_in], Output shape: [N, C_out, H_out, W_out]
        # H_out = (H_in + 2*padding[0] - dilation[0]*(kernel_size[0]-1)-1)/strid[0] + 1

        # Input: [batch_size, feature_num, node_num, window_size(receptive_field)]
        # H_in = (node_num + 0 - 1*(1-1)-1)/1 + 1 = node_num
        # Output: [batch_size, feature_num(residual_channels), node_num, window_size(receptive_field)].
        x = self.start_conv(input_m)

        # if torch.isnan(x.sum()).item():
        #     raise EnvironmentError("检测到 output_y.sum() 为 NaN: ", input_m.sum())

        # Skip Connections, the shape of skip is [batch_size, node_num, residual_channels, receptive_field].
        # nn.Conv2d(in_channels=feature_num, out_channels=skip_channels,
        #           kernel_size=(1, self.receptive_field), bias=True)
        # H_in = (receptive_field + 0 - 1*(receptive_field-1)-1)/1 + 1 = 1
        # Output: [batch_size, skip_channels, node_num, 1].
        skip = self.skip0(nn_f.dropout(input_m, self.drop_rate, training=self.training))

        # if torch.isnan(skip.sum()).item():
        #     raise EnvironmentError("检测到 output_y.sum() 为 NaN: ", input_m.sum())

        # =================================  1. TC Module and GC Module.  ===================================
        for i in range(self.layer_num):
            residual = x
            # 1.1 TC module.
            # The shape of filter_x and gate:
            # [batch_size, conv_channels, node_num, W_out], W_out = (window_size - dl_factor*(kern[-1]-1)-1)+1.
            filter_x = torch.tanh(self.filter_conv[i](x))  # Filter.
            gate = torch.sigmoid(self.gate_conv[i](x))  # The gate that control the flow of information.
            x = filter_x * gate

            x = nn_f.dropout(x, self.drop_rate, training=self.training)

            # 1.2 Skip Connections
            # nn.Conv2d(in_channels=conv_channels, out_channels=skip_channels,
            #           kernel_size=(1, self.window_size - rf_size_j + 1))
            # (W_out - 1*((self.window_size - rf_size_j + 1) - 1)-1)+1 = -dl_factor*(kern[-1]-1) + rf_size_j
            # [batch_size, skip_channels, node_num, 1]

            # s = x
            # s = self.skip_conv[i](s)
            # skip = s + skip
            skip += self.skip_conv[i](x)

            # 1.3 GC Module
            if self.use_gcn:
                # The shape of output x:
                # [batch_size, residual_channels, node_num, W_out], W_out = (window_size - dl_factor*(kern[-1]-1)-1)+1.
                # print(self.gconv1[i](x, adj_m), self.gconv2[i](x, adj_m.transpose(1, 0)))
                x = self.gconv1[i](x, adj_m) + self.gconv2[i](x, adj_m.transpose(1, 0))
            else:
                x = self.residual_conv[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            if indices is None:
                x = self.norm[i](x, self.indices)
            else:
                x = self.norm[i](x, indices)

        skip = self.skipE(x) + skip
        x = nn_f.relu(skip)
        x = nn_f.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)

        return x.transpose(1, 3), adj_m_save


if __name__ == '__main__':
    ...
