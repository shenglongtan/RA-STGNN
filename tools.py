#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import hues
import json
import torch
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from prettytable import PrettyTable
from typing import Union, List, Dict, Optional

ATTACK_EVENTS = [
    # (start, end, ["attack_points"...])
    # Attack 1
    (datetime(2017, 10, 9, 19, 25, 0), datetime(2017, 10, 9, 19, 50, 16), ["1_MV_001_STATUS"]),
    # datetime(year, month, day, hour, minute, second)
    # Attack 2
    (datetime(2017, 10, 10, 10, 24, 10), datetime(2017, 10, 10, 10, 34, 0), ["1_FIT_001_PV"]),
    # Attack 3
    (datetime(2017, 10, 10, 10, 55, 0), datetime(2017, 10, 10, 11, 24, 0), ["2_LT_002_PV"]),
    # Attack 4
    (datetime(2017, 10, 10, 11, 7, 46), datetime(2017, 10, 10, 11, 12, 15), ["1_AIT_001_PV"]),
    # Attack 5
    (datetime(2017, 10, 10, 11, 30, 40), datetime(2017, 10, 10, 11, 44, 50),
     ["2_MCV_101_CO", "2_MCV_201_CO", "2_MCV_301_CO", "2_MCV_401_CO", "2_MCV_501_CO", "2_MCV_601_CO"]),
    # Attack 6
    (datetime(2017, 10, 10, 13, 39, 30), datetime(2017, 10, 10, 13, 50, 40),
     ["2_MCV_101_CO", "2_MCV_201_CO", "1_AIT_002_PV", "2_MV_003_STATUS"]),
    # Attack 7
    (datetime(2017, 10, 10, 14, 48, 17), datetime(2017, 10, 10, 14, 59, 55), ["1_AIT_002_PV"]),
    # Attack 8
    (datetime(2017, 10, 10, 14, 53, 44), datetime(2017, 10, 10, 15, 0, 32), ["2_MV_003_STATUS"]),
    # Attack 9
    (datetime(2017, 10, 10, 17, 40, 0), datetime(2017, 10, 10, 17, 49, 40), ["2_MCV_007_CO"]),
    # Attack 10
    (datetime(2017, 10, 11, 10, 55, 0), datetime(2017, 10, 11, 10, 56, 27), ["1_P_005_STATUS", "1_P_006_STATUS"]),
    # Attack 11
    (datetime(2017, 10, 11, 11, 17, 54), datetime(2017, 10, 11, 11, 31, 20), ["1_MV_001_STATUS"]),
    # Attack 12
    (datetime(2017, 10, 11, 11, 36, 31), datetime(2017, 10, 11, 11, 47, 0), ["2_MCV_007_CO"]),
    # Attack 13
    (datetime(2017, 10, 11, 11, 59, 0), datetime(2017, 10, 11, 12, 5, 0), ["2_MCV_007_CO"]),
    # Attack 14
    (datetime(2017, 10, 11, 12, 7, 30), datetime(2017, 10, 11, 12, 10, 52), ["2_PIC_003_SP"]),
    # Attack 15
    (datetime(2017, 10, 11, 12, 16, 0), datetime(2017, 10, 11, 12, 25, 36), ["1_P_001_STATUS", "1_P_003_STATUS"]),
    # Attack 16
    (datetime(2017, 10, 11, 15, 26, 30), datetime(2017, 10, 11, 15, 37, 0), ["2_LT_002_PV"]),
]


def str_to_bool(input_s: str) -> bool:
    """
    Translates a string representation of boolean value to boolean value.
    @param input_s: The string of input.
    @return: The boolean value.
    """
    if isinstance(input_s, bool):
        return input_s
    else:
        if input_s.lower() in {'false', 'f', 'F', '0', 'no', 'n'}:
            return False
        elif input_s.lower() in {'true', 't', 'T', '1', 'yes', 'y'}:
            return True
        else:
            raise ValueError(f'{input_s} is not a valid boolean value')


def get_input_paras():
    """
    Get input parameters from command line with dynamic model-specific arguments.
    Returns:
        Parsed arguments as a dictionary (or argparse.Namespace if preferred).
    """
    # --- Stage 1: Only parse --model to determine which model is selected ---
    stage1_parser = argparse.ArgumentParser(add_help=False)  # Disable help to avoid conflict
    stage1_parser.add_argument('--model', type=str, required=True, choices=['MTGNN'],  # Enforce valid models
                               help='Model to use (MTGNN).')
    model_args, _ = stage1_parser.parse_known_args()  # Ignore other unknown args

    # --- Stage 2: Full parser with model-specific arguments ---
    parser = argparse.ArgumentParser(description=f'[{model_args.model}] is Selected.')

    # System parameters.
    parser.add_argument('--model', type=str, default=model_args.model, help='Which model to use.')
    parser.add_argument('--seed', type=int, default=None, help='random seed')

    # Model initialization parameters.
    parser.add_argument('--data_path', type=str, default='./Data/METR-LA', help='Input data path.')
    parser.add_argument('--repeat_exp_num', type=int, default=1, help='The number of repeat the experiment.')
    parser.add_argument('--epoch_num', type=int, default=100, help='The number of epochs.')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size.')
    parser.add_argument('--adj_data', type=str, default=None, help='Adjacency matrices data path.')
    parser.add_argument('--node_feature', type=str, default=None,
                        help='whether to load static feature')
    # If --data_path is a file, you must input window_size and horizon_size
    parser.add_argument('--window_size', type=int, default=None,
                        help='If --data_path is a file, you must input window_size.')
    parser.add_argument('--horizon_size', type=int, default=None,
                        help='If --data_path is a file, you must input horizon_size.')
    parser.add_argument('--ebd_num', type=int, default=40,
                        help='The dimension in randomly initialized node embeddings.')
    parser.add_argument('--top_k', type=int, default=0,
                        help='The number of top_k means returning the index of the top-k largest values of a vector.')
    parser.add_argument('--feature_num', type=int, default=2, help='Tne number of features.')
    parser.add_argument('--drop_rate', type=float, default=0.3, help='dropout rate')
    parser.add_argument('--dl_exp', type=int, default=1, help='dilation exponential')

    # Training parameters.
    parser.add_argument('--cl', type=str_to_bool, default=True, help='whether to do curriculum learning')
    parser.add_argument('--shuffle_num', type=int, default=100, help='control the node permutation')
    parser.add_argument('--split_num', type=int, default=1, help='number of splits for graphs')
    parser.add_argument('--cl_update_num', type=int, default=2500,
                        help='The epoch number of update predict step in curriculum learning')
    parser.add_argument('--tanh_alpha', type=float, default=3, help='Saturation ratio in graph construction.')
    parser.add_argument('--gd_clip', type=int, default=5, help='Whether to perform gradient clipping')

    # Save parameters.
    parser.add_argument('--save', type=str, default='./Save/', help='model save path')
    parser.add_argument('--save_pred_result', type=str_to_bool, default=False,
                        help='whether to save prediction results')
    parser.add_argument('--save_adj', type=str_to_bool, default=False,
                        help='whether to save adjacency matrices in STGNN')
    parser.add_argument('--wandb', type=str_to_bool, default=False,
                        help='whether to use wandb.')

    # ===== Model-Specific Arguments =====
    if model_args.model == 'MTGNN':
        # 模型初始化参数
        parser.add_argument('--mix_hop_depth', type=int, default=2,
                            help='The depth of graph convolution and mix-hop propagation layer(Figure 4 in the paper).')
        parser.add_argument('--prop_alpha', type=float, default=0.05, help='prop alpha')

        # 训练参数
        parser.add_argument('--conv_channels', type=int, default=32, help='convolution channels')
        parser.add_argument('--residual_channels', type=int, default=32, help='residual channels')
        parser.add_argument('--skip_channels', type=int, default=64, help='skip channels')
        parser.add_argument('--end_channels', type=int, default=128, help='end channels')
        parser.add_argument('--layer_num', type=int, default=3, help='number of layers')
        parser.add_argument('--opt_lr', type=float, default=0.001, help='The learning rate value of optimizer')
        parser.add_argument('--opt_wd', type=float, default=0.0001, help='The weight decay value of optimizer')
        parser.add_argument('--adj_method', type=str, default='embedding',
                            help='The way to get the relationship matrix.')
        parser.add_argument('--use_ae', type=str_to_bool, default=False,
                    help='whether to use window autoencoder for joint training')
        parser.add_argument('--ae_beta', type=float, default=0.2,
                    help='weight for reconstruction loss')
        parser.add_argument('--ae_lambda', type=float, default=0.5,
                    help='weight for generated-window reconstruction loss')
        parser.add_argument('--ae_channels', type=int, default=32,
                    help='hidden channels for autoencoder')

    # --- Parse and Return ---
    return parser.parse_args()  # Return as dict (or return args directly if preferred)


def plt_loss(df: pd.DataFrame, df_valid: pd.DataFrame, save_path: str = None, show: bool = False):
    """
    Plot error visualization.
    @param df: Input DataFrame.
    @param df_valid: Input DataFrame.
    @param save_path: The path to save the plot.
    @param show: Whether to show the plot.
    @return: Plot figure.
    """
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({
        'font.size': 20,
        'font.family': ['Times New Roman', 'SimSun']
    })

    x = [i + 1 for i in range(df.shape[0])]

    plt.gca().set_prop_cycle(None)  # 重置颜色循环器
    for i in range(df.shape[1]):
        plt.plot(x, df.iloc[:, i], label=f'Train [{i}]')

    plt.gca().set_prop_cycle(None)  # 再次重置颜色循环器
    for i in range(df.shape[1]):
        plt.plot(x, df_valid.iloc[:, i], ls='-.', label=f'Valid [{i}]')
        # plt.scatter(x, df.iloc[:, i])

    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.6))

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

    if show:
        plt.show()  # 显示图形窗口


def plt_box(df: pd.DataFrame, which: str = 'MAPE', save_path: str = None, show: bool = False):
    which = which.upper()
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({
        'font.size': 20,
        'font.family': ['Times New Roman', 'SimSun']
    })

    plt_df = df[df['Type'] == which].iloc[:, 2:].T
    x = [i + 1 for i in range(plt_df.shape[0])]
    l_mean = plt_df.mean(axis=1)

    plt.plot(x, l_mean, label='Mean')
    plt.scatter(x, l_mean)

    # 绘制每一行的箱型图
    for i in range(len(plt_df)):
        plt.boxplot(
            plt_df.iloc[i, :],
            positions=[i + 1],
            widths=0.6,
            boxprops=dict(color='blue', linewidth=1),
            # whiskerprops=dict(color='green', linewidth=2),
            capprops=dict(color='green', linewidth=2),
            # flierprops=dict(marker='*', color='orange', alpha=0.5),
            medianprops=dict(color='red', linewidth=1)
        )

    plt.xticks(ticks=x)
    plt.xlabel('Horizon step')
    plt.ylabel(which)
    # plt.legend()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

    if show:
        plt.show()  # 显示图形窗口


def save_path(*paths):
    """
    Create the path to save the file.
    @param paths: Folders of different levels.
    @return: The str type of the file path.
    """
    cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_folder = 'D:/Code/STGNN/Export/'
    path_l = [root_folder] + list(paths)
    path_l[-1] = f'[{cur_time}]_{path_l[-1]}'
    check_folder(os.path.join(*path_l[:-1]))  # check whether the folder is exist.
    return os.path.join(*path_l)


def load_pickle(pickle_file):
    try:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError as e:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print('Unable to load data ', pickle_file, ':', e)
        raise
    return pickle_data


def load_adj(pkl_filename):
    _, _, adj = load_pickle(pkl_filename)
    return adj


def load_node_feature(path):
    if path is not None:
        with open(path) as fi:
            x = []
            for idx, li in enumerate(fi):
                if idx == 0:
                    continue  # Skip the header line
                li = li.strip()
                li = li.split(",")
                e = [float(t) for t in li[2:]]
                x.append(e)
            x = np.array(x)
            mean = np.mean(x, axis=0)
            std = np.std(x, axis=0)
            z = torch.tensor((x - mean) / std, dtype=torch.float)
        return z
    else:
        return None


def to_pickle(obj: Union[List, Dict], path: str):
    """
    Saving the object to a pickle file.
    @param obj: The object to be saved.
    @param path: The path to save the object.
    """
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def get_save_path(*paths):
    """
    Create the path to save the file.
    @param paths: Folders of different levels.
    @return: The str type of the file path.
    """
    cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_folder = './Export/'
    path_l = [root_folder] + list(paths)
    path_l[-1] = f'[{cur_time}]_{path_l[-1]}'
    check_folder(os.path.join(*path_l[:-1]))  # check whether the folder is exist.
    return os.path.join(*path_l)


# def masked_mse(pred_y, true_y, null_val=0):
#     mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)
#     mask = mask.float()
#     mask /= torch.mean(mask)
#     mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
#     loss = (pred_y - true_y) ** 2
#     loss = loss * mask
#     loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
#     return torch.mean(loss)
def masked_mse(pred_y, true_y, null_val=0):
    # 确保null_val为浮点数
    null_val = float(null_val)

    # 创建掩码
    mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)
    mask = mask.float()

    # 处理全掩码为0的情况
    if torch.sum(mask) == 0:
        return torch.tensor(0.0, device=pred_y.device)

    # 归一化掩码（避免除零）
    mask_mean = torch.mean(mask)
    mask = mask / mask_mean if mask_mean > 0 else mask

    # 计算MSE
    loss = (pred_y - true_y) ** 2
    loss = loss * mask

    return torch.mean(loss)


def masked_r2(pred_y, true_y, null_val=0):
    """
    计算带掩码的R²指标，忽略指定的缺失值。

    参数：
    - pred_y: 预测值 (torch.Tensor)
    - true_y: 真实值 (torch.Tensor)
    - null_val: 指定的缺失值 (默认: np.nan)

    返回：
    - r2: R²指标 (torch.Tensor)
    """
    # 创建掩码，忽略缺失值或指定的 null_val
    if np.isnan(null_val):
        mask = ~torch.isnan(true_y)
    else:
        mask = (true_y != null_val)

    mask = mask.float()

    # 规范化掩码，使其均值为1，避免影响损失
    mask_mean = torch.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    else:
        mask = torch.zeros_like(mask)

    # 处理掩码中的NaN值
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)

    # 替换被掩盖的真实值为0，避免NaN的传播
    masked_true_y = torch.where(mask > 0, true_y, torch.tensor(0.0, device=true_y.device))

    # 计算平方残差的和
    ss_res = torch.sum(((masked_true_y - pred_y) ** 2) * mask)

    # 计算目标值的均值（考虑掩码）
    mean_true_y = torch.sum(masked_true_y * mask) / torch.sum(mask)

    # 计算总平方和
    ss_tot = torch.sum(((masked_true_y - mean_true_y) ** 2) * mask)

    # 将 ss_tot 转换为标量
    ss_tot_value = ss_tot.item()

    # 计算 R²，避免除以零
    if ss_tot_value != 0:
        r2 = 1 - ss_res / ss_tot
    else:
        r2 = torch.tensor(1.0, device=pred_y.device)

    return r2


def masked_rmse(pred_y, true_y, null_val=0):
    return torch.sqrt(masked_mse(pred_y=pred_y, true_y=true_y, null_val=null_val))


def masked_mae(pred_y, true_y, null_val=0):
    # 得到非缺失值的Mask.
    mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)
    # 将Mask转化为1(非缺失值), 0(缺失值).
    mask = mask.float()
    mask /= torch.mean(mask)

    # 这一行的代码其实是考虑了一种特殊情况: 如果true_y全为NAN(那么上一步torch.mean(mask)的结果就是0, 不能被除去).
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(pred_y - true_y)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mape(pred_y, true_y, null_val=0):
    mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)

    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    # loss = torch.abs(pred_y - true_y) / (true_y + 1e-8)
    loss = torch.abs(pred_y - true_y) / (torch.abs(pred_y) + torch.abs(true_y) + 1e-8)

    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def calc_error(pred, real, null_val=0):
    mae = masked_mae(pred, real, null_val).item()
    mape = masked_mape(pred, real, null_val).item()
    rmse = masked_rmse(pred, real, null_val).item()
    r_2 = masked_r2(pred, real, null_val).item()
    return np.round(mae, 4), np.round(mape, 4), np.round(rmse, 4), np.round(r_2, 4)


def set_random_seed(seed: int = None):
    """
    Set random seed for reproducibility.
    :param seed: Random seed number.
    """
    if seed is not None:
        print(f'Set Random Seed: {seed}.')
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(seed)


def get_adj_m(adj_data_path: str, node_num: int, device: torch.device) -> Optional[torch.Tensor]:
    """
    Get adjacency matrix from input file path.
    :param adj_data_path: File path of adjacency matrix.
    :param node_num: The number of nodes.
    :param device: The device wanted to use for training.
    :return: Adjacency matrix or None.
    """
    if adj_data_path is not None:
        pd_a = load_adj(adj_data_path)
        # Why using "- torch.eye(args.node_num)" in here? Because The pd_a is an adjacency matrices with self-loop.
        pd_a = torch.tensor(pd_a) - torch.eye(node_num)
        pd_a = pd_a.to(device)
    else:
        return None


def test_model(loader, true_y, scalers, model, device):
    """
    Test model's ability.
    :param loader: DataLoader.
    :param true_y: Ture values of y.
    :param scalers: Standard scalers.
    :param model: Trained model.
    :param device: The device to use.
    :return:
        A tuple containing:
        - Errors (calculated using the `clac_error` function) between the predicted and true values.
        - `true_y`: The ground truth values after being moved to the specified device.
        - `pred_y`: The predicted values after being processed by the model and inverse-transformed by the scaler.
    """
    pred_y = []
    # The shape of true_y: [sample_num, horizon_step, node_num, feature_num]
    #                    → [sample_num, feature_num, node_num, horizon_step]
    #                    → [sample_num, node_num, horizon_step]
    true_y = torch.Tensor(true_y).transpose(1, 3)[:, 0, :, :].to(device)

    # 用于保存每个时间步的关系矩阵
    dynamic_graph_history = []

    for i, (x, y) in enumerate(loader.get_iterator()):
        input_x = torch.Tensor(x).transpose(1, 3).to(device)
        with torch.no_grad():
            output_y, _ = model(input_x)  # [batch_size, 1, node_num, horizon_size]

        pred_y.append(output_y.squeeze())  # [batch_size, node_num, horizon_size]

        # 保存动态的图结构（如果 `model.graph_history` 已经动态更新）
        if hasattr(model, 'graph_history'):
            dynamic_graph_history.append(model.graph_history)

    # [min(pred_y.size(0), true_y.size(0)), node_num, horizon_size]
    pred_y = torch.cat(pred_y, dim=0)[:true_y.size(0), ...]

    if scalers is not None:
        pred_y = scalers.inverse_transform(pred_y)
        true_y = scalers.inverse_transform(true_y)

    return calc_error(pred_y, true_y), true_y, pred_y, dynamic_graph_history


def save_args_to_json(args, file_path):
    args_dict = vars(args)
    with open(file_path, 'w') as json_file:
        json.dump(args_dict, json_file, indent=4)


def calc_error_02(pred, real):
    """
    计算预测值和真实值之间的 MAE、MAPE、RMSE 和 R²。

    参数:
    pred (torch.Tensor): 模型预测值，张量类型。
    real (torch.Tensor): 真实值，张量类型。

    返回:
    tuple: 包含 MAE、MAPE、RMSE 和 R² 的元组，均四舍五入到小数点后四位。
    """
    # 计算 MAE
    mae = torch.mean(torch.abs(pred - real)).item()

    # 计算 MAPE
    # 为避免除以零的情况，通常会在计算前对真实值进行处理
    epsilon = 1e-10
    mape = torch.mean(torch.abs((real - pred) / (real + epsilon))).item() * 100

    # 计算 RMSE
    rmse = torch.sqrt(torch.mean((pred - real) ** 2)).item()

    # 计算 R²
    ss_res = torch.sum((real - pred) ** 2).item()
    ss_tot = torch.sum((real - torch.mean(real)) ** 2).item()
    r_2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

    # 返回四舍五入后的结果
    return round(mae, 4), round(mape, 4), round(rmse, 4), round(r_2, 4)


class CustomScaler:
    """
    自定义归一化对象
    """

    def __init__(self, train_data: np.ndarray, use_one: bool = False):
        """
        类对象初始化函数
        :param train_data: 训练数据(计算平均值和方差), 形状为 [sample_num, node_num].
        """
        if not isinstance(train_data, np.ndarray) or train_data.ndim != 2:
            raise TypeError("train_data 必须是一个形状为 [sample_num, node_num] 的 NumPy 数组!!!")

        self.use_one = use_one
        if self.use_one:
            # 使用nanmean和nanstd忽略NaN值
            self.mean = np.nanmean(train_data)  # 全局均值（忽略NaN）
            self.std = np.nanstd(train_data)  # 全局标准差（忽略NaN）
        else:
            # 按列计算均值和标准差（忽略NaN）
            self.mean = np.nanmean(train_data, axis=0)  # 形状 [node_num]
            self.std = np.nanstd(train_data, axis=0)  # 形状 [node_num]

        # 检查标准差为零的列
        self.check_zero_std()

    def check_zero_std(self):
        """
        检查是否存在标准差为0的列, 如果有需要打印提示信息.
        """
        zero_std_cols = np.where(self.std == 0)[0]
        if len(zero_std_cols) > 0:
            # 如果有标准差为零的列，给用户提示
            print(f"请注意以下列的标准差为零:")
            for col in zero_std_cols:
                print(f"列 [{col}] 标准差为零, 所有值相同.")

            # 可以选择将标准差为零的列直接设置为 1.0，以避免除零错误
            self.std[zero_std_cols] = 1.0

    def transform(self, data):
        """
        对输入数据进行标准化.
        :param data: (np.ndarray 或 torch.Tensor): 需要标准化的数据。
                - 如果是 NumPy 数组，形状为 [n, node_num]
                - 如果是 PyTorch 张量，形状为 [batch, node_num, features] 或 [batch, channels, node_num, features]
        :return: 标准化后的数据, 类型与输入相同.
        """
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("对于 NumPy 数组, 数据必须是二维的, 形状为 [sample_num, node_num]!")
            return (data - self.mean) / self.std

        elif isinstance(data, torch.Tensor):
            if data.dim() == 3:
                # 形状为 [batch, node_num, features]
                # 扩展维度以便广播
                mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device).view(1, -1, 1)  # [1, node_num, 1]
                std = torch.tensor(self.std, dtype=data.dtype, device=data.device).view(1, -1, 1)  # [1, node_num, 1]
                return (data - mean) / std

            elif data.dim() == 4:
                # 形状为 [batch, channels, node_num, features]
                mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device).view(1, 1, -1,
                                                                                          1)  # [1, 1, node_num, 1]
                std = torch.tensor(self.std, dtype=data.dtype, device=data.device).view(1, 1, -1,
                                                                                        1)  # [1, 1, node_num, 1]
                return (data - mean) / std

            else:
                raise ValueError(
                    "对于 PyTorch 张量, 数据必须是三维 [batch_size, node_num, feature_num] 或四维 [batch_size, channels, "
                    "node_num, feature_num].")

        else:
            raise TypeError("数据类型不支持, 仅支持 NumPy 数组和 PyTorch 张量!")

    def inverse_transform(self, data):
        """
        对输入数据进行反标准化，支持以下形状：
        - 3D Tensor: [sample_num, node_num, horizon_step] → 每个节点独立反归一化
        - 4D Tensor: [sample_num, 1, node_num, horizon_step] → 仅对第4维的第一个特征反归一化
        """
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("NumPy 数组必须是二维 [samples, num_nodes]!")
            return data * self.std + self.mean

        elif isinstance(data, torch.Tensor):
            # 将 mean/std 转为与输入设备一致的 Tensor
            mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device, requires_grad=False)
            std = torch.tensor(self.std, dtype=data.dtype, device=data.device, requires_grad=False)
            # zero_mask = (data == 0)
            if data.dim() == 3:
                data = data * std.view(1, -1, 1) + mean.view(1, -1, 1)
                # data[zero_mask] = 0
                return data
            elif data.dim() == 4:
                # 直接对 data 的部分进行反归一化（保持计算图）
                data[:, 0:1, :, :] = data[:, 0:1, :, :] * std.view(1, 1, -1, 1) + mean.view(1, 1, -1, 1)
                # data[zero_mask] = 0
                return data
                # data[:, 0, :, :] = data[:, 0, :, :] * std.view(1, 1, -1, 1) + mean.view(1, 1, -1, 1)
                # return data  # 直接返回修改后的原始张量
            else:
                raise ValueError("PyTorch 张量必须是3D或4D!")

        else:
            raise TypeError("仅支持 NumPy 数组或 PyTorch 张量!")


def create_loss_df(run_num, loss_l, train_loss_df):
    add_num = abs(len(loss_l) - train_loss_df.shape[0])
    if len(loss_l) > train_loss_df.shape[0]:
        # 计算需要增加的行数，并添加 NaN
        train_loss_df = pd.concat([
            train_loss_df,
            pd.DataFrame(np.nan, index=range(add_num), columns=train_loss_df.columns)
        ],
            ignore_index=True)
    else:
        loss_l.extend([np.nan] * add_num)
    train_loss_df[run_num] = loss_l
    return train_loss_df


def downsample_block(_df: pd.DataFrame, cont_cols, status_cols, sec: int) -> pd.DataFrame:
    _df = _df.copy()
    _df = _df.set_index("Timestamp")

    # pandas resample 聚合
    agg_dict = {}
    for c in cont_cols:
        agg_dict[c] = "mean"
    for c in status_cols:
        agg_dict[c] = "last"

    # 标签列聚合方式
    agg_dict["Train"] = "last"
    agg_dict["Attack"] = "max"

    _df = _df.resample(f"{sec}s").agg(agg_dict)

    # resample 后可能产生全空窗口，丢掉
    _df = _df.dropna(how="all")

    # Train/Attack 强制转 int（避免 float）
    _df["Train"] = _df["Train"].ffill().fillna(0).astype(int)
    _df["Attack"] = _df["Attack"].fillna(0).astype(int)

    # 还原 Timestamp 为普通列
    _df = _df.reset_index()
    return _df


def df_to_pt(df: pd.DataFrame) -> PrettyTable:
    """
    Convert a pandas DataFrame to a PrettyTable.
    :param df: The DataFrame to be converted.
    Returns: PrettyTable: A PrettyTable object representing the DataFrame.
    """
    table = PrettyTable()
    table.field_names = df.columns.tolist()
    for index, row in df.iterrows():
        table.add_row(row.tolist())
    return table


def check_folder(save_file: str):
    """
    检查给定的路径是否存在, 如果不存在则创建它.
    :param save_file: 目标路径(文件夹路径).
    """
    if not os.path.exists(save_file):
        os.makedirs(save_file)
        hues.info(f"Successfully Created the folder: ['{save_file}'].")


def plot_loss(loss_l: list):
    """
    Loss visualization.
    """
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({
        'font.size': 20,
        'font.family': ['Times New Roman', 'SimSun']
    })

    plt.plot(loss_l)

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.show()  # 显示图形窗口


def plt_error(df: pd.DataFrame, which: str = 'MAPE', save_path: str = None, show: bool = False):
    """
    Plot error visualization.
    @param df: Input DataFrame.
    @param which: Which error measure will plot to show.
    @param save_path: The path to save the plot.
    @param show: Whether to show the plot.
    @return: Plot figure.
    """
    which = which.upper()
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({
        'font.size': 20,
        'font.family': ['Times New Roman', 'SimSun']
    })

    plt_df = df[df['Type'] == which].iloc[:, 2:].T
    x = [i + 1 for i in range(plt_df.shape[0])]

    for i in range(plt_df.shape[1]):
        plt.plot(x, plt_df.iloc[:, i], label=f'Run [{i}]')
        plt.scatter(x, plt_df.iloc[:, i])

    plt.xticks(ticks=x)
    plt.xlabel('Horizon step')
    plt.ylabel(which)
    plt.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.6))

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

    if show:
        plt.show()  # 显示图形窗口


def plt_loss(df: pd.DataFrame, df_valid: pd.DataFrame, save_path: str = None, show: bool = False):
    """
    Plot error visualization.
    @param df: Input DataFrame.
    @param df_valid: Input DataFrame.
    @param save_path: The path to save the plot.
    @param show: Whether to show the plot.
    @return: Plot figure.
    """
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({
        'font.size': 20,
        'font.family': ['Times New Roman', 'SimSun']
    })

    x = [i + 1 for i in range(df.shape[0])]

    plt.gca().set_prop_cycle(None)  # 重置颜色循环器
    for i in range(df.shape[1]):
        plt.plot(x, df.iloc[:, i], label=f'Train [{i}]')

    plt.gca().set_prop_cycle(None)  # 再次重置颜色循环器
    for i in range(df.shape[1]):
        plt.plot(x, df_valid.iloc[:, i], ls='-.', label=f'Valid [{i}]')
        # plt.scatter(x, df.iloc[:, i])

    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.6))

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

    if show:
        plt.show()  # 显示图形窗口


def plt_box(df: pd.DataFrame, which: str = 'MAPE', save_path: str = None, show: bool = False):
    which = which.upper()
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({
        'font.size': 20,
        'font.family': ['Times New Roman', 'SimSun']
    })

    plt_df = df[df['Type'] == which].iloc[:, 2:].T
    x = [i + 1 for i in range(plt_df.shape[0])]
    l_mean = plt_df.mean(axis=1)

    plt.plot(x, l_mean, label='Mean')
    plt.scatter(x, l_mean)

    # 绘制每一行的箱型图
    for i in range(len(plt_df)):
        plt.boxplot(
            plt_df.iloc[i, :],
            positions=[i + 1],
            widths=0.6,
            boxprops=dict(color='blue', linewidth=1),
            # whiskerprops=dict(color='green', linewidth=2),
            capprops=dict(color='green', linewidth=2),
            # flierprops=dict(marker='*', color='orange', alpha=0.5),
            medianprops=dict(color='red', linewidth=1)
        )

    plt.xticks(ticks=x)
    plt.xlabel('Horizon step')
    plt.ylabel(which)
    # plt.legend()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)

    if show:
        plt.show()  # 显示图形窗口


def save_path(*paths):
    """
    Create the path to save the file.
    @param paths: Folders of different levels.
    @return: The str type of the file path.
    """
    cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_folder = 'D:/Code/STGNN/Export/'
    path_l = [root_folder] + list(paths)
    path_l[-1] = f'[{cur_time}]_{path_l[-1]}'
    check_folder(os.path.join(*path_l[:-1]))  # check whether the folder is exist.
    return os.path.join(*path_l)


def load_pickle(pickle_file):
    try:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError as e:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print('Unable to load data ', pickle_file, ':', e)
        raise
    return pickle_data


def load_adj(pkl_filename):
    _, _, adj = load_pickle(pkl_filename)
    return adj


def load_node_feature(path):
    if path is not None:
        with open(path) as fi:
            x = []
            for idx, li in enumerate(fi):
                if idx == 0:
                    continue  # Skip the header line
                li = li.strip()
                li = li.split(",")
                e = [float(t) for t in li[2:]]
                x.append(e)
            x = np.array(x)
            mean = np.mean(x, axis=0)
            std = np.std(x, axis=0)
            z = torch.tensor((x - mean) / std, dtype=torch.float)
        return z
    else:
        return None


def to_pickle(obj: Union[List, Dict], path: str):
    """
    Saving the object to a pickle file.
    @param obj: The object to be saved.
    @param path: The path to save the object.
    """
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def get_save_path(*paths):
    """
    Create the path to save the file.
    @param paths: Folders of different levels.
    @return: The str type of the file path.
    """
    cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_folder = './Export/'
    path_l = [root_folder] + list(paths)
    path_l[-1] = f'[{cur_time}]_{path_l[-1]}'
    check_folder(os.path.join(*path_l[:-1]))  # check whether the folder is exist.
    return os.path.join(*path_l)


# def masked_mse(pred_y, true_y, null_val=np.nan):
#     mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)
#     mask = mask.float()
#     mask /= torch.mean(mask)
#     mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
#     loss = (pred_y - true_y) ** 2
#     loss = loss * mask
#     loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
#     return torch.mean(loss)
def masked_mse(pred_y, true_y, null_val=np.nan):
    # 确保null_val为浮点数
    null_val = float(null_val)

    # 创建掩码
    mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)
    mask = mask.float()

    # 处理全掩码为0的情况
    if torch.sum(mask) == 0:
        return torch.tensor(0.0, device=pred_y.device)

    # 归一化掩码（避免除零）
    mask_mean = torch.mean(mask)
    mask = mask / mask_mean if mask_mean > 0 else mask

    # 计算MSE
    loss = (pred_y - true_y) ** 2
    loss = loss * mask

    return torch.mean(loss)


def masked_r2(pred_y, true_y, null_val=np.nan):
    """
    计算带掩码的R²指标，忽略指定的缺失值。

    参数：
    - pred_y: 预测值 (torch.Tensor)
    - true_y: 真实值 (torch.Tensor)
    - null_val: 指定的缺失值 (默认: np.nan)

    返回：
    - r2: R²指标 (torch.Tensor)
    """
    # 创建掩码，忽略缺失值或指定的 null_val
    if np.isnan(null_val):
        mask = ~torch.isnan(true_y)
    else:
        mask = (true_y != null_val)

    mask = mask.float()

    # 规范化掩码，使其均值为1，避免影响损失
    mask_mean = torch.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    else:
        mask = torch.zeros_like(mask)

    # 处理掩码中的NaN值
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)

    # 替换被掩盖的真实值为0，避免NaN的传播
    masked_true_y = torch.where(mask > 0, true_y, torch.tensor(0.0, device=true_y.device))

    # 计算平方残差的和
    ss_res = torch.sum(((masked_true_y - pred_y) ** 2) * mask)

    # 计算目标值的均值（考虑掩码）
    mean_true_y = torch.sum(masked_true_y * mask) / torch.sum(mask)

    # 计算总平方和
    ss_tot = torch.sum(((masked_true_y - mean_true_y) ** 2) * mask)

    # 将 ss_tot 转换为标量
    ss_tot_value = ss_tot.item()

    # 计算 R²，避免除以零
    if ss_tot_value != 0:
        r2 = 1 - ss_res / ss_tot
    else:
        r2 = torch.tensor(1.0, device=pred_y.device)

    return r2


def masked_rmse(pred_y, true_y, null_val=np.nan):
    return torch.sqrt(masked_mse(pred_y=pred_y, true_y=true_y, null_val=null_val))


def masked_mae(pred_y, true_y, null_val=np.nan):
    # 得到非缺失值的Mask.
    mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)
    # 将Mask转化为1(非缺失值), 0(缺失值).
    mask = mask.float()
    mask /= torch.mean(mask)

    # 这一行的代码其实是考虑了一种特殊情况: 如果true_y全为NAN(那么上一步torch.mean(mask)的结果就是0, 不能被除去).
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(pred_y - true_y)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mape(pred_y, true_y, null_val=np.nan):
    mask = ~torch.isnan(true_y) if np.isnan(null_val) else (true_y != null_val)

    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    # loss = torch.abs(pred_y - true_y) / (true_y + 1e-8)
    loss = torch.abs(pred_y - true_y) / (torch.abs(pred_y) + torch.abs(true_y) + 1e-8)

    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def calc_error(pred, real, null_val=np.nan):
    mae = masked_mae(pred, real, null_val).item()
    mape = masked_mape(pred, real, null_val).item()
    rmse = masked_rmse(pred, real, null_val).item()
    r_2 = masked_r2(pred, real, null_val).item()
    return np.round(mae, 4), np.round(mape, 4), np.round(rmse, 4), np.round(r_2, 4)


def set_random_seed(seed: int = None):
    """
    Set random seed for reproducibility.
    :param seed: Random seed number.
    """
    if seed is not None:
        print(f'Set Random Seed: {seed}.')
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(seed)


def get_adj_m(adj_data_path: str, node_num: int, device: torch.device) -> Optional[torch.Tensor]:
    """
    Get adjacency matrix from input file path.
    :param adj_data_path: File path of adjacency matrix.
    :param node_num: The number of nodes.
    :param device: The device wanted to use for training.
    :return: Adjacency matrix or None.
    """
    if adj_data_path is not None:
        pd_a = load_adj(adj_data_path)
        # Why using "- torch.eye(args.node_num)" in here? Because The pd_a is an adjacency matrices with self-loop.
        pd_a = torch.tensor(pd_a) - torch.eye(node_num)
        pd_a = pd_a.to(device)
    else:
        return None


def test_model(loader, true_y, scalers, model, device):
    """
    Test model's ability.
    :param loader: DataLoader.
    :param true_y: Ture values of y.
    :param scalers: Standard scalers.
    :param model: Trained model.
    :param device: The device to use.
    :return:
        A tuple containing:
        - Errors (calculated using the `clac_error` function) between the predicted and true values.
        - `true_y`: The ground truth values after being moved to the specified device.
        - `pred_y`: The predicted values after being processed by the model and inverse-transformed by the scaler.
    """
    pred_y = []
    # The shape of true_y: [sample_num, horizon_step, node_num, feature_num]
    #                    → [sample_num, feature_num, node_num, horizon_step]
    #                    → [sample_num, node_num, horizon_step]
    true_y = torch.Tensor(true_y).transpose(1, 3)[:, 0, :, :].to(device)

    # 用于保存每个时间步的关系矩阵
    dynamic_graph_history = []

    for i, (x, y) in enumerate(loader.get_iterator()):
        input_x = torch.Tensor(x).transpose(1, 3).to(device)
        with torch.no_grad():
            output_y, _ = model(input_x)  # [batch_size, 1, node_num, horizon_size]

        pred_y.append(output_y.squeeze())  # [batch_size, node_num, horizon_size]

        # 保存动态的图结构（如果 `model.graph_history` 已经动态更新）
        if hasattr(model, 'graph_history'):
            dynamic_graph_history.append(model.graph_history)

    # [min(pred_y.size(0), true_y.size(0)), node_num, horizon_size]
    pred_y = torch.cat(pred_y, dim=0)[:true_y.size(0), ...]

    if scalers is not None:
        pred_y = scalers.inverse_transform(pred_y)
        true_y = scalers.inverse_transform(true_y)

    return calc_error(pred_y, true_y), true_y, pred_y, dynamic_graph_history


def save_args_to_json(args, file_path):
    args_dict = vars(args)
    with open(file_path, 'w') as json_file:
        json.dump(args_dict, json_file, indent=4)


def calc_error_02(pred, real):
    """
    计算预测值和真实值之间的 MAE、MAPE、RMSE 和 R²。

    参数:
    pred (torch.Tensor): 模型预测值，张量类型。
    real (torch.Tensor): 真实值，张量类型。

    返回:
    tuple: 包含 MAE、MAPE、RMSE 和 R² 的元组，均四舍五入到小数点后四位。
    """
    # 计算 MAE
    mae = torch.mean(torch.abs(pred - real)).item()

    # 计算 MAPE
    # 为避免除以零的情况，通常会在计算前对真实值进行处理
    epsilon = 1e-10
    mape = torch.mean(torch.abs((real - pred) / (real + epsilon))).item() * 100

    # 计算 RMSE
    rmse = torch.sqrt(torch.mean((pred - real) ** 2)).item()

    # 计算 R²
    ss_res = torch.sum((real - pred) ** 2).item()
    ss_tot = torch.sum((real - torch.mean(real)) ** 2).item()
    r_2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

    # 返回四舍五入后的结果
    return round(mae, 4), round(mape, 4), round(rmse, 4), round(r_2, 4)


class CustomScaler:
    """
    自定义归一化对象
    """

    def __init__(self, train_data: np.ndarray, use_one: bool = False):
        """
        类对象初始化函数
        :param train_data: 训练数据(计算平均值和方差), 形状为 [sample_num, node_num].
        """
        if not isinstance(train_data, np.ndarray) or train_data.ndim != 2:
            raise TypeError("train_data 必须是一个形状为 [sample_num, node_num] 的 NumPy 数组!!!")

        self.use_one = use_one
        if self.use_one:
            # 使用nanmean和nanstd忽略NaN值
            self.mean = np.nanmean(train_data)  # 全局均值（忽略NaN）
            self.std = np.nanstd(train_data)  # 全局标准差（忽略NaN）
        else:
            # 按列计算均值和标准差（忽略NaN）
            self.mean = np.nanmean(train_data, axis=0)  # 形状 [node_num]
            self.std = np.nanstd(train_data, axis=0)  # 形状 [node_num]

        # 检查标准差为零的列
        self.check_zero_std()

    def check_zero_std(self):
        """
        检查是否存在标准差为0的列, 如果有需要打印提示信息.
        """
        zero_std_cols = np.where(self.std == 0)[0]
        if len(zero_std_cols) > 0:
            # 如果有标准差为零的列，给用户提示
            print(f"请注意以下列的标准差为零:")
            for col in zero_std_cols:
                print(f"列 [{col}] 标准差为零, 所有值相同.")

            # 可以选择将标准差为零的列直接设置为 1.0，以避免除零错误
            self.std[zero_std_cols] = 1.0

    def transform(self, data):
        """
        对输入数据进行标准化.
        :param data: (np.ndarray 或 torch.Tensor): 需要标准化的数据。
                - 如果是 NumPy 数组，形状为 [n, node_num]
                - 如果是 PyTorch 张量，形状为 [batch, node_num, features] 或 [batch, channels, node_num, features]
        :return: 标准化后的数据, 类型与输入相同.
        """
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("对于 NumPy 数组, 数据必须是二维的, 形状为 [sample_num, node_num]!")
            return (data - self.mean) / self.std

        elif isinstance(data, torch.Tensor):
            if data.dim() == 3:
                # 形状为 [batch, node_num, features]
                # 扩展维度以便广播
                mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device).view(1, -1, 1)  # [1, node_num, 1]
                std = torch.tensor(self.std, dtype=data.dtype, device=data.device).view(1, -1, 1)  # [1, node_num, 1]
                return (data - mean) / std

            elif data.dim() == 4:
                # 形状为 [batch, channels, node_num, features]
                mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device).view(1, 1, -1,
                                                                                          1)  # [1, 1, node_num, 1]
                std = torch.tensor(self.std, dtype=data.dtype, device=data.device).view(1, 1, -1,
                                                                                        1)  # [1, 1, node_num, 1]
                return (data - mean) / std

            else:
                raise ValueError(
                    "对于 PyTorch 张量, 数据必须是三维 [batch_size, node_num, feature_num] 或四维 [batch_size, channels, "
                    "node_num, feature_num].")

        else:
            raise TypeError("数据类型不支持, 仅支持 NumPy 数组和 PyTorch 张量!")

    def inverse_transform(self, data):
        """
        对输入数据进行反标准化，支持以下形状：
        - 3D Tensor: [sample_num, node_num, horizon_step] → 每个节点独立反归一化
        - 4D Tensor: [sample_num, 1, node_num, horizon_step] → 仅对第4维的第一个特征反归一化
        """
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("NumPy 数组必须是二维 [samples, num_nodes]!")
            return data * self.std + self.mean

        elif isinstance(data, torch.Tensor):
            # 将 mean/std 转为与输入设备一致的 Tensor
            mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device, requires_grad=False)
            std = torch.tensor(self.std, dtype=data.dtype, device=data.device, requires_grad=False)
            # zero_mask = (data == 0)
            if data.dim() == 3:
                data = data * std.view(1, -1, 1) + mean.view(1, -1, 1)
                # data[zero_mask] = 0
                return data
            elif data.dim() == 4:
                # 直接对 data 的部分进行反归一化（保持计算图）
                data[:, 0:1, :, :] = data[:, 0:1, :, :] * std.view(1, 1, -1, 1) + mean.view(1, 1, -1, 1)
                # data[zero_mask] = 0
                return data
                # data[:, 0, :, :] = data[:, 0, :, :] * std.view(1, 1, -1, 1) + mean.view(1, 1, -1, 1)
                # return data  # 直接返回修改后的原始张量
            else:
                raise ValueError("PyTorch 张量必须是3D或4D!")

        else:
            raise TypeError("仅支持 NumPy 数组或 PyTorch 张量!")

    def inverse_transform_02(self, data):
        """
        对输入数据进行反标准化.
        :param data: (np.ndarray 或 torch.Tensor): 需要反标准化的数据.
                - 如果是 NumPy 数组, 形状为 [sample_num, node_num]
                - 如果是 PyTorch 张量, 形状为 [batch_size, node_num, feature_num] 或 [batch_size, channels, node_num, feature_num]
        :return: 反标准化后的数据, 类型与输入相同.
        """
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("对于 NumPy 数组, 数据必须是二维的, 形状为 [sample_num, node_num]!")
            return (data * self.std) + self.mean

        elif isinstance(data, torch.Tensor):
            if data.dim() == 3:
                # 形状为 [batch, node_num, features]
                mean = torch.tensor(self.mean, dtype=data.dtype, device=data.device).view(1, -1, 1)  # [1, node_num, 1]
                std = torch.tensor(self.std, dtype=data.dtype, device=data.device).view(1, -1, 1)  # [1, node_num, 1]
                return (data * std) + mean

            elif data.dim() == 4:
                # 形状为 [batch, channels, node_num, features]
                mean = torch.tensor(
                    self.mean,
                    dtype=data.dtype,
                    device=data.device
                ).view(1, 1, -1, 1)  # [1, 1, node_num, 1]
                std = torch.tensor(
                    self.std,
                    dtype=data.dtype,
                    device=data.device
                ).view(1, 1, -1, 1)  # [1, 1, node_num, 1]
                return (data * std) + mean
            else:
                raise ValueError(
                    "对于 PyTorch 张量, 数据必须是三维 [batch_size, node_num, feature_num] 或四维 [batch_size, channels, "
                    "node_num, feature_num].")

        else:
            raise TypeError("数据类型不支持, 仅支持 NumPy 数组和 PyTorch 张量!")

    def __len__(self):
        # 返回均值和标准差的长度，假设它们的长度是相等的
        return 1 if self.use_one else len(self.mean)


def create_loss_df(run_num, loss_l, train_loss_df):
    add_num = abs(len(loss_l) - train_loss_df.shape[0])
    if len(loss_l) > train_loss_df.shape[0]:
        # 计算需要增加的行数，并添加 NaN
        train_loss_df = pd.concat([
            train_loss_df,
            pd.DataFrame(np.nan, index=range(add_num), columns=train_loss_df.columns)
        ],
            ignore_index=True)
    else:
        loss_l.extend([np.nan] * add_num)
    train_loss_df[run_num] = loss_l
    return train_loss_df

if __name__ == '__main__':
    ...
