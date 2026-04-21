#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import hues
import torch
import numpy as np
import pandas as pd
import torch.optim as optim

from tqdm import tqdm
from datetime import datetime
from GNN.model import MTGNN
from GNN.trainer import Trainer as MTGNNTrainer
from GNN.ae import WindowAE
from data_loader import DataLoader, load_local_dataset
from tools import get_input_paras, load_adj, load_node_feature, get_save_path, to_pickle, calc_error, plt_error, \
    plt_loss, check_folder, set_random_seed, get_adj_m, test_model, plt_box, save_args_to_json, create_loss_df


def get_cq_corr(dt_name: str = 'CQ'):
    hues.info('加载皮尔逊相关性矩阵为关系矩阵.')
    df = None
    if dt_name == 'CQ':
        df = (
            (pd
             .read_pickle('./Data/WDNs.pickle')
             / 60)
            .resample('h').sum()
        )
    elif dt_name == 'Industry':
        df = pd.read_pickle('./Data/Industry.pkl').iloc[:, 1:-2]

    return df.corr().values


def get_cq_adj(self_loops=False, undirected=False):
    hues.info('加载邻接矩阵为关系矩阵.')
    edges = [(0, 4), (1, 4), (1, 5), (2, 0), (2, 1), (4, 3), (5, 8), (6, 5), (7, 5), (8, 4), (9, 0)]
    num_nodes = 10
    adj_m = np.zeros((num_nodes, num_nodes), dtype=int)

    # Populate the directed adjacency matrix
    for to_node, from_node in edges:
        adj_m[from_node][to_node] = 1

    # Create undirected adjacency matrix if required
    if undirected:
        adj_m = adj_m + adj_m.T
        adj_m[adj_m > 1] = 1  # Ensure values are binary

    if self_loops:
        np.fill_diagonal(adj_m, 1)

    return adj_m


def main(args):
    # 设置随机种子
    set_random_seed(args.seed)
    # Get computing devices (who will use CPUs if there are GPUs?).
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data(To determine whether a file path corresponds to a file or a folder).
    dataloader = load_local_dataset(args.data_path, args.batch_size, args.batch_size, args.batch_size, args.window_size,
                                    args.horizon_size)

    # 根据获取的数据形状, 对命令行参数进行修改, [batch_size, window_size, node_num, feature_num]
    _, args.window_size, args.node_num, args.feature_num = dataloader['train_loader'].get_x_shape()
    _, args.horizon_size, _, _ = dataloader['train_loader'].get_y_shape()

    # Get adjacency matrix from the file.
    pd_a = get_adj_m(args.adj_data, args.node_num, device)  # Self-learning matrix.
    # pd_a = torch.tensor(get_cq_adj(undirected=True)).to(device)  # Adjacency matrices.
    # pd_a = torch.tensor(get_cq_corr('CQ')).to(device,  # 'Industry'
    #                                                 dtype=torch.float32)  # Pearson correlation coefficient matrix.

    # The feature of node.
    node_feature = load_node_feature(args.node_feature)

    scalers = dataloader['scaler']
    scheduler = None
    if args.model == 'MTGNN':
        model = MTGNN(
            device=device,
            node_num=args.node_num,
            feature_num=args.feature_num,
            pd_a=pd_a,
            mix_hop_depth=args.mix_hop_depth,
            drop_rate=args.drop_rate,
            top_k=args.top_k,
            ebd_num=args.ebd_num,
            dl_exp=args.dl_exp,
            conv_channels=args.conv_channels,
            residual_channels=args.residual_channels,
            skip_channels=args.skip_channels,
            end_channels=args.end_channels,
            window_size=args.window_size,
            horizon_size=args.horizon_size,
            layer_num=args.layer_num,
            prop_alpha=args.prop_alpha,
            tanh_alpha=args.tanh_alpha,
            layer_norm_affline=True,
            node_feature=node_feature,
            save_adj=args.save_adj,
            adj_method=args.adj_method
        )

        ae_model = None
        if args.use_ae:
            ae_model = WindowAE(in_channels=1, hidden_channels=args.ae_channels)

        # Build model trainer.
        engine = MTGNNTrainer(
            model,
            args.horizon_size,
            scalers,
            device,
            ae_model=ae_model,
            use_ae=args.use_ae,
            ae_beta=args.ae_beta,
            ae_lambda=args.ae_lambda,
            cl=args.cl,
            cl_update_num=args.cl_update_num,
            gd_clip=args.gd_clip,
            opt_lr=args.opt_lr,
            opt_wd=args.opt_wd,
        )
    else:
        raise ValueError('Model type not supported!')

    hues.info('Inputting parameters:', args)

    # ======================================  1.Train  ======================================
    train_l, valid_l, = [], []  # 记录训练误差(是每一轮训练结束后, 在验证集上的误差)
    min_loss = np.inf  # 记录最小Loss值
    total_bt_num = args.epoch_num * dataloader['train_loader'].get_x_shape()[0]
    with tqdm(total=total_bt_num, desc="⏳️ Processing", ncols=100, unit="Batch") as pbar:
        for cur_epoch in range(args.epoch_num):
            dataloader['train_loader'].shuffle()  # 打乱训练数据集
            cur_train_l = []

            # ---- 本 epoch 的注意力累计器 ----
            if args.save_adj:
                A_sum = None
                A_cnt = 0

            for iter_num, (x, y) in enumerate(dataloader['train_loader'].get_iterator()):
                # The shape of x_i and y_i:
                # [batch_size, window_size, node_num, feature_num] → [batch_size, feature_num, node_num, window_size]
                input_x = torch.Tensor(x).transpose(1, 3).to(device)
                true_y = torch.Tensor(y).transpose(1, 3).to(device)

                if iter_num % args.shuffle_num == 0:  # 每经过多少个Epoch循环, 就将节点顺序冲洗打乱.
                    shuffle_i = np.random.default_rng(seed=cur_epoch * iter_num).permutation(args.node_num)

                sub_num = int(args.node_num / args.split_num)  # 分割子图的大小

                for j in range(args.split_num):  # 提取子图数据并进行训练
                    if j != args.split_num - 1:
                        node_id = shuffle_i[j * sub_num:(j + 1) * sub_num]
                    else:
                        node_id = shuffle_i[j * sub_num:]
                    node_id = torch.tensor(node_id, dtype=torch.long).to(device)

                    # The shape of split_x and split_y: [batch_size, feature_num, len(node_id), window_size].
                    split_x = input_x[:, :, node_id, :]
                    split_y = true_y[:, :, node_id, :]
                    # feature_num维度第一列是时间序列, 后面的都是特征, 并不需要进行Loss计算. 因此, split_y[:, 0, :, :].
                    errors, adj_m_save = engine.train(split_x, split_y[:, 0, :, :], node_id)

                    cur_train_l.append(errors)

                    # ---- 累计本 batch 的全图注意力 ----
                    if args.save_adj:
                        # 兼容有的实现可能返回 [B,N,N]：取 batch 均值；否则就是 [N,N]
                        A_b = adj_m_save.mean(dim=0) if adj_m_save.ndim == 3 else adj_m_save
                        A_b = A_b.detach()
                        if A_sum is None:
                            A_sum = A_b.clone()
                        else:
                            A_sum += A_b
                        A_cnt += 1

                pbar.update(1)

            errors_array = np.array(cur_train_l)
            mean_cur_loss = np.mean(errors_array[:, 0])

            train_l.append(mean_cur_loss)

            cur_valid_l = []
            for _, (x, y) in enumerate(dataloader['val_loader'].get_iterator()):
                input_x = torch.Tensor(x).transpose(1, 3).to(device)
                true_y = torch.Tensor(y).transpose(1, 3).to(device)
                errors = engine.eval(input_x, true_y[:, 0, :, :])
                cur_valid_l.append(errors)

            errors_array = np.array(cur_valid_l)
            mean_cur_loss = np.mean(errors_array[:, 0])

            valid_l.append(mean_cur_loss)

            # ---- 产出本 epoch 的全图注意力均值 ----
            if args.save_adj and (A_sum is not None and A_cnt > 0):
                A_epoch = (A_sum / A_cnt).detach().cpu()
                torch.save(A_epoch, os.path.join(args.save, f"AdjMatrix_epoch{cur_epoch:03d}.pt"))
                np.save(os.path.join(args.save, f"AdjMatrix_epoch{cur_epoch:03d}.npy"), A_epoch.numpy())

            if mean_cur_loss < min_loss:
                torch.save(engine.model.state_dict(), os.path.join(args.save, "model.pth"))
                if args.save_adj and A_sum is not None and A_cnt > 0:
                    torch.save(A_epoch, os.path.join(args.save, "AdjMatrix_best.pt"))
                    np.save(os.path.join(args.save, "AdjMatrix_best.npy"), A_epoch.numpy())
                min_loss = mean_cur_loss

    if args.save_adj:
        save_path = os.path.join(args.save, "AdjMatrix.pt")
        hues.success(f'保存关系矩阵至: [{save_path}].')
        torch.save(adj_m_save, save_path)

    # ======================================  2.Valid  ======================================
    ret_valid_error, _, _, _ = test_model(dataloader['val_loader'], dataloader['y_val'], scalers,
                                          engine.model,
                                          device)

    # ======================================  3.TEST  ======================================
    ret_test_error, true_y, pred_y, batch_graphs = test_model(dataloader['test_loader'], dataloader['y_test'], scalers,
                                                              engine.model,
                                                              device)

    # =============================  4.Horizon predict results  ============================
    horizon_test_error = []
    for hor_num in range(args.horizon_size):
        # The shape of cur_pred_y and cur_true_y: [sample_num, node_num, hor_num].
        cur_pred_y = pred_y[:, :, hor_num]
        cur_true_y = true_y[:, :, hor_num]

        #  Calculate the errors of predict.
        errors = calc_error(cur_pred_y, cur_true_y)
        horizon_test_error.append(errors)  # mae, mape, rmse

    if args.save_pred_result:
        np.save(os.path.join(args.save, 'y_true'), true_y.detach().cpu().numpy())
        np.save(os.path.join(args.save, 'y_pred'), pred_y.detach().cpu().numpy())

    return train_l, valid_l, ret_valid_error, ret_test_error, horizon_test_error


if __name__ == "__main__":
    hues.info("  Starting to train multi step model  ".center(100, '='))

    # 获取命令行参数
    args = get_input_paras()  # MTGNN

    task_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.save = os.path.join(args.save, task_name)
    root_save_dir = args.save
    check_folder(args.save)
    save_args_to_json(args, os.path.join(args.save, 'Parameters.json'))

    # The DataFrame to save result.
    res_df = pd.DataFrame()
    train_loss_df = pd.DataFrame()
    valid_loss_df = pd.DataFrame()
    ret_valid_error, ret_test_error = [], []

    for run_num in range(args.repeat_exp_num):
        try:
            hues.info(f"  Starting to run [{run_num}]...  ".center(100, '-'))

            args.save = os.path.join(root_save_dir, str(run_num))
            check_folder(args.save)

            # Starting model.
            loss_l, valid_l, v_error, t_error, horizon_error = main(args)
            ret_valid_error.append(v_error)
            ret_test_error.append(t_error)

            error_indices = ['MAE', 'MAPE', 'RMSE', 'R^2']
            cur_df = pd.DataFrame([
                [run_num for _ in range(len(error_indices))],
                error_indices
            ]).T
            cur_df = pd.concat([cur_df, pd.DataFrame(horizon_error).T], axis=1)
            res_df = pd.concat([res_df, cur_df])

            # Save Loss.
            train_loss_df = create_loss_df(run_num, loss_l, train_loss_df)
            valid_loss_df = create_loss_df(run_num, valid_l, valid_loss_df)

        except KeyboardInterrupt:
            hues.warn(f"  Training interrupted at run [{run_num}]. Exiting loop...  ".center(100, '='))
            break  # 跳出循环

    # Save results.
    res_df.columns = ['Run_Id', 'Type'] + [i + 1 for i in range(args.horizon_size)]
    res_df.to_pickle(os.path.join(root_save_dir, 'Result.pkl'))
    train_loss_df.to_pickle(os.path.join(root_save_dir, 'TrainLoss.pkl'))
    valid_loss_df.to_pickle(os.path.join(root_save_dir, 'ValidLoss.pkl'))
    to_pickle(ret_valid_error, os.path.join(root_save_dir, 'ValidError.pkl'))
    to_pickle(ret_test_error, os.path.join(root_save_dir, 'TestError.pkl'))

    # Plot error measures.
    plt_error(res_df, save_path=os.path.join(root_save_dir, f'[{args.model}]_Error.png'))
    plt_box(res_df, which='RMSE', save_path=os.path.join(root_save_dir, f'[{args.model}]_BoxRMSE.png'))
    plt_loss(train_loss_df, valid_loss_df, save_path=os.path.join(root_save_dir, f'[{args.model}]_Loss.png'))

    hues.success('  Done!  '.center(100, '='))
