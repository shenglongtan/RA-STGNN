#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import hues
import numpy as np
import pandas as pd
from datetime import datetime
from tools import CustomScaler
from typing import Tuple, Union


class DataMaker:
    """
    To create the data inputting the STGNN Model.
    """

    def __init__(self, file_path: str, window_size: int = 12, horizon_size: int = 12, flow_pred: bool = False,
                 hour_as_feature: bool = False, week_as_feature: bool = False, save: bool = True):
        """
        Class object initialization function.
        :param file_path: The path of the data file.
        :param flow_pred: Whether to use flow prediction or not.
        :param window_size: The window size of the train/valid/test data.
        :param horizon_size: The horizons size of the train/valid/test data.
        :param hour_as_feature: Whether to use hour as feature.
        :param week_as_feature: Whether to use week as feature.
        :param save: Whether to save the data.
        """
        self.file_path = file_path
        self.df = None
        self.flow_pred = flow_pred
        self.window_size = window_size
        self.horizon_size = horizon_size
        self.hour_as_feature = hour_as_feature
        self.week_as_feature = week_as_feature
        self.save = save
        self.output_dir = os.path.splitext(file_path)[0] + '_' + datetime.now().strftime(
            "%Y%m%d_%H%M%S") if save else None

    def run(self) -> Union[None, Tuple[np.array, np.array, np.array, np.array, np.array, np.array]]:
        """
        Entry function of the data maker.
        :return: (x_train, y_train, x_val, y_val, x_test, y_test)
                 The shape of x_train: [(len(df)-window_size-horizon_size)*0.7, window_size, node_num, feature_num].
                 The shape of y_train: [(len(df)-window_size-horizon_size)*0.7, window_size, node_num, feature_num].
                 The shape of x_val: [(len(df)-window_size-horizon_size)*0.2, window_size, node_num, feature_num].
                 The shape of y_val: [(len(df)-window_size-horizon_size)*0.2, window_size, node_num, feature_num].
                 The shape of x_test: [(len(df)-window_size-horizon_size)*0.1, window_size, node_num, feature_num].
                 The shape of y_test: [(len(df)-window_size-horizon_size)*0.1, window_size, node_num, feature_num].
        """
        hues.info("  Generating the Input data of Model  ".center(70, '='))
        self.df = self.get_df(self.file_path)

        df_train = self.df.iloc[:int(len(self.df) * .7)].copy()
        scalers = CustomScaler(df_train.values)

        # 0 is the latest observed sample.
        if self.flow_pred:
            x_offset = np.sort(np.array([-7 * 24, -3 * 24, -2 * 24, -1 * 24, -3, -2, -1]))
        else:
            x_offset = np.sort(
                np.concatenate((np.arange(-(self.window_size - 1), 1, 1),))
            )
        y_offset = np.sort(np.arange(1, (self.horizon_size + 1), 1))

        x, y = self.create_input_data(x_offset, y_offset)

        # Write the data into npz file.
        num_samples = x.shape[0]
        num_train = round(num_samples * 0.7)
        num_test = round(num_samples * 0.2)
        num_val = num_samples - num_train - num_test

        # train
        x_train, y_train = x[:num_train], y[:num_train]
        # val
        x_val, y_val = (
            x[num_train: num_train + num_val],
            y[num_train: num_train + num_val],
        )
        # test
        x_test, y_test = x[-num_test:], y[-num_test:]

        hues.info("  Done!!!  ".center(70, '='))
        if self.save:
            self.check_folder(self.output_dir)
            for cat in ["train", "val", "test"]:
                _x, _y = locals()["x_" + cat], locals()["y_" + cat]
                hues.info(cat, "x:", _x.shape, ", y:", _y.shape, '.')
                np.savez_compressed(
                    os.path.join(self.output_dir, "%s.npz" % cat),
                    x=_x,
                    y=_y
                )
            hues.success(f'The file was successfully written in: [{self.output_dir}].')
            return None
        else:
            return x_train, y_train, x_val, y_val, x_test, y_test, scalers

    def create_input_data(
            self,
            x_offset: np.array,
            y_offset: np.array,
    ) -> Tuple[np.array, np.array]:
        """
        Generate samples from DadaFrame.
        :param x_offset: 特征的偏移量(即用多少个过去的时刻进行拟合). 长度为t, 则为np.array(1-t, ..., -2, -1, 0).
        :param y_offset: 标签的偏移量(即对多少个未来的时刻进行预测). 长度为t, 则为np.array(1, 2, 3, ..., t).
        :return:
                The shape of x: [len(df)-window_size-horizon_size, window_size, node_num, feature_num].
                The shape of y: [len(df)-window_size-horizon_size, horizon_size, node_num, feature_num].
        """

        sample_num, node_num = self.df.shape
        data = np.expand_dims(self.df.values, axis=-1)
        data_list = [data]
        if self.hour_as_feature:
            time_ind = (self.df.index.values - self.df.index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
            time_in_day = np.tile(time_ind, [1, node_num, 1]).transpose((2, 1, 0))

            data_list.append(time_in_day)
        if self.week_as_feature:
            day_in_week = np.zeros(shape=(sample_num, node_num, 7))
            day_in_week[np.arange(sample_num), :, self.df.index.dayofweek] = 1
            data_list.append(day_in_week)

        data = np.concatenate(data_list, axis=-1)
        epoch_len = sample_num + min(x_offset) - max(y_offset)
        x, y = [], []
        min_t = abs(min(x_offset))
        max_t = abs(sample_num - abs(max(y_offset)))  # Exclusive
        for t in range(min_t, max_t):
            x_t = data[t + x_offset, ...]
            y_t = data[t + y_offset, ...]
            x.append(x_t)
            y.append(y_t)
        x = np.stack(x, axis=0)
        y = np.stack(y, axis=0)

        hues.info(f'The length of the generated Graph Seq2Seq Io Data is: {epoch_len}.')
        return x, y

    @staticmethod
    def get_df(file_path: str) -> pd.DataFrame:
        """
        Get DataFrame from file path.
        :param file_path: File path, must end with '.csv', '.pkl', '.h5'.
        :return: DataFrame.
        """
        # 获取文件的扩展名
        _, file_extension = os.path.splitext(file_path)

        # 根据扩展名判断文件类型并读取
        if file_extension == '.csv':
            df = pd.read_csv(file_path)
        elif file_extension == '.pkl' or file_extension == '.pickle':
            df = pd.read_pickle(file_path)
        elif file_extension == '.h5' or file_extension == '.hdf5':
            df = pd.read_hdf(file_path)
        else:
            raise ValueError(f"Can't support this type: {file_extension}.")

        return df

    @staticmethod
    def check_folder(save_file: str):
        """
        检查给定的路径是否存在, 如果不存在则创建它.
        :param save_file: 目标路径(文件夹路径).
        """
        if not os.path.exists(save_file):
            os.makedirs(save_file)
            hues.info(f"Successfully Created the folder: ['{save_file}'].")


if __name__ == '__main__':
    maker = DataMaker(
        # r"D:\Code\WaterQualityPrediction\Export\[2024-10-27_15-16-35]_[巢湖流域]_[NanRatio=0.2]_[总氮].pickle",
        r"./Data/metr-la.h5",
        window_size=12,
        horizon_size=12,
        flow_pred=False,
        hour_as_feature=False,
        week_as_feature=False,
    )
    maker.run()
