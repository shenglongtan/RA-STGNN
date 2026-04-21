#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import hues
import pickle
import numpy as np
from data_maker import DataMaker


class StandardScaler(object):
    """
    Standard the input
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


class DataLoader(object):
    def __init__(self, xs, ys, batch_size: int = 64, add_pad=True):
        """
        DataLoader.
        :param xs: feature matrix with shape [sample_size, window_size, node_num, feature_num]
        :param ys: feature matrix with shape [sample_size, horizon_size, node_num, feature_num]
        :param batch_size: The batch size.
        :param add_pad: Pad the arrays xs and ys if it is set to True.
        """
        self.batch_size = batch_size
        self.current_ind = None
        if add_pad:
            num_padding = (batch_size - (len(xs) % batch_size)) % batch_size
            x_padding = np.repeat(xs[-1:], num_padding, axis=0)
            y_padding = np.repeat(ys[-1:], num_padding, axis=0)
            xs = np.concatenate([xs, x_padding], axis=0)
            ys = np.concatenate([ys, y_padding], axis=0)

        self.sample_size = len(xs)  # The shape of xs and ys is changed.
        self.indices = np.arange(self.sample_size)

        # ✅ 关键：add_pad=False 时也能跑完整数据
        # self.num_batch = int(self.sample_size // self.batch_size)
        if add_pad:
            self.num_batch = int(self.sample_size // self.batch_size)
        else:
            self.num_batch = int(np.ceil(self.sample_size / self.batch_size))

        self.xs = xs
        self.ys = ys

    def shuffle(self):
        # permutation = np.random.permutation(self.sample_size)
        # self.xs, self.ys = self.xs[permutation], self.ys[permutation]

        np.random.shuffle(self.indices)

    def get_iterator(self):
        self.current_ind = 0

        def _wrapper():
            """
            Generator function that yields batches of data from self.xs and self.ys.

            This function iterates over the dataset, slicing it into batches of size `self.batch_size`.
            It yields a tuple (x_i, y_i) where:
                - x_i is a batch of features from self.xs.
                - y_i is a batch of labels from self.ys.

            The function stops when all batches have been yielded or when `self.current_ind` reaches `self.num_batch`.

            Yields: Tuple[np.ndarray, np.ndarray]: A tuple containing the batch of features (x_i)
                and the corresponding batch of labels (y_i).
                    The shape of x_i and y_i are the same as [batch_size, window_size, node_num, feature_num].

            """
            while self.current_ind < self.num_batch:

                start_ind = self.batch_size * self.current_ind
                end_ind = min(self.sample_size, self.batch_size * (self.current_ind + 1))

                # ✅ 核心改动：用 indices，而不是直接切 xs
                batch_indices = self.indices[start_ind:end_ind]
                x_i = self.xs[batch_indices, ...]
                y_i = self.ys[batch_indices, ...]

                # x_i = self.xs[start_ind: end_ind, ...]
                # y_i = self.ys[start_ind: end_ind, ...]
                yield x_i, y_i
                self.current_ind += 1

        return _wrapper()

    def get_x_shape(self):
        return self.num_batch, *self.xs.shape[1:]

    def get_y_shape(self):
        return self.num_batch, *self.ys.shape[1:]


def load_local_dataset(path: str, batch_size: int = 64, valid_batch_size: int = 64, test_batch_size: int = 64,
                       window_size: int = 12, horizon_size: int = 12) -> dict:
    """
    Load local files(.npz).
    :param path: The path of files' folder.
    :param batch_size: The batch size.
    :param valid_batch_size: The batch size of validation set.
    :param test_batch_size: The batch size of test set.
    :param window_size: The window size.
    :param horizon_size: The horizon size.
    :param make_scaler: The horizon size.
    :return: data = {
                'train_loader': DataLoaderM(),
                'val_loader': DataLoaderM(),
                'test_loader': DataLoaderM(),
                'scaler': StandardScaler()
             }
    """
    data = {}
    categories = ['train', 'val', 'test']
    if os.path.isdir(path):
        for item in categories:
            cat_data = np.load(os.path.join(path, item + '.npz'))
            data['x_' + item] = cat_data['x']
            data['y_' + item] = cat_data['y']
    elif os.path.isfile(path):
        maker = DataMaker(
            path, window_size, horizon_size, save=False)
        data['x_train'], data['y_train'], data['x_val'], data['y_val'], data['x_test'], data['y_test'], data[
            'scaler'] = maker.run()
    else:
        raise ValueError('The input data path is not exist.')

    if os.path.exists(os.path.join(path, "scaler.pkl")):
        with open(os.path.join(path, "scaler.pkl"), 'rb') as f:
            hues.info('已加载归一化类对象.')
            data['scaler'] = pickle.load(f)

    # The shape of x_i and y_i are the same as [batch_size, window_size, node_num, feature_num]
    data['train_loader'] = DataLoader(data['x_train'], data['y_train'], batch_size)
    data['val_loader'] = DataLoader(data['x_val'], data['y_val'], valid_batch_size)
    data['test_loader'] = DataLoader(data['x_test'], data['y_test'], test_batch_size)

    return data


if __name__ == '__main__':
    ...
