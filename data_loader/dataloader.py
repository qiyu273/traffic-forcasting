import torch
import numpy as np
import pandas as pd
import os
from torch_geometric.data import InMemoryDataset, Data
from shutil import copyfile

from utils.math_utils import *

def distance_to_weight(W, sigma2=0.1, epsilon=0.5, gat_version=False):
    n = W.shape[0]
    W = W / 10000.
    W2, W_mask = W * W, np.ones([n, n]) - np.identity(n)
    W = np.exp(-W2 / sigma2) * (np.exp(-W2 / sigma2) >= epsilon) * W_mask

    if gat_version:
        W[W>0] = 1
        W += np.identity(n)

    return W

class TrafficDataset(InMemoryDataset):
    def __init__(self, config, W, root='', transform=None, pre_transform=None):
        self.config = config
        self.W = W
        super().__init__(root, transform, pre_transform)
        self.data, self.slices, self.n_node, self.mean, self.std_dev = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return [os.path.join(self.raw_dir, 'PeMSD7_V_228.csv')]

    @property
    def processed_file_names(self):
        return ['./data.pt']

    def download(self):
        copyfile('./dataset/PeMSD7_V_228.csv', os.path.join(self.raw_dir, 'PeMSD7_V_228.csv'))

    def process(self):
        data = pd.read_csv(self.raw_file_names[0], header=None).values
        
        # 🟢【按导师建议修改】算出每一行对应的离散时间索引 (0 ~ 287)
        num_time_steps, n_node = data.shape
        time_of_day = (np.arange(num_time_steps) % 288).astype(int)

        mean =  np.mean(data)
        std_dev = np.std(data)
        data = z_score(data, np.mean(data), np.std(data))

        n_window = self.config['N_PRED'] + self.config['N_HIST']

        edge_index = torch.zeros((2, n_node**2), dtype=torch.long)
        edge_attr = torch.zeros((n_node**2, 1))
        num_edges = 0
        for i in range(n_node):
            for j in range(n_node):
                if self.W[i, j] != 0.:
                    edge_index[0, num_edges] = i
                    edge_index[1, num_edges] = j
                    edge_attr[num_edges] = self.W[i, j]
                    num_edges += 1
        edge_index = edge_index.resize_(2, num_edges)
        edge_attr = edge_attr.resize_(num_edges, 1)

        sequences = []
        for i in range(self.config['N_DAYS']):
            for j in range(self.config['N_SLOT']):
                g = Data()
                g.__num_nodes__ = n_node
                g.edge_index = edge_index
                g.edge_attr  = edge_attr

                sta = i * self.config['N_DAY_SLOT'] + j
                end = sta + n_window
                
                full_window = np.swapaxes(data[sta:end, :], 0, 1)
                hist_traffic = full_window[:, 0:self.config['N_HIST']]
                
                # 获取当前窗口对应的离散时间索引
                current_time_idx = time_of_day[sta + self.config['N_HIST'] - 1]
                time_node_features = np.full((n_node, 1), current_time_idx)
                
                # 拼接：前 12 列是流量，第 13 列是时间索引 (0~287)
                x_combined = np.concatenate([hist_traffic, time_node_features], axis=1)

                g.x = torch.FloatTensor(x_combined)
                g.y = torch.FloatTensor(full_window[:, self.config['N_HIST']::])
                sequences += [g]

        data, slices = self.collate(sequences)
        torch.save((data, slices, n_node, mean, std_dev), self.processed_paths[0])

def get_splits(dataset: TrafficDataset, n_slot, splits):
    split_train, split_val, _ = splits
    i = int(n_slot*split_train)
    j = int(n_slot*split_val)
    train = dataset[:i]
    val = dataset[i:i+j]
    test = dataset[i+j:]
    return train, val, test