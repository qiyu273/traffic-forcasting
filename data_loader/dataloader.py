import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data, Dataset
from utils.math_utils import z_score

def distance_to_weight(W, sigma2=0.1, epsilon=0.5, gat_version=False):
    """
    Convert distance matrix to weight matrix.
    """
    n = W.shape[0]
    W = W / 10000. 
    W2, W_mask = W * W, np.ones([n, n]) - np.identity(n)
    W = np.exp(-W2 / sigma2) * (np.exp(-W2 / sigma2) >= epsilon) * W_mask
    if gat_version:
        W[W > 0] = 1 
        W += np.identity(n) 
    return W

class TrafficDataset(Dataset):
    """
    Pytorch Geometric Dataset wrapper for Traffic Data.
    Supports traditional CSV (PeMSD7) and ASTGCN NPZ formats (PeMSD4/8).
    """
    def __init__(self, config, W):
        super().__init__(root=None, transform=None, pre_transform=None)
        self.config = config
        self.W = torch.tensor(W, dtype=torch.float32)
        
        # 寻找有连接的边
        edges = np.nonzero(W)
        self.edge_index = torch.tensor(np.array([edges[0], edges[1]]), dtype=torch.long)
        
        # 自动识别加载数据格式
        data_path = config['DATA_PATH']
        if data_path.endswith('.csv'):
            # PeMSD7: 纯二维表格
            raw_data = pd.read_csv(data_path, header=None).values
        elif data_path.endswith('.npz'):
            # PeMSD4/PeMSD8: 三维张量 (Time, Node, Features)
            npz_file = np.load(data_path)
            raw_data = npz_file['data'] 
            # 🟢 提取第 2 个特征 (Traffic Speed 车速)
            raw_data = raw_data[:, :, 2]
        else:
            raise ValueError(f"不受支持的数据格式: {data_path}")

        self.raw_data = raw_data
        self.n_node = self.raw_data.shape[1]
        
        # Z-Score 归一化
        self.mean = np.mean(self.raw_data)
        self.std_dev = np.std(self.raw_data)
        self.data = z_score(self.raw_data, self.mean, self.std_dev)

    def __len__(self):
        """
        计算可用的滑动窗口总数
        """
        total_steps = self.config['N_DAYS'] * self.config['N_DAY_SLOT']
        return total_steps - (self.config['N_HIST'] + self.config['N_PRED']) + 1

    def __getitem__(self, idx):
        """
        生成 PyG 图结构格式的批量数据
        """
        n_hist = self.config['N_HIST']
        n_pred = self.config['N_PRED']
        
        x = self.data[idx : idx + n_hist, :] 
        y = self.data[idx + n_hist : idx + n_hist + n_pred, :] 
        
        # 转置为 [节点数, 历史时间步长] 以匹配图卷积输入要求
        x = torch.tensor(x, dtype=torch.float32).t()
        y = torch.tensor(y, dtype=torch.float32).t()
        
        return Data(x=x, y=y, edge_index=self.edge_index)


def get_splits(dataset, n_slot, splits):
    """
    将数据集切分为训练集、验证集和测试集
    """
    train_days, val_days, test_days = splits
    
    train_start = 0
    val_start = train_days * n_slot
    test_start = (train_days + val_days) * n_slot
    test_end = (train_days + val_days + test_days) * n_slot
    
    train_indices = range(train_start, val_start)
    val_indices = range(val_start, test_start)
    test_indices = range(test_start, test_end)
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    return train_dataset, val_dataset, test_dataset