#!/usr/bin/python3
import torch
import pandas as pd
import numpy as np

from models.trainer import load_from_checkpoint, model_train, model_test, advanced_evaluation
from torch_geometric.loader import DataLoader
from data_loader.dataloader import TrafficDataset, get_splits, distance_to_weight

def main():
    # 🔴 1. 一键切换数据集开关
    TARGET_DATASET = 'PeMSD7'  # 当前设置为跑 PeMSD8

    print("=========================================")
    print(f"🚀 正在运行: MS-TA-Transformer (带消融实验开关) (目标数据集: {TARGET_DATASET})")
    print("=========================================")

    # 🔴 2. 三大数据集专属配置中心
    DATASET_CONFIGS = {
        'PeMSD7': {
            'N_NODE': 228,
            'WEIGHT_PATH': './dataset/PEMS07/PeMSD7_W_228.csv',
            'DATA_PATH': './dataset/PEMS07/PeMSD7_V_228.csv',
            'N_DAYS': 44,
            'SPLIT_RATIO': (34, 5, 5)
        },
        'PeMSD4': {
            'N_NODE': 307,
            'WEIGHT_PATH': './dataset/PEMS04/distance.csv',
            'DATA_PATH': './dataset/PEMS04/pems04.npz',
            'N_DAYS': 59,
            'SPLIT_RATIO': (44, 7, 8) 
        },
        'PeMSD8': {
            'N_NODE': 170,
            'WEIGHT_PATH': './dataset/PEMS08/distance.csv',
            'DATA_PATH': './dataset/PEMS08/pems08.npz',
            'N_DAYS': 62,
            'SPLIT_RATIO': (46, 8, 8) 
        }
    }

    current_ds_config = DATASET_CONFIGS[TARGET_DATASET]

    # 🔴 3. 训练超参数整合 (已补充消融实验开关)
    config = {
        'BATCH_SIZE': 50,
        'EPOCHS': 100,          
        'WEIGHT_DECAY': 1e-5,   
        'INITIAL_LR': 1e-4,     
        'CHECKPOINT_DIR': './runs',
        'N_PRED': 9,
        'N_HIST': 24,           
        'DROPOUT': 0.2,         
        
        # ==== 🧪 消融实验控制面板 ====
        # 做消融实验时，将对应的开关设为 False 即可
        'USE_MSDI': False,        # 关闭则退化为普通单尺度 1D-CNN
        'USE_TRANSFORMER': True, # 关闭则移除全局时间注意力
        'USE_TASA': True,        # 关闭则移除时间感知空间机制 (核心卖点)
        'USE_RESIDUAL': True,    # 关闭则取消残差学习，直接预测绝对值
        # ==============================

        'N_DAY_SLOT': 288,
        'N_DAYS': current_ds_config['N_DAYS'],
        'USE_GAT_WEIGHTS': True,
        'N_NODE': current_ds_config['N_NODE'],
        'DATA_PATH': current_ds_config['DATA_PATH']
    }
    
    config['N_SLOT'] = config['N_DAY_SLOT'] - (config['N_PRED'] + config['N_HIST']) + 1

    print(f"📊 正在加载 {TARGET_DATASET} 路网权重与特征数据...")
    
    # 🔴 4. 处理不同格式的路网权重矩阵
    if TARGET_DATASET == 'PeMSD7':
        distances = pd.read_csv(current_ds_config['WEIGHT_PATH'], header=None).values
    else:
        n_node = current_ds_config['N_NODE']
        distances = np.zeros((n_node, n_node)) + np.inf
        np.fill_diagonal(distances, 0)
        
        dist_df = pd.read_csv(current_ds_config['WEIGHT_PATH']) 
        
        if 'from' in dist_df.columns:
            for _, row in dist_df.iterrows():
                i, j, cost = int(row['from']), int(row['to']), float(row['cost'])
                distances[i, j] = cost
                distances[j, i] = cost 
        else:
            for _, row in dist_df.iterrows():
                i, j, cost = int(row.iloc[0]), int(row.iloc[1]), float(row.iloc[2])
                distances[i, j] = cost
                distances[j, i] = cost 

    # 转换距离为 GAT 权重
    W = distance_to_weight(distances, gat_version=config['USE_GAT_WEIGHTS'])
    
    # 构建 Dataset 与 DataLoader
    dataset = TrafficDataset(config, W)
    train, val, test = get_splits(dataset, config['N_SLOT'], current_ds_config['SPLIT_RATIO'])
    
    train_dataloader = DataLoader(train, batch_size=config['BATCH_SIZE'], shuffle=True)
    val_dataloader = DataLoader(val, batch_size=config['BATCH_SIZE'], shuffle=True)
    test_dataloader = DataLoader(test, batch_size=config['BATCH_SIZE'], shuffle=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"💻 Using {device}")
    torch.backends.cudnn.benchmark = True

    # ---------------------------------------------------------
    # 开始训练！
    # ---------------------------------------------------------
    print(f"🔥 开始在 {TARGET_DATASET} 上进行全新训练 (预计 {config['EPOCHS']} Epochs)...")
    model = model_train(train_dataloader, val_dataloader, config, device)
    
    print(f"\n✅ {TARGET_DATASET} 训练完成，开始进行最终测试与进阶指标计算...")
    model_test(model, test_dataloader, device, config)
    advanced_evaluation(model, device, test_dataloader, config)

if __name__ == "__main__":
    main()