#!/usr/bin/python3

import torch
import pandas as pd

from models.trainer import load_from_checkpoint, model_train, model_test
from torch_geometric.loader import DataLoader
from data_loader.dataloader import TrafficDataset, get_splits, distance_to_weight

def main():
    """
    Main function to train and test a model.
    """
    print("=========================================")
    print("🚀 正在运行: MS-TA-Transformer (24步长视野版)")
    print("=========================================")

# Constant config to use througout
    config = {
        'BATCH_SIZE': 50,
        'EPOCHS': 200,
        'WEIGHT_DECAY': 1e-4,  # 🟢 加大正则化惩罚 (原为 5e-5)
        'INITIAL_LR': 3e-4,
        'CHECKPOINT_DIR': './runs',
        'N_PRED': 9,
        'N_HIST': 24,          # 保持 24 步（2小时视野）
        'DROPOUT': 0.3,        # 🟢 加大 Dropout 防止长序列过拟合 (原为 0.2)
        'N_DAY_SLOT': 288,
        'N_DAYS': 44,
        'USE_GAT_WEIGHTS': True,
        'N_NODE': 228,
    }
    # Number of possible windows in a day
    config['N_SLOT']= config['N_DAY_SLOT'] - (config['N_PRED']+config['N_HIST']) + 1

    # Load the weight matrix
    distances = pd.read_csv('./dataset/PeMSD7_W_228.csv', header=None).values
    W = distance_to_weight(distances, gat_version=config['USE_GAT_WEIGHTS'])
    
    # Load the dataset
    dataset = TrafficDataset(config, W)

    # total of 44 days in the dataset, use 34 for training, 5 for val, 5 for test
    train, val, test = get_splits(dataset, config['N_SLOT'], (34, 5, 5))
    train_dataloader = DataLoader(train, batch_size=config['BATCH_SIZE'], shuffle=True)
    val_dataloader = DataLoader(val, batch_size=config['BATCH_SIZE'], shuffle=True)
    test_dataloader = DataLoader(test, batch_size=config['BATCH_SIZE'], shuffle=False)

    # Get gpu if you can
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using {device}")

    # Configure and train model
    config['N_NODE'] = dataset.n_node
    model = model_train(train_dataloader, val_dataloader, config, device)
    
    # Test Model
    model_test(model, test_dataloader, device, config)


if __name__ == "__main__":
    main()