#!/usr/bin/python3
from models.trainer import load_from_checkpoint, model_train, model_test, advanced_evaluation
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
    print("🚀 正在运行: MS-TA-Transformer (残差纠偏版)")
    print("=========================================")

    # Constant config to use througout
    config = {
        'BATCH_SIZE': 50,
        'EPOCHS': 100,          
        'WEIGHT_DECAY': 1e-5,   
        'INITIAL_LR': 3e-4,
        'CHECKPOINT_DIR': './runs',
        'N_PRED': 9,
        'N_HIST': 24,           
        'DROPOUT': 0.1,         
        'N_DAY_SLOT': 288,
        'N_DAYS': 44,
        'USE_GAT_WEIGHTS': True,
        'N_NODE': 228,
    }
    config['N_SLOT']= config['N_DAY_SLOT'] - (config['N_PRED']+config['N_HIST']) + 1

    distances = pd.read_csv('./dataset/PeMSD7_W_228.csv', header=None).values
    W = distance_to_weight(distances, gat_version=config['USE_GAT_WEIGHTS'])
    
    dataset = TrafficDataset(config, W)

    train, val, test = get_splits(dataset, config['N_SLOT'], (34, 5, 5))
    train_dataloader = DataLoader(train, batch_size=config['BATCH_SIZE'], shuffle=True)
    val_dataloader = DataLoader(val, batch_size=config['BATCH_SIZE'], shuffle=True)
    test_dataloader = DataLoader(test, batch_size=config['BATCH_SIZE'], shuffle=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using {device}")
    
    torch.backends.cudnn.benchmark = True

    config['N_NODE'] = dataset.n_node
    model = model_train(train_dataloader, val_dataloader, config, device)
    
    model_test(model, test_dataloader, device, config)
    # Test Model (画图和基础打印)
    model_test(model, test_dataloader, device, config)
    
    # 🟢 【新增】跑完测试后，立刻跑进阶评估
    advanced_evaluation(model, device, test_dataloader, config)
if __name__ == "__main__":
    main()