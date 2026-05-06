import torch
import torch.optim as optim
from tqdm import tqdm
import time
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score

from models.st_gat import ST_GAT
from utils.math_utils import *
from torch.utils.tensorboard import SummaryWriter

# Make a tensorboard writer
writer = SummaryWriter()

@torch.no_grad()
def eval(model, device, dataloader, type=''):
    """
    Evaluation function to evaluate model on data
    """
    model.eval()
    model.to(device)

    mae = 0
    rmse = 0
    mape = 0
    n = 0

    # 提取归一化参数，剥开 Subset 的“套娃”
    if hasattr(dataloader.dataset, 'dataset'):
        mean = dataloader.dataset.dataset.mean
        std_dev = dataloader.dataset.dataset.std_dev
    else:
        mean = dataloader.dataset.mean
        std_dev = dataloader.dataset.std_dev

    for i, batch in enumerate(dataloader):
        batch = batch.to(device)
        if batch.x.shape[0] == 1:
            pass
        else:
            with torch.no_grad():
                pred = model(batch, device)
            truth = batch.y.view(pred.shape)
            if i == 0:
                y_pred = torch.zeros(len(dataloader), pred.shape[0], pred.shape[1])
                y_truth = torch.zeros(len(dataloader), pred.shape[0], pred.shape[1])
            
            # 使用提取出来的参数进行反归一化
            truth = un_z_score(truth, mean, std_dev)
            pred = un_z_score(pred, mean, std_dev)
            
            y_pred[i, :pred.shape[0], :] = pred
            y_truth[i, :pred.shape[0], :] = truth
            rmse += RMSE(truth, pred)
            mae += MAE(truth, pred)
            mape += MAPE(truth, pred)
            n += 1
            
    rmse, mae, mape = rmse / n, mae / n, mape / n

    # 打印全局指标
    print(f'{type}, MAE: {mae:.3f}, RMSE: {rmse:.3f}, MAPE: {mape:.3f}')

    # 分步长计算与打印
    if y_pred.shape[-1] >= 9:
        y_p_flat = y_pred.view(-1, y_pred.shape[-1]).cpu().numpy()
        y_t_flat = y_truth.view(-1, y_truth.shape[-1]).cpu().numpy()
        
        mae_15 = np.mean(np.abs(y_p_flat[:, 2] - y_t_flat[:, 2]))
        mae_30 = np.mean(np.abs(y_p_flat[:, 5] - y_t_flat[:, 5]))
        mae_45 = np.mean(np.abs(y_p_flat[:, 8] - y_t_flat[:, 8]))

        rmse_15 = np.sqrt(np.mean(np.square(y_p_flat[:, 2] - y_t_flat[:, 2])))
        rmse_30 = np.sqrt(np.mean(np.square(y_p_flat[:, 5] - y_t_flat[:, 5])))
        rmse_45 = np.sqrt(np.mean(np.square(y_p_flat[:, 8] - y_t_flat[:, 8])))
        
        def safe_mape(pred, truth):
            mask = truth > 0.1  
            return np.mean(np.abs((truth[mask] - pred[mask]) / truth[mask])) * 100

        mape_15 = safe_mape(y_p_flat[:, 2], y_t_flat[:, 2])
        mape_30 = safe_mape(y_p_flat[:, 5], y_t_flat[:, 5])
        mape_45 = safe_mape(y_p_flat[:, 8], y_t_flat[:, 8])
        
        print(f'    ↳ [MAE 监测] -> 15min: {mae_15:.3f} | 30min: {mae_30:.3f} | 45min: {mae_45:.3f}')
        print(f'    ↳ [RMSE监测] -> 15min: {rmse_15:.3f} | 30min: {rmse_30:.3f} | 45min: {rmse_45:.3f}')
        print(f'    ↳ [MAPE监测] -> 15min: {mape_15:.2f}% | 30min: {mape_30:.2f}% | 45min: {mape_45:.2f}%')

    return rmse, mae, mape, y_pred, y_truth

def train(model, device, dataloader, optimizer, loss_fn, epoch):
    """
    Train function to train model on data
    """
    model.train()
    for _, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
        batch = batch.to(device)
        optimizer.zero_grad()
        y_pred = torch.squeeze(model(batch, device))
        loss = loss_fn()(y_pred.float(), torch.squeeze(batch.y).float())
        writer.add_scalar("Loss/train", loss, epoch)
        loss.backward()
        optimizer.step()

    return loss

def model_train(train_dataloader, val_dataloader, config, device):
    # 引入消融参数实例化模型
    model = ST_GAT(
        in_channels=config['N_HIST'], 
        out_channels=config['N_PRED'], 
        n_nodes=config['N_NODE'], 
        dropout=config['DROPOUT'],
        use_msdi=config['USE_MSDI'],
        use_transformer=config['USE_TRANSFORMER'],
        use_tasa=config['USE_TASA'],
        use_residual=config['USE_RESIDUAL']
    )
    
    optimizer = optim.Adam(model.parameters(), lr=config['INITIAL_LR'], weight_decay=config['WEIGHT_DECAY'])
    
    # 使用最纯粹的 L1Loss (MAE)，压榨潜力的数学核武器
    loss_fn = torch.nn.L1Loss

    model.to(device)

    for epoch in range(config['EPOCHS']):
        loss = train(model, device, train_dataloader, optimizer, loss_fn, epoch)
        print(f"Loss: {loss:.3f}")
        if epoch % 5 == 0:
            train_mae, train_rmse, train_mape, _, _ = eval(model, device, train_dataloader, 'Train')
            val_mae, val_rmse, val_mape, _, _ = eval(model, device, val_dataloader, 'Valid')
            writer.add_scalar(f"MAE/train", train_mae, epoch)
            writer.add_scalar(f"RMSE/train", train_rmse, epoch)
            writer.add_scalar(f"MAPE/train", train_mape, epoch)
            writer.add_scalar(f"MAE/val", val_mae, epoch)
            writer.add_scalar(f"RMSE/val", val_rmse, epoch)
            writer.add_scalar(f"MAPE/val", val_mape, epoch)

    writer.flush()
    timestr = time.strftime("%m-%d-%H%M%S")
    torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            }, os.path.join(config["CHECKPOINT_DIR"], f"model_{timestr}.pt"))

    return model

def model_test(model, test_dataloader, device, config):
    """
    Test the ST-GAT model
    """
    _, _, _, y_pred, y_truth = eval(model, device, test_dataloader, 'Test')
    plot_prediction(test_dataloader, y_pred, y_truth, 0, config)

def plot_prediction(test_dataloader, y_pred, y_truth, node, config):
    s = y_truth.shape
    y_truth = y_truth.reshape(s[0], config['BATCH_SIZE'], config['N_NODE'], s[-1])
    y_truth = y_truth[:, :, node, 0]
    y_truth = torch.flatten(y_truth)
    day0_truth = y_truth[:config['N_SLOT']]

    s = y_pred.shape
    y_pred = y_pred.reshape(s[0], config['BATCH_SIZE'], config['N_NODE'], s[-1])
    y_pred = y_pred[:, :, node, 0]
    y_pred = torch.flatten(y_pred)
    day0_pred = y_pred[:config['N_SLOT']]
    t = [t for t in range(0, config['N_SLOT']*5, 5)]
    plt.plot(t, day0_pred, label='ST-GAT')
    plt.plot(t, day0_truth, label='truth')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Speed prediction')
    plt.title('Predictions of traffic over time')
    plt.legend()
    plt.savefig('predicted_times.png')
    
    # 注释掉 plt.show() 防止程序阻塞，保证后续 R^2 可以顺利打印
    # plt.show() 

def load_from_checkpoint(checkpoint_path, config):
    model = ST_GAT(in_channels=config['N_HIST'], out_channels=config['N_PRED'], n_nodes=config['N_NODE'])
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

def advanced_evaluation(model, device, test_dataloader, config):
    """
    用于毕业论文的最终进阶评估函数：计算 R^2
    """
    print("\n" + "="*50)
    print("📊 正在计算毕业论文进阶指标 (Advanced Metrics)")
    print("="*50)
    
    _, _, _, y_pred, y_truth = eval(model, device, test_dataloader, 'Test (Silent)')
    
    y_pred_flat = y_pred.view(-1, config['N_PRED']).cpu().numpy()
    y_truth_flat = y_truth.view(-1, config['N_PRED']).cpu().numpy()
    
    r2 = r2_score(y_truth_flat, y_pred_flat)
    print(f"🌟 整体 R^2 决定系数: {r2:.4f} (越接近 1 越好，>0.8说明极其优秀)")
    print("="*50 + "\n")