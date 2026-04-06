import torch
import torch.optim as optim
from tqdm import tqdm
import time
import os
import matplotlib.pyplot as plt

from models.st_gat import ST_GAT
from utils.math_utils import *
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter()

@torch.no_grad()
def eval(model, device, dataloader, type=''):
    model.eval()
    model.to(device)

    mae = 0
    rmse = 0
    mape = 0
    n = 0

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
            truth = un_z_score(truth, dataloader.dataset.mean, dataloader.dataset.std_dev)
            pred = un_z_score(pred, dataloader.dataset.mean, dataloader.dataset.std_dev)
            y_pred[i, :pred.shape[0], :] = pred
            y_truth[i, :pred.shape[0], :] = truth
            rmse += RMSE(truth, pred)
            mae += MAE(truth, pred)
            mape += MAPE(truth, pred)
            n += 1
    rmse, mae, mape = rmse / n, mae / n, mape / n

    print(f'{type}, MAE: {mae}, RMSE: {rmse}, MAPE: {mape}')

    return rmse, mae, mape, y_pred, y_truth

def train(model, device, dataloader, optimizer, loss_fn, epoch):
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
    model = ST_GAT(in_channels=config['N_HIST'], out_channels=config['N_PRED'], n_nodes=config['N_NODE'], dropout=config['DROPOUT'])
    optimizer = optim.Adam(model.parameters(), lr=config['INITIAL_LR'], weight_decay=config['WEIGHT_DECAY'])
    
    # 🟢 弃用对异常值惩罚过大导致曲线平滑的 MSELoss，改用平滑的 Huber Loss (SmoothL1Loss)
    loss_fn = torch.nn.SmoothL1Loss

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
    plt.show()

def load_from_checkpoint(checkpoint_path, config):
    model = ST_GAT(in_channels=config['N_HIST'], out_channels=config['N_PRED'], n_nodes=config['N_NODE'])
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


from sklearn.metrics import r2_score
import numpy as np

def advanced_evaluation(model, device, test_dataloader, config):
    """
    用于毕业论文的进阶评估函数：计算 R^2 和分步长误差
    """
    print("\n" + "="*50)
    print("📊 正在计算毕业论文进阶指标 (Advanced Metrics)")
    print("="*50)
    
    # 1. 借用现有的 eval 函数获取所有的预测值和真实值
    _, _, _, y_pred, y_truth = eval(model, device, test_dataloader, 'Test (Silent)')
    
    # y_pred 形状目前是 [num_batches, batch_size * n_nodes, n_pred]
    # 我们需要把它展平，方便统一计算
    y_pred_flat = y_pred.view(-1, config['N_PRED']).cpu().numpy()
    y_truth_flat = y_truth.view(-1, config['N_PRED']).cpu().numpy()
    
    # ---------------------------------------------------------
    # 指标 1：计算 R^2 (决定系数) - 衡量整体曲线拟合度
    # ---------------------------------------------------------
    r2 = r2_score(y_truth_flat, y_pred_flat)
    print(f"🌟 整体 R^2 决定系数: {r2:.4f} (越接近 1 越好，>0.8说明极其优秀)")
    
    # ---------------------------------------------------------
    # 指标 2：分步长误差计算 (15分钟, 30分钟, 45分钟)
    # ---------------------------------------------------------
    # 每一步代表 5 分钟，所以 index 2 是第15分钟，index 5 是第30分钟，index 8 是第45分钟
    steps_to_eval = {
        '15 分钟 (Step 3)': 2,
        '30 分钟 (Step 6)': 5,
        '45 分钟 (Step 9)': 8
    }
    
    print("\n📈 分步长误差 (Step-wise Errors):")
    for step_name, idx in steps_to_eval.items():
        pred_step = y_pred_flat[:, idx]
        truth_step = y_truth_flat[:, idx]
        
        # 计算该步长的 MAE 和 RMSE
        mae_step = np.mean(np.abs(pred_step - truth_step))
        rmse_step = np.sqrt(np.mean(np.square(pred_step - truth_step)))
        
        # 计算 MAPE (为防止除零错误，过滤掉真实值为 0 的情况)
        mask = truth_step > 0.1
        mape_step = np.mean(np.abs((truth_step[mask] - pred_step[mask]) / truth_step[mask])) * 100
        
        print(f" - {step_name}: MAE = {mae_step:.3f} | RMSE = {rmse_step:.3f} | MAPE = {mape_step:.2f}%")
        
    print("="*50 + "\n")