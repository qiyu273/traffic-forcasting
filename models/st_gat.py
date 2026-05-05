import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATConv

class ST_GAT(torch.nn.Module):
    """
    Ultimate MS-TA-Transformer (全数据集兼容版)
    引入相对位置编码，彻底解决序列长度不匹配问题
    """
    def __init__(self, in_channels, out_channels, n_nodes, heads=8, dropout=0.0):
        super(ST_GAT, self).__init__()
        self.n_pred = out_channels
        self.n_hist = in_channels
        self.n_nodes = n_nodes
        self.dropout = dropout

        self.d_model = 64

        self.traffic_proj = nn.Linear(1, self.d_model) 
        # 可学习的正余弦频率与相位参数
        self.time_freq = nn.Parameter(torch.randn(1, 1, self.d_model // 2))
        self.time_phase = nn.Parameter(torch.randn(1, 1, self.d_model // 2))

        # --- 多尺度空洞卷积模块 (MSDI) ---
        self.inception_a = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=1, padding=1)
        self.inception_b = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=3, padding=3)
        self.inception_c = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=6, padding=6)
        
        self.bn = nn.BatchNorm1d(self.d_model)

        # --- 时间注意力层 (Transformer) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=4, 
            dim_feedforward=256, 
            dropout=dropout,
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # --- 空间注意力层 (GAT) ---
        self.gat = GATConv(in_channels=self.d_model, out_channels=self.d_model,
                           heads=heads, dropout=dropout, concat=False)

        # 特征拼接后的全连接层
        self.linear = nn.Linear(self.d_model * 2, self.n_pred)

    def forward(self, data, device):
        x = data.x.to(device, dtype=torch.float)
        edge_index = data.edge_index.to(device)

        # 🟢【修复核心 1】直接使用完整的 24 步历史车流，不要截断！
        traffic_feat = x  # 形状: [N, 24]

        # 🟢【修复核心 2】生成相对时间位置编码 (0 到 23)，完美匹配 Transformer
        time_idx_seq = torch.arange(self.n_hist, device=device).unsqueeze(0) # [1, 24]
        time_continuous = time_idx_seq / float(self.n_hist) # 归一化到 [0, 1]

        # 计算正余弦时间嵌入
        time_emb_sin = torch.sin(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb_cos = torch.cos(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb = torch.cat([time_emb_sin, time_emb_cos], dim=-1) # [1, 24, 64]

        # 特征投影与融合 (利用 PyTorch 的自动广播机制：[N,24,64] + [1,24,64])
        traffic_proj = self.traffic_proj(traffic_feat.unsqueeze(-1)) 
        temporal_in = traffic_proj + time_emb

        # --- 第一阶段：CNN 前端 ---
        x_cnn = temporal_in.permute(0, 2, 1) # [N, 64, 24]

        out_a = self.inception_a(x_cnn) 
        out_b = self.inception_b(x_cnn) 
        out_c = self.inception_c(x_cnn) 

        out_inception = out_a + out_b + out_c 
        out_inception = out_inception + x_cnn
        out_inception = self.bn(out_inception)
        
        out_inception = F.relu(out_inception)           
        cnn_out = F.dropout(out_inception, self.dropout, training=self.training)

        # --- 第二阶段：Transformer 后端 ---
        x_transformer = cnn_out.permute(0, 2, 1) 
        temporal_out = self.temporal_encoder(x_transformer) 
        
        node_features = temporal_out[:, -1, :] 

        # --- 第三阶段：GAT 空间交互 ---
        spatial_out = self.gat(node_features, edge_index) 
        spatial_out = F.relu(spatial_out)

        # 🟢【跳跃连接】提取最后一步的时间特征，并动态扩展以匹配节点数
        current_time_emb = time_emb[0, -1, :].unsqueeze(0).expand(spatial_out.shape[0], -1) # [N, 64]
        final_features = torch.cat([spatial_out, current_time_emb], dim=-1) # [N, 128]

        # 🟢【残差预测】基于最后一秒车流进行残差预测
        pred_residual = self.linear(final_features) # [N, 9]
        last_known_traffic = traffic_feat[:, -1:] # [N, 1]
        
        pred = last_known_traffic + pred_residual

        return pred