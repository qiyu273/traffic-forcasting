import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATConv

class ST_GAT(torch.nn.Module):
    """
    Optimized MS-TA-Transformer
    加入了 BatchNorm 和更鲁棒的多尺度融合机制
    """
    def __init__(self, in_channels, out_channels, n_nodes, heads=8, dropout=0.0):
        super(ST_GAT, self).__init__()
        self.n_pred = out_channels
        self.n_hist = in_channels
        self.n_nodes = n_nodes
        self.dropout = dropout

        self.d_model = 64

        self.traffic_proj = nn.Linear(1, self.d_model) 
        self.time_freq = nn.Parameter(torch.randn(1, 1, self.d_model // 2))
        self.time_phase = nn.Parameter(torch.randn(1, 1, self.d_model // 2))

        # --- 多尺度空洞卷积模块 ---
        self.inception_a = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=1, padding=1)
        self.inception_b = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=3, padding=3)
        self.inception_c = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=6, padding=6)
        
        # 🟢【猛药 1】加入批归一化 (BatchNorm1d)，极其有效地稳定序列特征分布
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

        self.linear = nn.Linear(self.d_model, self.n_pred)

    def forward(self, data, device):
        x = data.x.to(device, dtype=torch.float)
        edge_index = data.edge_index.to(device)

        traffic_feat = x[:, :-1]  
        time_idx_last = x[:, -1]  

        steps = torch.arange(self.n_hist - 1, -1, -1, device=device).unsqueeze(0)
        time_idx_seq = (time_idx_last.unsqueeze(1) - steps) % 288 
        time_continuous = time_idx_seq / 288.0 

        time_emb_sin = torch.sin(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb_cos = torch.cos(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb = torch.cat([time_emb_sin, time_emb_cos], dim=-1) 

        traffic_proj = self.traffic_proj(traffic_feat.unsqueeze(-1)) 
        temporal_in = traffic_proj + time_emb

        # --- 第一阶段：CNN 前端 ---
        x_cnn = temporal_in.permute(0, 2, 1) # [N, 64, 24]

        out_a = self.inception_a(x_cnn) 
        out_b = self.inception_b(x_cnn) 
        out_c = self.inception_c(x_cnn) 

        # 🟢【猛药 2】抛弃 Cat+1x1Conv，直接将三个尺度物理相加，大幅减少冗余参数！
        out_inception = out_a + out_b + out_c 
        
        # 残差连接：保留最原始的信号
        out_inception = out_inception + x_cnn

        # 🟢 应用 BatchNorm 稳定分布
        out_inception = self.bn(out_inception)
        
        out_inception = F.relu(out_inception)           
        cnn_out = F.dropout(out_inception, self.dropout, training=self.training)

        # --- 第二阶段：Transformer 后端 ---
        x_transformer = cnn_out.permute(0, 2, 1) 
        temporal_out = self.temporal_encoder(x_transformer) 
        
        # 🟢 取最后一步，其实它已经包含了前 24 步的所有浓缩精华
        node_features = temporal_out[:, -1, :] 

        # --- 第三阶段：GAT 空间交互 ---
        spatial_out = self.gat(node_features, edge_index) 
        spatial_out = F.relu(spatial_out)

        # --- 预测 ---
        pred = self.linear(spatial_out) 

        return pred