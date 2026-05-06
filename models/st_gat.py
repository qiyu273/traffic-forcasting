import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATConv

class ST_GAT(torch.nn.Module):
    """
    Ultimate MS-TA-Transformer (全数据集兼容 & 消融实验版)
    """
    def __init__(self, in_channels, out_channels, n_nodes, heads=8, dropout=0.0,
                 use_msdi=True, use_transformer=True, use_tasa=True, use_residual=True):
        super(ST_GAT, self).__init__()
        self.n_pred = out_channels
        self.n_hist = in_channels
        self.n_nodes = n_nodes
        self.dropout = dropout

        # ==== 消融实验开关 ====
        self.use_msdi = use_msdi
        self.use_transformer = use_transformer
        self.use_tasa = use_tasa
        self.use_residual = use_residual

        self.d_model = 64

        self.traffic_proj = nn.Linear(1, self.d_model) 
        
        # 可学习的正余弦频率与相位参数 (用于 TASA 相对时间位置编码)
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

        # 特征拼接后的全连接层预测头 (动态调整维度以适配 TASA 消融)
        linear_in_dim = self.d_model * 2 if self.use_tasa else self.d_model
        self.linear = nn.Linear(linear_in_dim, self.n_pred)

    def forward(self, data, device):
        x = data.x.to(device, dtype=torch.float)
        edge_index = data.edge_index.to(device)

        traffic_feat = x  # 形状: [N, 24]

        # 🟢 生成相对时间位置编码
        time_idx_seq = torch.arange(self.n_hist, device=device).unsqueeze(0)
        time_continuous = time_idx_seq / float(self.n_hist)
        time_emb_sin = torch.sin(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb_cos = torch.cos(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb = torch.cat([time_emb_sin, time_emb_cos], dim=-1) # [1, 24, 64]

        traffic_proj = self.traffic_proj(traffic_feat.unsqueeze(-1)) 
        
        # 🟢【消融节点 1：TASA - 输入端时间特征融合】
        if self.use_tasa:
            temporal_in = traffic_proj + time_emb
        else:
            temporal_in = traffic_proj

        # --- 第一阶段：CNN 前端 ---
        x_cnn = temporal_in.permute(0, 2, 1) # [N, 64, 24]

        # 🟢【消融节点 2：MSDI - 多尺度空洞特征提取】
        if self.use_msdi:
            out_a = self.inception_a(x_cnn) 
            out_b = self.inception_b(x_cnn) 
            out_c = self.inception_c(x_cnn) 
            out_inception = out_a + out_b + out_c + x_cnn
        else:
            # 退化为普通单尺度卷积
            out_a = self.inception_a(x_cnn)
            out_inception = out_a + x_cnn

        out_inception = self.bn(out_inception)
        out_inception = F.relu(out_inception)           
        cnn_out = F.dropout(out_inception, self.dropout, training=self.training)

        # --- 第二阶段：Transformer 后端 ---
        x_transformer = cnn_out.permute(0, 2, 1) 
        
        # 🟢【消融节点 3：Transformer - 全局时间特征提取】
        if self.use_transformer:
            temporal_out = self.temporal_encoder(x_transformer) 
        else:
            temporal_out = x_transformer
        
        node_features = temporal_out[:, -1, :] 

        # --- 第三阶段：GAT 空间交互 ---
        spatial_out = self.gat(node_features, edge_index) 
        spatial_out = F.relu(spatial_out)

        # 🟢【消融节点 4：TASA - 输出端时间跳跃拼接】
        if self.use_tasa:
            current_time_emb = time_emb[0, -1, :].unsqueeze(0).expand(spatial_out.shape[0], -1) 
            final_features = torch.cat([spatial_out, current_time_emb], dim=-1) 
        else:
            final_features = spatial_out

        # --- 第四阶段：预测头 ---
        pred_residual = self.linear(final_features) # [N, 9]
        
        # 🟢【消融节点 5：残差学习】
        if self.use_residual:
            last_known_traffic = traffic_feat[:, -1:] # [N, 1]
            pred = last_known_traffic + pred_residual
        else:
            pred = pred_residual

        return pred