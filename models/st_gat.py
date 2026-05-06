import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

# ==========================================
# 🚀 升级版 1: 门控多尺度空洞初始模块 (Gated_MSDI)
# ==========================================
class Gated_MSDI(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # 使用 1, 3, 6 空洞率，完全对齐你原来的感受野，但架构大换血
        self.dilations = [1, 3, 6] 
        
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        
        for d in self.dilations:
            # Padding 保证卷积后序列长度（时间步）不变
            self.filter_convs.append(nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d, padding=d))
            self.gate_convs.append(nn.Conv1d(d_model, d_model, kernel_size=3, dilation=d, padding=d))
            
        # 多尺度特征拼接后的降维融合层
        self.feature_fusion = nn.Conv1d(d_model * len(self.dilations), d_model, kernel_size=1)
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, x):
        # x shape: [Batch*Nodes, Channels, Time]
        multi_scale_features = []
        
        for i in range(len(self.dilations)):
            # 门控机制：Filter 提取信息，Gate 控制信息流出
            f_out = torch.tanh(self.filter_convs[i](x))
            g_out = torch.sigmoid(self.gate_convs[i](x))
            multi_scale_features.append(f_out * g_out)
            
        # 在通道维度拼接，保留所有尺度的差异性特征
        concat_out = torch.cat(multi_scale_features, dim=1)
        
        # 降维融合并加上残差
        fused_out = self.feature_fusion(concat_out)
        out = self.bn(fused_out + x)
        return F.relu(out)

# ==========================================
# 🚀 升级版 2: 真正的时间感知空间注意力 (Dynamic_TASA)
# ==========================================
class Dynamic_TASA(nn.Module):
    def __init__(self, d_model, heads=4, dropout=0.1):
        super().__init__()
        # 输入维度翻倍，因为我们要拼接全局时间上下文
        # 升级为 GATv2Conv，彻底解决原版 GAT 的静态注意力缺陷
        self.gat = GATv2Conv(in_channels=d_model * 2, out_channels=d_model, 
                             heads=heads, concat=False, dropout=dropout)
        
    def forward(self, x_spatial, x_temporal_context, edge_index):
        # 理论核心：将时间上下文拼接给节点，动态引导注意力权重
        time_aware_features = torch.cat([x_spatial, x_temporal_context], dim=-1)
        
        # 动态图聚合
        out = self.gat(time_aware_features, edge_index)
        return out


# ==========================================
# 🏆 终极主网络：ST_GAT
# ==========================================
class ST_GAT(torch.nn.Module):
    def __init__(self, in_channels, out_channels, n_nodes, heads=4, dropout=0.1, 
                 use_msdi=True, use_tasa=True, use_transformer=True, use_residual = True):
        super(ST_GAT, self).__init__()
        self.n_pred = out_channels
        self.n_hist = in_channels
        self.n_nodes = n_nodes
        self.dropout = dropout
        
        # 消融实验开关
        self.use_msdi = use_msdi
        self.use_tasa = use_tasa
        self.use_transformer = use_transformer
        self.use_residual = use_residual

        self.d_model = 64

        # --- 核心可学习参数 ---
        # 交通投影与位置编码
        self.traffic_proj = nn.Linear(1, self.d_model) 
        self.time_freq = nn.Parameter(torch.randn(1, 1, self.d_model // 2))
        self.time_phase = nn.Parameter(torch.randn(1, 1, self.d_model // 2))
        
        # 💡 发 Paper 必备：让模型自己学习依赖多少“捷径”
        # 初始权重给 0.5，让它自行权衡残差与复杂网络的比重
        self.alpha = nn.Parameter(torch.tensor([0.5])) 

        # --- 模块初始化 ---
        if self.use_msdi:
            self.msdi = Gated_MSDI(self.d_model)

        if self.use_transformer:
            # 🟢 修复梯度死锁：强制 norm_first=True
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model, nhead=4, dim_feedforward=256, 
                dropout=dropout, batch_first=True, norm_first=True
            )
            self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        if self.use_tasa:
            self.tasa = Dynamic_TASA(self.d_model, heads=heads, dropout=dropout)

        # 最终预测全连接层
        self.linear = nn.Linear(self.d_model * 2, self.n_pred)

    def forward(self, data, device):
        x = data.x.to(device, dtype=torch.float)
        edge_index = data.edge_index.to(device)
        traffic_feat = x  

        # --- 生成时间嵌入 ---
        time_idx_seq = torch.arange(self.n_hist, device=device).unsqueeze(0) 
        time_continuous = time_idx_seq / float(self.n_hist) 
        time_emb_sin = torch.sin(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb_cos = torch.cos(time_continuous.unsqueeze(-1) * self.time_freq + self.time_phase)
        time_emb = torch.cat([time_emb_sin, time_emb_cos], dim=-1) 

        traffic_proj = self.traffic_proj(traffic_feat.unsqueeze(-1)) 
        temporal_in = traffic_proj + time_emb

        # ========================================
        # 第一阶段：MSDI 前端多尺度提取
        # ========================================
        x_cnn = temporal_in.permute(0, 2, 1) # [N, 64, 24]
        
        if self.use_msdi:
            cnn_out = self.msdi(x_cnn)
        else:
            cnn_out = x_cnn  # 消融时旁路直通
            
        cnn_out = F.dropout(cnn_out, self.dropout, training=self.training)

        # ========================================
        # 第二阶段：Transformer 后端时序建模
        # ========================================
        x_transformer = cnn_out.permute(0, 2, 1) # [N, 24, 64]
        
        if self.use_transformer:
            temporal_out = self.temporal_encoder(x_transformer) 
        else:
            temporal_out = x_transformer # 消融时旁路直通
        
        # 分离出空间基础特征与全局时间上下文
        spatial_features = temporal_out[:, -1, :] 
        temporal_context = torch.mean(temporal_out, dim=1) 

        # ========================================
        # 第三阶段：TASA 动态空间交互
        # ========================================
        if self.use_tasa:
            spatial_out = self.tasa(spatial_features, temporal_context, edge_index)
            spatial_out = F.relu(spatial_out)
        else:
            spatial_out = spatial_features # 消融时只使用单节点特征

        # ========================================
        # 第四阶段：残差聚合与预测输出
 # ... 前面的各阶段网络结构保持不变 ...
        
        # ========================================
        # 第四阶段：残差聚合与预测输出
        # ========================================
        current_time_emb = time_emb[0, -1, :].unsqueeze(0).expand(spatial_out.shape[0], -1) 
        final_features = torch.cat([spatial_out, current_time_emb], dim=-1) 

        pred_residual = self.linear(final_features) # [N, 9]
        last_known_traffic = traffic_feat[:, -1:] # [N, 1]
        
        if self.training and torch.rand(1).item() < 0.05: 
            res_var = torch.var(pred_residual).item()
            print(f"\n[诊断] 动态Alpha权重: {self.alpha.item():.4f} | 复杂网络方差: {res_var:.4f}")

        # 👇 增加这里的 if-else 判断逻辑
        if self.use_residual:
            # 正常情况：动态平衡预测
            pred = (self.alpha * last_known_traffic) + pred_residual
        else:
            # 🚨 消融实验情况：切断捷径，纯靠复杂网络生吃数据！
            pred = pred_residual

        return pred