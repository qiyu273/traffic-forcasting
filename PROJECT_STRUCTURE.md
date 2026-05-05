# 项目结构说明

## 📁 完整目录结构

```
MSDI_2/
├── .vscode/
│   └── launch.json                  # VS Code 调试配置
├── data_loader/
│   ├── __init__.py                  # Python 包初始化文件
│   └── dataloader.py              # 数据加载器（支持 PeMSD7/4/8）
├── dataset/
│   ├── PEMS04/
│   │   ├── distance.csv           # ASTGCN 格式距离文件 (from, to, cost)
│   │   └── pems04.npz             # PeMSD4 流量数据 (307节点)
│   ├── PEMS07/
│   │   ├── PeMSD7_V_228.csv       # PeMSD7 车流量数据 (228节点)
│   │   └── PeMSD7_W_228.csv       # PeMSD7 权重矩阵 (228×228)
│   └── PEMS08/
│       ├── distance.csv           # ASTGCN 格式距离文件 (from, to, cost)
│       └── pems08.npz             # PeMSD8 流量数据 (170节点)
├── models/
│   ├── __init__.py                # Python 包初始化文件
│   ├── st_gat.py                  # MS-TA-Transformer 模型架构
│   └── trainer.py                 # 训练、测试和评估函数
├── utils/
│   ├── __init__.py                # Python 包初始化文件
│   └── math_utils.py              # 数学工具函数（Z-score、MAE、RMSE、MAPE）
├── runs/                            # 模型检查点目录（训练时自动生成）
│   └── model_*.pt                 # 训练保存的模型文件
├── main.py                          # 主入口文件（数据集控制器）
├── .gitignore                       # Git 忽略配置
├── README.md                        # 项目说明文档
├── PROJECT_STRUCTURE.md             # 本文件 - 项目结构详解
├── results.md                       # 实验结果记录
├── predicted_times.png              # 预测结果可视化图
└── spare_code.txt                   # 备用代码片段
```

## 📂 核心模块说明

### 1️⃣ **数据层 (data_loader/)**
- **[dataloader.py](file:///e:/gat/MSDI_2/data_loader/dataloader.py)**
  - `TrafficDataset` 类：自适应加载 CSV 和 NPZ 格式数据
  - `distance_to_weight` 函数：距离矩阵转换为权重矩阵
  - `get_splits` 函数：数据集切分（训练/验证/测试）

### 2️⃣ **模型层 (models/)**
- **[st_gat.py](file:///e:/gat/MSDI_2/models/st_gat.py)**
  - `ST_GAT` 类：MS-TA-Transformer 核心架构
    - 多尺度空洞卷积 (MSDI)
    - 时间注意力 (Transformer)
    - 空间注意力 (GAT)
  
- **[trainer.py](file:///e:/gat/MSDI_2/models/trainer.py)**
  - `model_train`：模型训练主函数
  - `model_test`：模型测试与可视化
  - `eval`：评估函数（MAE/RMSE/MAPE/R²）
  - `advanced_evaluation`：进阶评估（R² 决定系数）

### 3️⃣ **工具层 (utils/)**
- **[math_utils.py](file:///e:/gat/MSDI_2/utils/math_utils.py)**
  - `z_score` / `un_z_score`：归一化与反归一化
  - `MAE` / `RMSE` / `MAPE`：评估指标

### 4️⃣ **数据集 (dataset/)**
- **PeMSD7** (228节点)：传统 CSV 格式
- **PeMSD4** (307节点)：ASTGCN 格式 (NPZ + CSV)
- **PeMSD8** (170节点)：ASTGCN 格式 (NPZ + CSV)

## 🎯 数据集切换指南

在 [main.py](file:///e:/gat/MSDI_2/main.py#L14) 中修改：

```python
TARGET_DATASET = 'PeMSD4'  # 支持: 'PeMSD7', 'PeMSD4', 'PeMSD8'
```

所有配置都在 `DATASET_CONFIGS` 字典中统一管理。

## 🔧 运行流程

```
main.py (入口)
    ↓
加载数据集配置 (DATASET_CONFIGS)
    ↓
读取权重矩阵 (支持 CSV/NPZ)
    ↓
创建 TrafficDataset (自动识别格式)
    ↓
数据切分 (train/val/test)
    ↓
模型训练 (model_train)
    ↓
模型测试 (model_test)
    ↓
进阶评估 (advanced_evaluation)
```

## 📊 实验结果位置

- **预测可视化图**：[predicted_times.png](file:///e:/gat/MSDI_2/predicted_times.png)
- **评估指标记录**：[results.md](file:///e:/gat/MSDI_2/results.md)
- **模型检查点**：`runs/` 目录（训练时自动生成）

## 🎓 技术亮点

1. **数据格式自适应**：自动识别 CSV 和 NPZ 格式
2. **权重矩阵转换**：ASTGCN 三列格式 → N×N 矩阵
3. **多数据集统一接口**：通过配置字典一键切换
4. **完整评估体系**：MAE/RMSE/MAPE/R² 多维度评估
