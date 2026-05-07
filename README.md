# TPLLM

基于预训练大语言模型的交通预测框架

## 项目简介

本项目是对论文 **"TPLLM: A Traffic Prediction Framework Based on Pretrained Large Language Models"** 的代码复现实现。

TPLLM 创新性地将预训练大语言模型（GPT2）应用于交通流量预测任务，通过以下核心模块实现高效的时间序列预测：

- **TrafficEmbedding**：交通数据嵌入层，将原始交通数据转换为高维向量表示
- **TPLLM-Lite**：基于 GPT2 的轻量级预测模型，利用预训练语言模型的知识进行时序预测

## 技术架构

```
输入交通数据 → TrafficEmbedding → GPT2 Backbone → 预测输出
     ↓              ↓                ↓              ↓
  时序信号      维度映射        序列建模        回归预测
 (1维序列)    (1维→768维)    (自注意力机制)   (未来值预测)
```

### 核心组件

| 组件 | 说明 |
|------|------|
| `TrafficEmbedding` | 一维卷积嵌入层，将交通数据映射到 GPT2 隐藏维度 |
| `TPLLM_Lite` | 主模型，包含 GPT2 backbone 和回归头 |
| `create_dataset` | 数据集构建工具，支持滑动窗口分割 |

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.0+
- NumPy
- Matplotlib

## 安装指南

```bash
# 1. 克隆仓库
git clone https://github.com/your-repo/TPLLM.git
cd TPLLM

# 2. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 或使用 pip 直接安装核心依赖
pip install torch transformers numpy matplotlib
```

## 快速开始

### 数据说明

项目使用模拟正弦波数据作为演示：

```python
# 生成模拟交通数据（正弦波 + 高斯噪声）
traffic_data = np.sin(t) + np.random.normal(0, 0.1, time_steps)
```

### 运行训练与预测

```bash
python main.py
```

训练完成后，预测结果将保存为 `sine_prediction.png`。

### 代码结构解析

```python
# 1. 环境验证
import torch
from transformers import GPT2Config, GPT2Model

# 2. 数据准备
X, y = create_dataset(traffic_data, lookback=12)  # 滑动窗口大小12

# 3. 模型构建
model = TPLLM_Lite(lookback=12)

# 4. 训练配置
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 5. 训练循环
for epoch in range(num_epochs):
    # 前向传播、损失计算、反向传播、参数更新
    ...

# 6. 预测与可视化
model.eval()
preds = model(X)
```

### 超参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `lookback` | 12 | 输入序列长度（时间窗口） |
| `d_model` | 768 | 嵌入维度（与 GPT2 隐藏层一致） |
| `lr` | 0.0001 | 学习率 |
| `batch_size` | 16 | 批大小 |
| `num_epochs` | 100 | 训练轮数 |

## 项目文件结构

```
TPLLM/
├── main.py              # 主程序入口
├── requirements.txt     # 依赖列表
├── README.md            # 中文说明文档
├── README.en.md         # English documentation
├── LICENSE              # 项目许可证
└── sine_prediction.png  # 预测结果输出
```

## 实验结果

使用正弦波数据验证模型效果：

- 损失函数：MSE（均方误差）
- 训练轮数：100 epochs
- 模型能够有效捕捉周期性模式并进行未来值预测

## 未来改进方向

1. **真实数据集支持**：集成 PEMS-BAY、METR-LA 等真实交通数据集
2. **模型变体**：尝试 GPT2-medium/large 等更大规模预训练模型
3. **多步预测**：扩展为多步未来预测能力
4. **对比实验**：与传统时序模型（LSTM、GRU、Transformer）对比

## 注意事项

- 本项目为学术研究用途的代码复现
- 如需应用于实际交通预测系统，请参考原论文进行充分验证
- 模拟数据仅用于验证框架可行性

## 致谢

本代码基于论文 **"TPLLM: A Traffic Prediction Framework Based on Pretrained Large Language Models"** 实现，遵循其核心设计思想。

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件
