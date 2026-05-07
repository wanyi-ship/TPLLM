# 环境搭建与基础验证
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import transformers
from transformers import GPT2Config, GPT2Model

print("所有依赖导入成功！")
print(f"PyTorch 版本: {torch.__version__}")
print(f"Transformers 版本: {transformers.__version__}")


# 生成模拟正弦波交通数据

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Config, GPT2Model

np.random.seed(42)
time_steps = 500
t = np.linspace(0, 20, time_steps)
traffic_data = np.sin(t) + np.random.normal(0, 0.1, time_steps)
traffic_data = (traffic_data - traffic_data.mean()) / traffic_data.std()

def create_dataset(data, lookback=12):
    X, y = [], []
    for i in range(len(data)-lookback):
        X.append(data[i:(i+lookback)])
        y.append(data[i+lookback])
    return np.array(X), np.array(y)

X, y = create_dataset(traffic_data)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
print(f"X shape: {X.shape}, y shape: {y.shape}")

# 构建 TPLLM 输入嵌入模块
class TrafficEmbedding(nn.Module):
    def __init__(self, input_dim=1, d_model=768):
        super().__init__()
        self.embedding = nn.Conv1d(in_channels=input_dim, out_channels=d_model, kernel_size=3, padding=1)
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim) -> (batch, input_dim, seq_len)
        x = x.permute(0, 2, 1)
        x = self.embedding(x)
        return x.permute(0, 2, 1)  # (batch, seq_len, d_model)

# 快速测试
test_emb = TrafficEmbedding()
dummy_x = torch.randn(4, 12, 1)
out = test_emb(dummy_x)
print(f"嵌入后形状: {out.shape}")  # 应为 (4, 12, 768)

# 构建 TPLLM‑Lite 模型
class TPLLM_Lite(nn.Module):
    def __init__(self, lookback=12):
        super().__init__()
        config = GPT2Config()
        self.gpt2 = GPT2Model(config)
        self.embedding = TrafficEmbedding(input_dim=1, d_model=config.n_embd)
        self.regressor = nn.Linear(config.n_embd, 1)
    
    def forward(self, x):
        embeds = self.embedding(x)                         # (batch, seq, 768)
        outputs = self.gpt2(inputs_embeds=embeds)
        last_hidden_state = outputs.last_hidden_state      # (batch, seq, 768)
        last_output = last_hidden_state[:, -1, :]          # (batch, 768)
        prediction = self.regressor(last_output)           # (batch, 1)
        return prediction

model = TPLLM_Lite()
print('模型参数量：', sum(p.numel() for p in model.parameters()))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

model.train()
num_epochs = 100                      # 跑更多轮以便收敛
batch_size = 16                       # 可自行调整
for epoch in range(num_epochs):
    total_loss = 0
    for i in range(0, len(X), batch_size):
        batch_X = X[i:i + batch_size]
        batch_y = y[i:i + batch_size]
        optimizer.zero_grad()        # 清空之前累积的梯度
        outputs = model(batch_X)    # 前向传播：输入 batch，得到预测值
        loss = criterion(outputs, batch_y) # 计算预测值 & 真实值的损失
        loss.backward()             # 反向传播：计算每个参数的梯度
        optimizer.step()            # 根据梯度更新参数
        total_loss += loss.item()
    
    if (epoch + 1) % 10 == 0:
        avg_loss = total_loss / len(X)
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')

model.eval()
with torch.no_grad():
    preds = model(X).squeeze()
    true_y = y.squeeze()

plt.plot(true_y[-200:].numpy(), label='真实值')
plt.plot(preds[-200:].numpy(), label='预测值')
plt.legend()
plt.title("TPLLM-Lite: Sine Wave Prediction (last 200 points)")

# 不弹窗，直接保存文件
plt.savefig('sine_prediction.png', dpi=150, bbox_inches='tight')
print("图片已保存，当前目录下的 sine_prediction.png")
plt.close()