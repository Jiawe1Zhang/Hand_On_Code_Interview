import torch 
import torch.nn 

gru = nn.GRU(
    input_size = 32,
    hidden_size = 128,
    num_layers = 1, 
    batch_first = True
)

x = torch.randn(4, 16, 32)

out, h_s = gru(x)


# %% [markdown]
"""
### `torch.nn.GRU` 核心说明

`torch.nn.GRU` 是 PyTorch 中用于处理**序列数据**（文本、时间序列、状态轨迹等）的循环神经网络层，可看作 `nn.LSTM` 的轻量简化版（参数更少、计算更快）。

#### 1. 核心直觉
- 读入序列的每一步时，更新一次**隐藏状态（记忆）h**。
- 内部通过两个门控机制控制记忆更新：
  - **重置门（Reset Gate）**：决定遗忘多少历史记忆。
  - **更新门（Update Gate）**：决定写入多少当前新信息。
- 相比 LSTM 同时维护细胞状态 c 和隐藏状态 h，GRU 只维护**单个隐藏状态 h**。

#### 2. 输入与输出维度（建议始终设置 `batch_first=True`）
- **输入 `x`**：`(batch_size, seq_len, input_size)`
  - 示例：一次输入 4 条序列，每条 10 个时间步，每步 16 维特征 -> `(4, 10, 16)`。
- **输出 `(output, h_n)`**：
  - **`output`**：`(batch_size, seq_len, hidden_size)` —— **每个时间步**的隐藏状态（全过程输出）。
  - **`h_n`**：`(num_layers, batch_size, hidden_size)` —— **最后一个时间步**的隐藏状态（最终总结）。

> **使用选择**：
> - **序列分类 / 单步预测**（只需整体总结）：取 `h_n[-1]` 或 `output[:, -1, :]`（形状为 `(batch_size, hidden_size)`）。
> - **序列标注 / Seq2Seq**（每步都需输出）：使用完整的 `output`。
> - **常见注意点**：即使设置 `batch_first=True`，`h_n` 的第 0 维依然是 `num_layers`，`batch_size` 在第 1 维。

#### 3. 代码示例（单层单向）
```python
import torch
import torch.nn as nn

# 1. 定义 GRU
gru = nn.GRU(
    input_size=16,    # 每个时间步的特征维度
    hidden_size=32,   # 隐藏状态维度（输出特征维度）
    num_layers=1,     # 堆叠层数
    batch_first=True  # 让 batch_size 位于第 0 维
)

# 2. 构造输入: (batch_size=4, seq_len=10, input_size=16)
x = torch.randn(4, 10, 16)

# 3. 前向传播（省略 h0 时默认全 0 初始化）
output, h_n = gru(x)

print(output.shape)  # torch.Size([4, 10, 32]) -> 全序列每步输出
print(h_n.shape)     # torch.Size([1, 4, 32])  -> 末步状态 (num_layers, batch, hidden)

# 取最后一层末步输出接全连接层: h_n[-1] -> (4, 32)
last_hidden = h_n[-1]
```
"""