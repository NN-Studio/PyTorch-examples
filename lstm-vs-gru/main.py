import time
import torch
import torch.nn as nn

torch.manual_seed(0)

# ============================================================
# 一、造一个"必须记住前面"的任务
# ============================================================
# 每条样本长 20 步，每步 2 个特征：[数值, 标记位]。
# 随机某个位置的标记位是 1，模型要在读完整条序列后，输出那个位置的数值。
# 也就是说：模型得把"标记位出现的那一刻"一直记到序列末尾，最长要跨 19 步。
SEQ_LEN = 20
INPUT_SIZE = 2
HIDDEN_SIZE = 16
BATCH_SIZE = 32


def make_batch(batch_size, seq_len=SEQ_LEN):
    values = torch.rand(batch_size, seq_len)
    cues = torch.zeros(batch_size, seq_len)
    pos = torch.randint(0, seq_len, (batch_size,))
    cues[torch.arange(batch_size), pos] = 1.0

    x = torch.stack([values, cues], dim=-1)          # [B, T, 2]
    y = values[torch.arange(batch_size), pos].unsqueeze(-1)   # [B, 1]
    return x, y


# ============================================================
# 二、两个模型，除了 cell 不同，其他完全一样
# ============================================================
class SeqRegressor(nn.Module):
    def __init__(self, cell="lstm", input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE):
        super(SeqRegressor, self).__init__()
        if cell == "lstm":
            self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        else:
            self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # LSTM 返回 (output, (h_n, c_n))，GRU 返回 (output, h_n)，这里都只取 output
        output, _ = self.rnn(x)
        # 只取最后一个时间步的隐藏状态，接一个线性层做回归
        return self.head(output[:, -1, :])


# ============================================================
# 三、训练一个小函数，顺便记录耗时
# ============================================================
def train(cell, epochs=60):
    model = SeqRegressor(cell)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    params = sum(p.numel() for p in model.parameters())
    print("=" * 46)
    print("%s  参数量 %d" % (cell.upper(), params))

    start = time.time()
    loss = None
    for epoch in range(epochs):
        x, y = make_batch(BATCH_SIZE)
        loss = criterion(model(x), y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print("  epoch %3d  loss %.4f" % (epoch + 1, loss.item()))

    cost = time.time() - start
    print("  总耗时 %.2f 秒，平均每轮 %.4f 秒" % (cost, cost / epochs))
    return params, cost / epochs, loss.item()


lstm_params, lstm_time, lstm_loss = train("lstm")
gru_params, gru_time, gru_loss = train("gru")

# ============================================================
# 四、把两个结果并排看一眼
# ============================================================
print("=" * 46)
print("%-6s %10s %12s %10s" % ("cell", "参数量", "每轮耗时(秒)", "最终 loss"))
print("%-6s %10d %12.4f %10.4f" % ("LSTM", lstm_params, lstm_time, lstm_loss))
print("%-6s %10d %12.4f %10.4f" % ("GRU", gru_params, gru_time, gru_loss))
print()
print("参数量之比：%.1f%%（GRU 是 LSTM 的四分之三）" % (gru_params / lstm_params * 100))
print("注意：参数少不等于效果差。这条任务上两个模型都能收敛，")
print("差别主要在训练成本上——这才是真实项目里选型的依据。")
