"""模型部分：19 个单元的液态网络，以及同规模的 LSTM 对照组。

这里用的是全连接的液态单元（不是原论文里的 NCP 稀疏接线），
目的是把"时间常数随输入变化"这件事用最少的代码讲清楚。
"""

import torch
import torch.nn as nn

UNITS = 19      # 控制单元数量，就 19 个
DT = 0.1


class LiquidRNN(nn.Module):
    """液态网络主体：每个控制周期内部积分 4 小步。"""

    def __init__(self, input_size=3, hidden_size=UNITS):
        super(LiquidRNN, self).__init__()
        self.hidden_size = hidden_size

        self.w_x = nn.Linear(input_size, hidden_size)               # 输入驱动
        self.w_h = nn.Linear(hidden_size, hidden_size, bias=False)   # 单元之间互相影响
        self.w_tau = nn.Linear(input_size, hidden_size)              # 每个单元自己的 τ
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x):
        """x: [B, 3]，输出更新后的 19 维状态。"""
        h = torch.zeros(x.shape[0], self.hidden_size)

        for _ in range(4):
            tau = torch.nn.functional.softplus(self.w_tau(x)) + 0.1
            drive = torch.tanh(self.w_x(x) + self.w_h(h) + self.bias)
            h = h + (DT / 4) * (-h / tau + drive)

        return h


class LiquidPolicy(nn.Module):
    """液态网络 -> 转向角。"""

    def __init__(self):
        super(LiquidPolicy, self).__init__()
        self.liquid = LiquidRNN()
        self.head = nn.Linear(UNITS, 1)

    def forward(self, x):
        return self.head(self.liquid(x))


class LSTMPolicy(nn.Module):
    """对照组：同样是 19 个单元，但用 LSTM。"""

    def __init__(self):
        super(LSTMPolicy, self).__init__()
        self.rnn = nn.LSTM(3, UNITS, batch_first=True)
        self.head = nn.Linear(UNITS, 1)

    def forward(self, x):
        # 把单帧状态当成"长度为 1 的序列"
        output, _ = self.rnn(x.unsqueeze(1))
        return self.head(output[:, -1, :])
