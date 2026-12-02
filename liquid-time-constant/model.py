"""模型部分：一个最简的液态神经元，以及用来对照的 LSTM。

液态神经元的核心只有一句：
    dh/dt = -h/τ + tanh(Wx*x + Wh*h + b)
关键差别在 τ —— 它由当前输入现算，而不是训练完就锁死的常数。
"""

import torch
import torch.nn as nn


class LiquidRNN(nn.Module):
    """液态网络主体：逐步积分，把状态往前推。"""

    def __init__(self, input_size=2, hidden_size=16):
        super(LiquidRNN, self).__init__()
        self.hidden_size = hidden_size

        self.w_x = nn.Linear(input_size, hidden_size)               # 输入驱动
        self.w_h = nn.Linear(hidden_size, hidden_size, bias=False)   # 自身状态回流
        self.w_tau = nn.Linear(input_size, hidden_size)              # 学 τ：这一步该记多久
        self.bias = nn.Parameter(torch.zeros(hidden_size))

        self.avg_tau = None   # 训练后可以取出来看看 τ 大概是多少

    def forward(self, x, dt):
        """x: [B, T, 特征]，dt: [B, T] —— dt 就是每一步过去的时间。"""
        B, T, _ = x.shape
        h = torch.zeros(B, self.hidden_size)
        taus = []

        for t in range(T):
            # softplus 保证 τ 永远是正数，加 0.1 防止除零
            tau = torch.nn.functional.softplus(self.w_tau(x[:, t])) + 0.1

            # 状态按 τ 自身衰减，同时被当前输入推动
            drive = torch.tanh(self.w_x(x[:, t]) + self.w_h(h) + self.bias)

            # 这一步过去了 dt 这么久，用解析解把状态推过去：
            #   dh/dt = -h/τ + drive  ⇒  h(t+dt) = h·e^(-dt/τ) + drive·(1 - e^(-dt/τ))
            #
            # 为什么不用"显式欧拉"（h + dt*dh/dt）：这里的 dt 在 0.5~2.0、τ 最小只有 0.1，
            # dt/τ 轻松超过 2，而显式欧拉要求 dt/τ < 2 才稳定，否则一步比一步放大，
            # 几十个时间步后就会爆成 1e27 这种数字。解析解对任意 dt/τ 都稳定。
            decay = torch.exp(-dt[:, t].unsqueeze(-1) / tau)
            h = h * decay + drive * (1.0 - decay)
            taus.append(tau)

        self.avg_tau = torch.stack(taus, dim=1).mean().item()
        return h


class LiquidForecaster(nn.Module):
    """液态网络 + 线性头：读完整段序列，预测最后一个时间点的下一个值。"""

    def __init__(self, input_size=2, hidden_size=16):
        super(LiquidForecaster, self).__init__()
        self.liquid = LiquidRNN(input_size, hidden_size)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x, dt):
        return self.head(self.liquid(x, dt))


class LSTMForecaster(nn.Module):
    """对照组：同样的特征、同样的 dt（dt 已经塞进 x 里），只是换成 LSTM。"""

    def __init__(self, input_size=2, hidden_size=16):
        super(LSTMForecaster, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x, dt):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :])
