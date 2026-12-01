"""模型部分：一个不调用 nn.LSTM、纯手写的 LSTM cell。

写成这样是为了让三个门"看得见"：
    门 f  遗忘门，旧的记忆留多少
    门 i  输入门，新的内容写多少
    候选 g 候选值，这次想写什么
    门 o  输出门，这一刻对外说多少

权重顺序必须和 PyTorch 保持一致（i, f, g, o），否则拷权重会对不上。
"""

import math

import torch
import torch.nn as nn


class LSTMCellByHand(nn.Module):
    """单步的 LSTM 单元：吃进 (x, (h, c))，吐出 (h, c)。"""

    def __init__(self, input_size, hidden_size):
        super(LSTMCellByHand, self).__init__()
        self.hidden_size = hidden_size

        # 四组权重：输入门 i、遗忘门 f、候选值 g、输出门 o
        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(4 * hidden_size))
        self.bias_hh = nn.Parameter(torch.empty(4 * hidden_size))

        # 初始化方式与 nn.LSTM 的默认一致：均匀分布 ±1/sqrt(hidden_size)
        stdv = 1.0 / math.sqrt(hidden_size)
        for p in self.parameters():
            nn.init.uniform_(p, -stdv, stdv)

    def forward(self, x, state):
        h_prev, c_prev = state

        # 1. 一次性算出四组门的"加权和"
        gates = x @ self.weight_ih.T + self.bias_ih + h_prev @ self.weight_hh.T + self.bias_hh

        # 2. 按 i f g o 的顺序切成四份
        i_pre, f_pre, g_pre, o_pre = gates.chunk(4, dim=1)

        # 3. 三个门过 sigmoid（压到 0~1，相当于水龙头的开度），候选值过 tanh（压到 -1~1）
        i = torch.sigmoid(i_pre)   # 输入门：这次写几成
        f = torch.sigmoid(f_pre)   # 遗忘门：旧的留几成
        g = torch.tanh(g_pre)      # 候选值：这次想写的内容
        o = torch.sigmoid(o_pre)   # 输出门：这次对外说几成

        # 4. 传送带：旧记忆按 f 留，新内容按 i 写
        c = f * c_prev + i * g

        # 5. 账本转成对外的输出
        h = o * torch.tanh(c)

        return h, c
