"""校验部分：三组对照，证明手写的 cell 和官方 nn.LSTM 是同一件东西。

1. describe_official  看官方输出里各个张量是什么
2. copy_weights       把官方权重原样搬进手写 cell
3. run_step_by_step   逐个时间步跑，和官方结果比差值
4. hand_calc_example  单输入单隐藏，把四行公式做一个最小手算
"""

import math

import torch

from model import LSTMCellByHand


def describe_official(official, x):
    """把官方的返回值打印出来，顺便讲清楚每个张量对应公式里的谁。"""
    output, (h_n, c_n) = official(x)

    print("output.shape =", tuple(output.shape))  # (样本数, 时间步, hidden)：每个时间步的 h
    print("h_n.shape    =", tuple(h_n.shape))     # (层数, 样本数, hidden)：最后一个时间步的 h
    print("c_n.shape    =", tuple(c_n.shape))     # (层数, 样本数, hidden)：最后一个时间步的 C（账本）

    return output, h_n, c_n


def print_param_count(official, input_size, hidden_size):
    """对照参数量公式：4 组权重 + 4 组偏置。"""
    actual = sum(p.numel() for p in official.parameters())
    expected = 4 * hidden_size * input_size + 4 * hidden_size * hidden_size + 4 * hidden_size * 2
    print("LSTM 参数量：%d   公式算出：%d" % (actual, expected))


def build_hand_cell(official, input_size, hidden_size):
    """把官方 LSTM 的权重原样搬到手写 cell，让两边从同一个起点出发。"""
    hand = LSTMCellByHand(input_size, hidden_size)
    hand.weight_ih.data.copy_(official.weight_ih_l0)
    hand.weight_hh.data.copy_(official.weight_hh_l0)
    hand.bias_ih.data.copy_(official.bias_ih_l0)
    hand.bias_hh.data.copy_(official.bias_hh_l0)
    return hand


def run_step_by_step(hand, x, hidden_size):
    """逐个时间步调用手写 cell，再和官方输出比。"""
    h = torch.zeros(x.shape[0], hidden_size)
    c = torch.zeros(x.shape[0], hidden_size)

    hand_output = []
    for t in range(x.shape[1]):
        h, c = hand(x[:, t, :], (h, c))
        hand_output.append(h)

    return torch.stack(hand_output, dim=1)


def hand_calc_example():
    """最小手算：单输入、单隐藏，把四行公式走一遍。

    令 x = 1.0，h 上一刻 = 0.5，C 上一刻 = 0.8，四组权重取下面这几个数。
    """
    tiny = LSTMCellByHand(input_size=1, hidden_size=1)

    with torch.no_grad():
        # 输入权重：i / f / g / o
        tiny.weight_ih[0:1] = 0.3
        tiny.weight_ih[1:2] = 0.5
        tiny.weight_ih[2:3] = 0.4
        tiny.weight_ih[3:4] = 0.2

        # 状态权重：i / f / g / o
        tiny.weight_hh[0:1] = -0.2
        tiny.weight_hh[1:2] = 0.8
        tiny.weight_hh[2:3] = 0.6
        tiny.weight_hh[3:4] = 0.4

        # 输入偏置，状态偏置清零
        tiny.bias_ih[0:1] = 0.2
        tiny.bias_ih[1:2] = 0.1
        tiny.bias_ih[2:3] = 0.0
        tiny.bias_ih[3:4] = 0.0
        tiny.bias_hh.zero_()

        x_t = torch.tensor([[1.0]])
        h_prev = torch.tensor([[0.5]])
        c_prev = torch.tensor([[0.8]])

        gates = x_t @ tiny.weight_ih.T + tiny.bias_ih + h_prev @ tiny.weight_hh.T
        i_pre, f_pre, g_pre, o_pre = gates.chunk(4, dim=1)

        i = torch.sigmoid(i_pre).item()
        f = torch.sigmoid(f_pre).item()
        g = torch.tanh(g_pre).item()
        o = torch.sigmoid(o_pre).item()

        c_t = f * 0.8 + i * g
        h_t = o * math.tanh(c_t)

    print("遗忘门 f   = %.4f" % f)
    print("输入门 i   = %.4f" % i)
    print("候选值 g   = %.4f" % g)
    print("输出门 o   = %.4f" % o)
    print("旧记忆留下 = %.4f" % (f * 0.8))
    print("新内容写入 = %.4f" % (i * g))
    print("C(t)       = %.4f" % c_t)
    print("tanh(C)    = %.4f" % math.tanh(c_t))
    print("h(t)       = %.4f" % h_t)
    print("（可以看到：账本 C 从 0.8 变成 0.9467，而对外输出 h 只有 0.4420——因为输出门只开了一半）")
