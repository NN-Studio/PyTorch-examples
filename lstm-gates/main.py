"""入口文件：把四段检查依次跑一遍。

运行方式（在本目录下）：
    python main.py

文件分工：
    model.py   纯手写的 LSTM cell（三个门全部摊开）
    checks.py  官方输出说明、权重搬运、逐步对齐、单步手算
"""

import torch
import torch.nn as nn

from checks import (build_hand_cell, describe_official, hand_calc_example,
                    print_param_count, run_step_by_step)

torch.manual_seed(0)

INPUT_SIZE = 3      # 每个时间步的特征数
HIDDEN_SIZE = 8     # 隐藏状态（同时也是细胞状态）的维度

# ============================================================
# 一、先看一眼官方 LSTM 的输出长什么样
# ============================================================
official = nn.LSTM(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, batch_first=True)

# 2 个样本，5 个时间步，每个时间步 3 个特征
x = torch.randn(2, 5, INPUT_SIZE)
output, h_n, c_n = describe_official(official, x)

print_param_count(official, INPUT_SIZE, HIDDEN_SIZE)
print()

# ============================================================
# 二、手写 cell，权重对齐，逐步跑一遍
# ============================================================
hand = build_hand_cell(official, INPUT_SIZE, HIDDEN_SIZE)
hand_output = run_step_by_step(hand, x, HIDDEN_SIZE)

print("手写结果与官方结果的最大差值：", torch.abs(hand_output - output).max().item())
print("（预期在 1e-7 量级，也就是说只差浮点误差）")
print()

# ============================================================
# 三、单步手算，把四行公式走一遍
# ============================================================
hand_calc_example()
