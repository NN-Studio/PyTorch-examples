"""数据部分：造一段连续物理过程，采样间隔故意做成不均匀。

这是液态网络想解决的问题现场：
    信号的"真实时间"在往前走，但采样点之间的间隔忽长忽短。
    模型如果不知道"这次过去了多久"，就只能瞎猜。
"""

import math
import random

import torch

SEQ_LEN = 30        # 每条样本采 30 个点


def y_of_t(t):
    """被采样的连续信号：两个正弦叠加，快慢并存。"""
    return math.sin(0.5 * t) + 0.3 * math.sin(1.7 * t)


def make_batch(batch_size=32, seq_len=SEQ_LEN):
    """造一批样本。

    每条样本：
        从一个随机时刻开始，每次采样间隔 dt 在 0.5~2.0 之间随机
        输入特征是 [当前值, 这次流逝了多久]
        标签是"最后一个采样点再往后 1.0 秒"的真值

    也就是说，模型必须知道时间过去了多久，才能算对。
    """
    xs, dts, ys = [], [], []

    for _ in range(batch_size):
        t = random.uniform(0, 10)
        steps, dt_list = [], []

        for _ in range(seq_len):
            dt = random.uniform(0.5, 2.0)
            steps.append([y_of_t(t), dt])
            dt_list.append(dt)
            t += dt

        xs.append(steps)
        dts.append(dt_list)
        ys.append([y_of_t(t + 1.0)])

    return (torch.tensor(xs, dtype=torch.float32),      # [B, T, 2]
            torch.tensor(dts, dtype=torch.float32),     # [B, T]
            torch.tensor(ys, dtype=torch.float32))      # [B, 1]
