"""数据部分：造一年的销量、按滑动窗口切成样本、做归一化。

只依赖 random 和 torch，不引入 pandas/numpy，保证复制下来就能跑。
真实项目里把 build_series 换成"读 CSV"即可，其余函数不用动。
"""

import random

import torch

WIN = 7            # 用过去 7 天的数据预测第 8 天
TOTAL_DAYS = 365   # 模拟一年的销量
TRAIN_RATIO = 0.8  # 前 80% 的日子用来训练


def build_series(days=TOTAL_DAYS, seed=0):
    """造一年的饭团销量。

    构成：基础销量 + 星期效应（周五六日更高）+ 偶发节假日 + 缓慢趋势 + 随机噪声。
    这样造出来的序列同时具备"可学的规律"和"学不完的噪声"，适合练手。
    """
    g = random.Random(seed)
    base = 120.0
    trend = 0.0
    out = []

    for d in range(days):
        dow = d % 7                                   # 0 = 周一
        week = 1.35 if dow in (4, 5, 6) else 1.0      # 周末效应
        holiday = 1.6 if d % 30 == 0 else 1.0         # 简化版的节假日
        trend += g.gauss(0, 0.15)                     # 缓慢增长或衰退
        out.append(max(0.0, base * week * holiday + trend + g.gauss(0, 6)))

    return out


class Normalizer:
    """最大最小值归一化。

    关键点：vmin/vmax 只用训练集来算。
    如果用全量数据算，等于提前告诉了模型"未来的最大值是多少"，是一种隐蔽的数据泄漏。
    """

    def __init__(self, train_values):
        self.vmin = min(train_values)
        self.vmax = max(train_values)

    def norm(self, v):
        """原始值 -> 0~1"""
        return (v - self.vmin) / (self.vmax - self.vmin)

    def denorm(self, v):
        """0~1 -> 原始值；v 可以是 float，也可以是 tensor"""
        return v * (self.vmax - self.vmin) + self.vmin


def build_samples(series, normalizer, win=WIN):
    """把一条时间序列切成 (样本, 标签)。

    每一步的输入特征是 8 维：[销量, 星期一的 one-hot ... 星期日的 one-hot]
    标签是第 win+1 天的销量。

    返回：
        X          形状 [样本数, win, 8]
        Y          形状 [样本数, 1]
        target_day 每条样本的标签对应"第几天"，后面按时间切分要用
    """
    X, Y, target_day = [], [], []

    for i in range(len(series) - win):
        steps = []
        for j in range(win):
            d = i + j
            onehot = [0.0] * 7
            onehot[d % 7] = 1.0              # 星期几做成 one-hot，而不是 1~7 的数字
            steps.append([normalizer.norm(series[d])] + onehot)

        X.append(steps)
        Y.append(normalizer.norm(series[i + win]))
        target_day.append(i + win)

    return (torch.tensor(X, dtype=torch.float32),
            torch.tensor(Y, dtype=torch.float32).unsqueeze(-1),
            target_day)
