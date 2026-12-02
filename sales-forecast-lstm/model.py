"""模型部分：只放网络结构，不放数据和训练逻辑。

改模型基本只改这里，训练流程不用动。
"""

import torch.nn as nn


class Forecaster(nn.Module):
    """读 7 天的序列，输出第 8 天的销量。

    结构：LSTM 负责读序列 -> 取最后一个时间步的隐藏状态 -> 一个线性层做回归。
    """

    def __init__(self, feat_size=8, hidden_size=16):
        super(Forecaster, self).__init__()

        # batch_first=True：输入形状是 [样本数, 时间步, 特征数]
        self.lstm = nn.LSTM(feat_size, hidden_size, batch_first=True)

        # 隐藏状态 -> 一个预测值
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)      # output: [样本数, 时间步, hidden_size]
        return self.head(output[:, -1, :])   # 只取最后一个时间步
