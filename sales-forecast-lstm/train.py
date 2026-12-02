"""训练与评估部分：训练循环、误差指标、朴素基线、残差分析。

这里刻意把"评估"和"训练"写在一起，因为它们是一套的：
只训练不评估，等于不知道模型到底能不能用。
"""

import torch
import torch.nn as nn


def train_model(model, X_train, Y_train, X_test, Y_test, epochs=300, lr=0.01, log_every=50):
    """标准训练循环，每一步都标了注释，方便对照文章里的五个动作。"""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        pred = model(X_train)                    # 前向
        loss = criterion(pred, Y_train)          # 算损失

        optimizer.zero_grad()                    # 清空上一轮的梯度
        loss.backward()                          # 反向求导
        optimizer.step()                         # 更新参数

        # 定期在验证集上再看一眼，防止训练集上"假收敛"
        if (epoch + 1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                vloss = criterion(model(X_test), Y_test)
            print("epoch %3d  train %.4f  val %.4f" % (epoch + 1, loss.item(), vloss.item()))

    return model


def mae(a, b):
    """平均绝对误差，单位是"个"：平均差几个。"""
    return (a - b).abs().mean().item()


def mape(a, b):
    """平均绝对百分比误差：平均差百分之几，用来做跨门店对比。"""
    return ((a - b).abs() / b.abs()).mean().item() * 100


def build_baselines(series, test_day, normalizer):
    """造两条朴素基线，用来判断模型值不值得上线。

    基线一：明天 = 今天（把窗口最后一个值原样搬过去）
    基线二：明天 = 上周同日（窗口第一个值）
    """
    base_today = torch.tensor([normalizer.norm(series[d - 1]) for d in test_day]).unsqueeze(-1)
    base_last_week = torch.tensor([normalizer.norm(series[d - 7]) for d in test_day]).unsqueeze(-1)
    return base_today, base_last_week


def residual_by_weekday(pred, actual, test_day):
    """把残差按星期几分组，回答"错在哪儿"这个问题。

    正数表示预测偏高。某个星期几系统性偏高，通常不是模型不够大，
    而是特征里少了东西（促销、天气、附近学校放假）。
    """
    residual = (pred - actual).squeeze(-1)
    result = []

    for dow, name in enumerate(["周一", "周二", "周三", "周四", "周五", "周六", "周日"]):
        idx = [i for i, d in enumerate(test_day) if d % 7 == dow]
        if idx:
            result.append((name, residual[idx].mean().item(), len(idx)))

    return result
