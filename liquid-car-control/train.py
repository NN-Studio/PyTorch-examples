"""训练部分：模仿学习的训练循环与评估。

这一篇的重点不在训练技巧，而在"测试集要比训练集难"：
训练用 offset_range=1.5，测试再拉一个 3.0 的版本，
才看得出模型是学到了规律，还是背下了路况。
"""

import torch
import torch.nn as nn


def train(model, x_train, y_train, name, epochs=400, lr=0.005, batch_size=128, log_every=100):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        perm = torch.randperm(len(x_train))      # 每个 epoch 打乱一次顺序

        for i in range(0, len(x_train), batch_size):
            idx = perm[i:i + batch_size]

            loss = criterion(model(x_train[idx]), y_train[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % log_every == 0:
            print("  %s epoch %3d  loss %.4f" % (name, epoch + 1, loss.item()))

    return model


def evaluate(model, x, y):
    """在给定集合上算 MSE。"""
    with torch.no_grad():
        return nn.MSELoss()(model(x), y).item()


def count_params(model):
    return sum(p.numel() for p in model.parameters())
