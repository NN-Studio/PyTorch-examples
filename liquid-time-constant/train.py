"""训练部分：一个通用的训练函数，两个模型共用。

注意：这里每一轮都重新造一批数据（make_batch），
相当于数据是"无限"的，模型不容易记住具体样本，只能学规律。
"""

import torch
import torch.nn as nn

from data import make_batch


def train(model, name, epochs=200, lr=0.01, batch_size=32, log_every=50):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        x, dt, y = make_batch(batch_size)

        loss = criterion(model(x, dt), y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % log_every == 0:
            print("  %s epoch %3d  loss %.4f" % (name, epoch + 1, loss.item()))

    return model


def evaluate(model, x, dt, y):
    """在给定的一批数据上算 MSE。"""
    with torch.no_grad():
        return nn.MSELoss()(model(x, dt), y).item()
