"""训练与评估部分：训练循环、混淆矩阵、阈值扫描。

质检场景的特殊之处：
    1. 类别极不平衡 -> 准确率是废指标，要分开看漏检和误检
    2. 阈值不是模型参数，是业务参数 -> 所以要扫，而不是取 0.5
"""

import torch
import torch.nn as nn

from data import augment


def train(model, x_train, y_train, epochs=60, lr=0.001, batch_size=32, log_every=10):
    criterion = nn.BCEWithLogitsLoss()     # 二分类，输出是 logits，不加 sigmoid
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_train))

        total_loss = 0.0
        n_batches = 0

        for i in range(0, len(x_train), batch_size):
            idx = perm[i:i + batch_size]

            # 只对训练数据做增广；验证集永远保持干净
            batch = augment(x_train[idx].clone())
            loss = criterion(model(batch).squeeze(-1), y_train[idx].squeeze(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        # 打印整轮平均值，而不是最后一个 batch 的值：
        # 缺陷样本只占 8%，碰到一个"全是好品"的 batch 损失会接近 0，
        # 碰到"混了几个缺陷"的 batch 又可能飙到 4 以上，单个 batch 的读数没有意义
        if (epoch + 1) % log_every == 0:
            print("epoch %2d  loss %.4f" % (epoch + 1, total_loss / n_batches))

    return model


def inspect(model, x, y, threshold):
    """给定阈值，返回四个数：正确拦截、漏检、误检、正确放行。"""
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(x).squeeze(-1))

    pred = (prob >= threshold).float()
    label = y.squeeze(-1)

    tp = ((pred == 1) & (label == 1)).sum().item()   # 正确拦下
    fn = ((pred == 0) & (label == 1)).sum().item()   # 漏检：缺陷判成好品
    fp = ((pred == 1) & (label == 0)).sum().item()   # 误检：好品判成缺陷
    tn = ((pred == 0) & (label == 0)).sum().item()   # 正确放行

    return tp, fn, fp, tn


def scan_thresholds(model, x, y, start=0.1, end=0.9, step=0.1):
    """从低到高扫一遍阈值，观察漏检率和误检率怎么此消彼长。"""
    rows = []
    t = start

    while t <= end + 1e-9:
        tp, fn, fp, tn = inspect(model, x, y, round(t, 1))
        miss_rate = fn / (tp + fn) * 100 if (tp + fn) else 0.0     # 漏检率
        false_rate = fp / (fp + tn) * 100 if (fp + tn) else 0.0    # 误检率
        rows.append((round(t, 1), miss_rate, false_rate))
        t += step

    return rows


def fmt(n, total):
    """把 3/15 打印成 3/15（20.0%）"""
    return "%d/%d（%.1f%%）" % (n, total, n / total * 100 if total else 0)
