"""入口文件：造数据 -> 两个模型各训一遍 -> 在"简单路况"和"更难路况"上对比。

运行方式（在本目录下）：
    python main.py

文件分工：
    data.py   车道模拟 + PD 专家 + 数据集
    model.py  19 单元的液态网络与 LSTM 对照
    train.py  模仿学习训练循环与评估
"""

import random

from data import build_set
from model import LiquidPolicy, LSTMPolicy
from train import count_params, evaluate, train

import torch

torch.manual_seed(0)
random.seed(0)

# ============================================================
# 一、三份数据：训练 / 同难度测试 / 更难测试
# ============================================================
x_train, y_train = build_set(episodes=30, offset_range=1.5)
x_test, y_test = build_set(episodes=10, offset_range=1.5)
x_hard, y_hard = build_set(episodes=10, offset_range=3.0)   # 偏差范围翻倍，相当于没见过的路况

print("训练样本 %d，测试样本 %d" % (len(x_train), len(x_test)))
print()

# ============================================================
# 二、训练
# ============================================================
print("液态网络（19 单元）：")
liquid = train(LiquidPolicy(), x_train, y_train, "liquid")

print("\nLSTM（19 单元）：")
lstm = train(LSTMPolicy(), x_train, y_train, "lstm")
print()

# ============================================================
# 三、并排对比
# ============================================================
print("%-12s %10s %12s %12s" % ("模型", "参数量", "常规路况 MSE", "偏差翻倍 MSE"))
print("%-12s %10d %12.4f %12.4f" % (
    "液态 19 单元", count_params(liquid),
    evaluate(liquid, x_test, y_test), evaluate(liquid, x_hard, y_hard)))
print("%-12s %10d %12.4f %12.4f" % (
    "LSTM 19 单元", count_params(lstm),
    evaluate(lstm, x_test, y_test), evaluate(lstm, x_hard, y_hard)))
print()
print("重点看最后一列：训练时没见过的偏差范围，谁掉得少。")
print("参数量的差距不是为了炫技，是为了能在端侧实时跑。")
