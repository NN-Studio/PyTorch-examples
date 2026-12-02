"""入口文件：训练两个模型，再看 τ 学到了什么、换个采样密度稳不稳。

运行方式（在本目录下）：
    python main.py

文件分工：
    data.py   造不等间隔采样的数据
    model.py  液态神经元 + 对照用的 LSTM
    train.py  训练与评估
"""

import random

import torch

from data import make_batch
from model import LiquidForecaster, LSTMForecaster
from train import evaluate, train

torch.manual_seed(0)
random.seed(0)

BATCH_SIZE = 32

# ============================================================
# 一、各训一个
# ============================================================
print("LSTM：")
lstm_model = train(LSTMForecaster(), "LSTM")

print("\n液态网络：")
liquid_model = train(LiquidForecaster(), "Liquid")

print("\n液态网络学到的平均时间常数 τ = %.3f" % liquid_model.liquid.avg_tau)
print("τ 是学出来的，不是人定的：数据里变化越快的部分，τ 会被压得越小。")
print()

# ============================================================
# 二、同一批数据上比一次
# ============================================================
x, dt, y = make_batch(200)
print("测试集 MSE  LSTM %.4f   液态 %.4f" % (
    evaluate(lstm_model, x, dt, y),
    evaluate(liquid_model, x, dt, y)))

# ============================================================
# 三、把采样密度改一下再试：dt 全部压到 0.2（相当于加密 5 倍）
# ============================================================
print("把 dt 全部改成 0.2（相当于传感器采样加密 5 倍）再算一次：")
dt_dense = torch.full_like(dt, 0.2)
print("测试集 MSE  LSTM %.4f   液态 %.4f" % (
    evaluate(lstm_model, x, dt_dense, y),
    evaluate(liquid_model, x, dt_dense, y)))

print("（具体数字会随种子变化，重点看的是趋势，不是小数点后几位）")
