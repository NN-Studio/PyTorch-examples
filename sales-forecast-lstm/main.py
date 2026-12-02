"""入口文件：只负责把"数据 -> 模型 -> 训练 -> 评估"串起来，不写具体算法。

运行方式（在本目录下）：
    python main.py

文件分工：
    data.py   造数据、切窗口、归一化
    model.py  LSTM 回归网络
    train.py  训练循环、误差指标、基线、残差分析
"""

import random

import torch

from data import TOTAL_DAYS, TRAIN_RATIO, Normalizer, build_samples, build_series
from model import Forecaster
from train import build_baselines, mae, mape, residual_by_weekday, train_model

torch.manual_seed(0)
random.seed(0)

# ============================================================
# 第一步：造数据，按时间切分
# ============================================================
series = build_series()
n_train_end = int(TOTAL_DAYS * TRAIN_RATIO)
normalizer = Normalizer(series[:n_train_end])          # 归一化只看训练集
X, Y, target_day = build_samples(series, normalizer)

# 关键：按目标日期切分，绝不能随机打乱
train_mask = torch.tensor([d < n_train_end for d in target_day])
X_train, Y_train = X[train_mask], Y[train_mask]
X_test, Y_test = X[~train_mask], Y[~train_mask]
test_day = [d for d in target_day if d >= n_train_end]

print("样本总数 %d，训练 %d，验证 %d" % (len(Y), len(Y_train), len(Y_test)))
print("训练集销量范围：%.0f ~ %.0f" % (normalizer.vmin, normalizer.vmax))
print()

# ============================================================
# 第二步：训练
# ============================================================
model = train_model(
    Forecaster(),
    X_train, Y_train,
    X_test, Y_test,
    epochs=300, lr=0.01,
)
print()

model.eval()
with torch.no_grad():
    pred_test = model(X_test)

# ============================================================
# 第三步：先看基线，再看模型
# ============================================================
actual = torch.tensor([series[d] for d in test_day]).unsqueeze(-1)
base_today, base_last_week = build_baselines(series, test_day, normalizer)

print("%-14s %10s %10s" % ("预测器", "MAE(个)", "MAPE(%)"))
print("%-14s %10.1f %10.1f" % ("基线：明天=今天",
                               mae(normalizer.denorm(base_today), actual),
                               mape(normalizer.denorm(base_today), actual)))
print("%-14s %10.1f %10.1f" % ("基线：上周同日",
                               mae(normalizer.denorm(base_last_week), actual),
                               mape(normalizer.denorm(base_last_week), actual)))
print("%-14s %10.1f %10.1f" % ("LSTM",
                               mae(normalizer.denorm(pred_test), actual),
                               mape(normalizer.denorm(pred_test), actual)))
print()
print("注意：模型打不过基线，就不值得上线。先看这两行基线再谈模型。")
print()

# ============================================================
# 第四步：误差分析，回答"错在哪儿"
# ============================================================
print("残差按星期几分组（平均偏差，正数=预测偏高）：")
for name, value, count in residual_by_weekday(
        normalizer.denorm(pred_test), actual, test_day):
    print("  %s  %6.1f 个（%d 天）" % (name, value, count))
print()

# ============================================================
# 第五步：挑几天，把预测和真实并排看一眼
# ============================================================
print("%-8s %10s %10s %10s" % ("日期(第n天)", "真实", "预测", "残差"))
for i in range(0, min(10, len(test_day))):
    print("%-8d %10.1f %10.1f %10.1f" % (
        test_day[i],
        actual[i].item(),
        normalizer.denorm(pred_test[i]).item(),
        (normalizer.denorm(pred_test[i]) - actual[i]).item(),
    ))
