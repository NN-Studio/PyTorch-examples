"""入口文件：合成数据 -> 训练 -> 混淆矩阵 -> 扫阈值。

运行方式（在本目录下）：
    python main.py

文件分工：
    data.py   合成缺陷图、数据集、增广
    model.py  迁移学习 / 小 CNN 两条路
    train.py  训练循环、混淆矩阵、阈值扫描
"""

import random

import torch

from data import build_set
from model import build_model
from train import fmt, inspect, scan_thresholds, train

torch.manual_seed(0)
random.seed(0)

USE_PRETRAINED = True     # 有网、能下到 ImageNet 权重时走迁移学习

# ============================================================
# 一、数据：类别不平衡的常态
# ============================================================
x_train, y_train = build_set(500, 45)      # 缺陷率约 8%
x_test, y_test = build_set(120, 15)

print("训练集 %d 张（缺陷 %d 张），测试集 %d 张（缺陷 %d 张）" % (
    len(x_train), int(y_train.sum()), len(x_test), int(y_test.sum())))
print()

# ============================================================
# 二、训练
# ============================================================
model = train(build_model(USE_PRETRAINED), x_train, y_train)
print()

# ============================================================
# 三、阈值 0.5 时的混淆矩阵
# ============================================================
print("阈值 0.50 时的混淆矩阵：")
tp, fn, fp, tn = inspect(model, x_test, y_test, 0.5)
n_good = int((y_test == 0).sum())
n_defect = int((y_test == 1).sum())

print("  正确放行(好品判好) %s" % fmt(tn, n_good))
print("  正确拦截(缺陷判坏) %s" % fmt(tp, n_defect))
print("  漏检(缺陷判好)     %s   ← 这一项最贵" % fmt(fn, n_defect))
print("  误检(好品判坏)     %s   ← 这一项会让产线停" % fmt(fp, n_good))
print()

# ============================================================
# 四、扫一遍阈值
# ============================================================
print("扫一遍阈值，看漏检率和误检率怎么交换：")
print("%-8s %-16s %-16s" % ("阈值", "漏检率", "误检率"))
for t, miss, false in scan_thresholds(model, x_test, y_test):
    print("%-8.1f %-16s %-16s" % (t, "%.1f%%" % miss, "%.1f%%" % false))

print()
print("阈值不是模型参数，是业务参数：漏检赔钱多，就把阈值调低；误检停线贵，就调高。")
