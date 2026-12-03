"""数据部分：合成钢板缺陷图、数据集构造、增广。

合成数据只是兜底方案，保证没有真实数据也能把流程跑通。
真实项目请把 build_set 换成"读你标注好的图片"，其余流程完全一样。
"""

import math
import random

import torch

IMG = 64


def make_image(has_defect):
    """造一张灰度"钢板"图。

    背景 0.55 左右带纹理；缺陷是在随机位置画一条随机角度的亮线。
    真实场景里，缺陷的方向、长度、深浅都不受控，这里尽量还原那种随机性。
    """
    img = torch.full((1, IMG, IMG), 0.55) + torch.rand(1, IMG, IMG) * 0.05
    img += (torch.rand(1, IMG, IMG) - 0.5) * 0.04      # 纹理噪声

    if has_defect:
        angle = random.uniform(0, math.pi)
        cx, cy = random.randint(12, IMG - 12), random.randint(12, IMG - 12)
        dx, dy = math.cos(angle), math.sin(angle)

        for r in range(-45, 46):
            x, y = int(cx + r * dx), int(cy + r * dy)
            if 0 <= x < IMG and 0 <= y < IMG:
                img[0, y, x] = 0.92
            # 让划痕有一点宽度
            if 0 <= x + 1 < IMG and 0 <= y < IMG:
                img[0, y, x + 1] = 0.85

    return img.clamp(0, 1)


def build_set(n_good, n_defect):
    """好品 + 缺陷拼成一个集合。类别不平衡是真实质检的常态。"""
    xs, ys = [], []

    for _ in range(n_good):
        xs.append(make_image(False))
        ys.append([0.0])
    for _ in range(n_defect):
        xs.append(make_image(True))
        ys.append([1.0])

    return torch.stack(xs), torch.tensor(ys)


def augment(batch):
    """增广：模拟产线上会真实出现的变形，而不是"把图变多"。

    每条增广都对应一个现实原因：
        调亮度  -> 灯老化、换批次
        加噪声  -> 相机感光、环境光抖动
        水平翻转 -> 换个方向进料
        平移    -> 钢板在传送带上位置有偏移

    注意：不要加垂直翻转、大角度旋转——产线上不会出现，
    造这种图等于教模型学假知识。
    """
    batch = (batch * torch.empty(len(batch), 1, 1, 1).uniform_(0.75, 1.15)).clamp(0, 1)
    batch = (batch + torch.randn_like(batch) * 0.03).clamp(0, 1)

    flip = torch.rand(len(batch)) < 0.5
    batch[flip] = torch.flip(batch[flip], dims=[3])

    shift = random.randint(-4, 4)
    if shift != 0:
        batch = torch.roll(batch, shifts=shift, dims=3)

    return batch
