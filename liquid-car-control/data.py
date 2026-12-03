"""数据部分：一维车道保持的模拟，以及一个 PD 专家控制器。

思路是"行为克隆"的标准套路：
    让专家（这里是一个简单的 PD 控制器）去开，录下"状态 -> 动作"的配对，
    模型学的是"看到这样的状态，专家会怎么打方向"。
"""

import random

import torch

DT = 0.1   # 控制周期，单位秒


def expert_steer(offset, v_offset):
    """专家怎么打方向：偏得越多、横向速度越大，回正越狠。"""
    return 2.0 * offset + 0.8 * v_offset


def rollout(steps=120, offset_range=1.5):
    """跑一段，收集 (状态, 专家动作) 的配对。

    状态：[横向偏差, 横向速度, 车速]
    动作：专家给出的转向角（也就是模型的训练标签）
    """
    samples = []

    offset = random.uniform(-offset_range, offset_range)
    v_offset = random.uniform(-0.5, 0.5)
    speed = 1.0

    for _ in range(steps):
        steer = expert_steer(offset, v_offset)
        samples.append(([offset, v_offset, speed], [steer]))

        # 简化的车辆动力学：方向盘纠正横向速度，横向速度改变横向偏差
        v_offset += (0.3 * steer - 0.6 * offset) * DT + random.gauss(0, 0.02)
        offset += v_offset * DT
        offset = max(-4.0, min(4.0, offset))     # 路面有边界

    return samples


def build_set(episodes=30, offset_range=1.5):
    """跑多个回合，拼成一个数据集。

    offset_range 决定"路况"有多难：训练用 1.5，测试可以拉到 3.0。
    """
    data = []
    for _ in range(episodes):
        data += rollout(offset_range=offset_range)

    x = torch.tensor([d[0] for d in data], dtype=torch.float32)
    y = torch.tensor([d[1] for d in data], dtype=torch.float32)
    return x, y
