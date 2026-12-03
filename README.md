# [PyTorch-examples](https://github.com/NN-Studio/PyTorch-examples)
一些简单的入门用例

## 如何使用？

### 环境准备：Python 3.11 + 独立虚拟环境

依赖对 Python 版本有硬要求，卡点在 wheel 的兼容标签上：

| 包 | 有 wheel 的 Python 版本 |
| --- | --- |
| `torch==2.1.0` | cp38 ~ cp311 |
| `numpy==1.26.4` | cp39 ~ cp312 |

两条线的交集是 3.9 ~ 3.11，这里按 **3.11** 走。若用 3.12 及以上，torch 没有对应 wheel，pip 会退化成源码编译，大概率直接失败。

> macOS 上 `python3` 未必是 3.11（Homebrew 装了多个版本时会指向 3.12/3.14 等），所以下面显式写 `python3.11`，请按你本机实际的 3.11 解释器调整。

```
# ① 创建虚拟环境
python3.11 -m venv .venv

# ② 激活虚拟环境（Windows 为 .venv\Scripts\activate）
# 后续执行的python任务都要确保在这个环境下
source .venv/bin/activate

# ③ 安装依赖
# --only-binary=:all: 表示只安装预编译 wheel，
# 缺 wheel 就直接报错，而不是在你机器上现场编译半小时
pip install --only-binary=:all: -r requirements.txt
```

> 不想每次激活，也可以把后面所有命令里的 `python` 换成 `.venv/bin/python`。

### 验证安装

```
python check.py
```

预期输出两行：

```
2.1.0
False
```

第一行是 torch 版本，第二行是 `torch.cuda.is_available()` 的返回值，Mac 上没有 CUDA，恒为 `False`。

如果输出里出现上面两行以外的东西，先看是哪种：

- `Failed to initialize NumPy: _ARRAY_API not found` —— numpy 版本和 torch 的 C-ABI 不匹配。`requirements.txt` 已把 numpy 锁在 1.26.4，出现这个说明当前环境里装的不是这份依赖。
- `ModuleNotFoundError: No module named 'torch'` —— 依赖根本没装进当前解释器。

两种情况都指向同一件事：**你运行的 `python` 不是 `.venv` 里那个**。先 `source .venv/bin/activate`，或者直接用 `.venv/bin/python check.py`。

### 运行例子

下面两个例子有额外的前置条件，第一次跑之前先看一眼：

- `steel-defect-cnn` 会用 `torchvision` 下载 45MB 的 ImageNet 预训练权重（第一次联网，之后走本地缓存）。纯 CPU 上完整跑完约 5 分钟。
- 其余例子都是当场合成数据，不联网、几十秒内出结果。

每个例子都是独立目录，进去运行入口文件：

```
python linear-regression/main.py
```

如果依赖安装一直失败（比如公司网络限制了 PyPI），可以改用 PyTorch 官方的 CPU 源，安装包更小：

```
pip install --only-binary=:all: torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cpu
```

## 目录结构约定

单文件放得下的小例子（几十行），就一个 `main.py`。
内容较多的例子会按职责拆开，避免一个文件几百行看不出重点：

```
<例子目录>/
├── main.py     入口：只负责串流程和打印，不写具体算法
├── data.py     数据：造数据 / 读数据、预处理、增广
├── model.py    模型：只放网络结构，换模型基本只改这里
└── train.py    训练与评估：训练循环、指标、阈值扫描等
```

少数例子按自己的逻辑命名（比如 `lstm-gates/checks.py` 是三组对照校验）。
每个文件开头都有一段说明，讲清楚"这个文件负责什么、为什么这么拆"。

下面是例子清单：

- [线性回归](./linear-regression)
- [逐门拆解 LSTM（手写 cell，并与 PyTorch 对齐）](./lstm-gates)
- [LSTM 与 GRU 对比（同一个任务，同一份代码）](./lstm-vs-gru)
- [销量预测：滑动窗口、按时间切分、基线对照](./sales-forecast-lstm)
- [液态神经元：时间常数随输入变化](./liquid-time-constant)
- [19 个液态单元的一维车道控制（模仿学习）](./liquid-car-control)
- [钢板缺陷检测：迁移学习 + 增广 + 阈值扫描](./steel-defect-cnn)

## 版权

MIT License

Copyright (c) [zxl20070701](https://zxl20070701.github.io/notebook/home.html) 走一步，再走一步
