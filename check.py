#!/usr/bin/python3

import torch

# 当前安装的 PyTorch 库的版本
print(torch.__version__)
# 检查 CUDA 是否可用
print(torch.cuda.is_available())