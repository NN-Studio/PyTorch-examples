#!/usr/bin/python3

import torch
import torch.nn as nn

X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
Y = torch.tensor([1.0, 3.0, 5.0, 7.0])


# 定义模型
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super(LinearRegressionModel, self).__init__()

        # 定义一个线性层，输入为1个特征，输出为1个预测值
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)


# 创建模型实例
model = LinearRegressionModel()

# 设置损失函数
# 这里使用均方误差
criterion = nn.MSELoss()

# 设置优化器（这里使用SGD）
# 0.01表示学习率
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 训练
num_epochs = 1000  # 训练 1000 轮
for epoch in range(num_epochs):
    model.train()  # 设置模型为训练模式

    # 前向传播
    predictions = model(X)  # 模型计算出值
    loss = criterion(predictions.squeeze(), Y)  # 计算出误差

    # 反向传播
    optimizer.zero_grad()  # 清空之前的梯度
    loss.backward()  # 计算梯度
    optimizer.step()  # 更新模型参数

value = model(torch.tensor([[5.0]]))
print("x=5时，猜测y=", value.item())
