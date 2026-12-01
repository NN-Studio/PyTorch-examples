import torch
import torch.nn as nn

# 训练数据：X为输入特征，Y为对应的标签（Y = 2*X - 1）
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

# 设置损失函数：均方误差（Mean Squared Error）
criterion = nn.MSELoss()

# 设置优化器：随机梯度下降（SGD），学习率为0.01
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 训练循环
num_epochs = 1000  # 训练轮数
for epoch in range(num_epochs):
    model.train()  # 设置模型为训练模式

    # 前向传播：通过模型计算预测值
    predictions = model(X)
    # 计算损失：将预测值与真实标签比较
    loss = criterion(predictions.squeeze(), Y)

    # 反向传播：计算梯度并更新参数
    optimizer.zero_grad()  # 清空梯度缓存
    loss.backward()        # 反向传播计算梯度
    optimizer.step()       # 根据梯度更新参数

    # 每 100 轮打印一次损失，方便观察收敛过程
    if (epoch + 1) % 100 == 0:
        print("第 %4d 轮，损失 = %.6f" % (epoch + 1, loss.item()))

# 模型学到的参数：key 是 w，bias 是 b
w = model.linear.weight.item()
b = model.linear.bias.item()
print("\n学到的参数：w = %.4f，b = %.4f（真实关系是 y = 2x - 1）" % (w, b))

# 测试模型：预测 x=5 时的 y 值
value = model(torch.tensor([[5.0]]))
print("x=5时，预测y=", value.item())
