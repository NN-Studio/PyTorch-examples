"""模型部分：两条路——冻结卷积基的迁移学习，或从头训一个小 CNN。

为什么会有两条路：
    有网、能下到 ImageNet 权重时，迁移学习效果最好；
    没网或者想跑通流程时，小 CNN 兜底，保证代码不因下载失败而中断。
"""

import torch.nn as nn


class SmallCNN(nn.Module):
    """兜底用的小网络：两层卷积 + 两层全连接。"""

    def __init__(self):
        super(SmallCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        # 64*64 输入，两次池化后是 16*16
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(use_pretrained=True):
    """优先用 ImageNet 预训练的 resnet18，失败则回退到 SmallCNN。"""
    if use_pretrained:
        try:
            from torchvision import models

            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

            # 工业相机常是单通道灰度图：换掉第一层（这一层必须重训，不能冻）
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model.fc = nn.Linear(512, 1)

            # 只放开 conv1 和最后的分类头，其余卷积基冻结
            for name, p in model.named_parameters():
                p.requires_grad = name.startswith("conv1") or name.startswith("fc")

            print("使用 ImageNet 预训练的 resnet18，只训 conv1 和最后的分类头")
            return model

        except Exception as e:
            print("预训练权重不可用（%s），回退到小型 CNN 从头训" % type(e).__name__)

    return SmallCNN()
