"""认 CIFAR-10 彩色图片的小卷积网络。"""
import torch
from torch import nn


def build_model():
    """创建网络：两组（卷积 → ReLU → 池化），最后接 Linear 打分。"""
    # TODO：把三个 None 换成正确的数
    in_channels = None  # 输入图片有几个通道？
    flat = None         # Flatten 以后一共多少个数？
    num_classes = None  # 一共要给几个类别打分？

    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(flat, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes),
    )


# 只有直接运行这个文件时才执行；被别的文件 import 时不执行
if __name__ == "__main__":
    model = build_model()
    x = torch.randn(1, 3, 32, 32)  # 1 张 32×32 的彩色图
    print(f"{'输入':<10}{tuple(x.shape)}")
    for layer in model:
        x = layer(x)
        print(f"{type(layer).__name__:<12}{tuple(x.shape)}")
    print(f"参数个数={sum(p.numel() for p in model.parameters())}")
