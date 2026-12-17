"""在 CIFAR-10 上训练 model.py 里的网络，并记录每一轮的准确率。"""
import json

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import build_model

EPOCHS = 15
BATCH_SIZE = 128
LR = 0.05


def accuracy(model, loader, device):
    """返回 model 在 loader 这批数据上的准确率。"""
    correct = 0
    with torch.no_grad():  # 只考试，不训练
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(dim=1) == yb).sum().item()
    return correct / len(loader.dataset)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """用 loader 里的全部数据训练一轮。"""
    for xb, yb in loader:
        xb,yb = xb.to(device) , yb.to(device)
        y_hat = model(xb)
        loss = loss_fn(y_hat, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    to_tensor = transforms.ToTensor()
    train_set = datasets.CIFAR10("data", train=True, transform=to_tensor)
    test_set = datasets.CIFAR10("data", train=False, transform=to_tensor)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    model = build_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)

    history = []  # 每一轮记一条，之后用来画曲线
    for epoch in range(1, EPOCHS + 1):
        train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        train_acc = accuracy(model, train_loader, device)
        test_acc = accuracy(model, test_loader, device)
        history.append({"epoch": epoch, "train_acc": train_acc, "test_acc": test_acc})
        print(f"第 {epoch} 轮: 训练集={train_acc:.3f}, 测试集={test_acc:.3f}", flush=True)

    with open("history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
