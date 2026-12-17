"""读取两次训练的记录，左右并排画出准确率曲线，存成 accuracy.png。"""
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#191919"    # 主要文字
MUTED = "#666666"  # 次要文字
GRID = "#e7e7e7"   # 网格线


def draw(ax, path, title):
    """在坐标区 ax 上画一次训练的两条线：训练集和测试集。"""
    with open(path) as f:
        history = json.load(f)
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    test_acc = [h["test_acc"] for h in history]

    # 最后一个数字写在线的末端：训练集写在点的上方，测试集写在下方，避免重叠
    for name, acc, color, dy in [("Train", train_acc, "#257de0", 12), ("Test", test_acc, "#f47230", -14)]:
        ax.plot(epochs, acc, color=color, linewidth=2, label=name)
        ax.plot(epochs[-1], acc[-1], "o", color=color, markersize=8)
        ax.annotate(f"{acc[-1]:.1%}", (epochs[-1], acc[-1]), xytext=(0, dy),
                    textcoords="offset points", ha="center", va="center", color=INK)

    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_xlim(0, epochs[-1] + 2)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


# 1 行 2 列两个坐标区；sharey=True 让两边用同样的纵轴，才能直接比高低
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
draw(axes[0], "history.json", "No augmentation")
draw(axes[1], "history_aug.json", "With augmentation")
axes[0].set_ylabel("Accuracy", color=MUTED)
axes[0].legend(loc="lower right", frameon=False, labelcolor=INK)

fig.tight_layout()
fig.savefig("accuracy.png", dpi=150)
print("已保存 accuracy.png")
