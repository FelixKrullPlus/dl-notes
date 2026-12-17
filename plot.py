"""读取 history.json，画出训练集和测试集的准确率曲线，存成 accuracy.png。"""
import json

import matplotlib.pyplot as plt  # matplotlib：Python 最常用的画图库（pip 包，dl 环境已装）
from matplotlib.ticker import PercentFormatter

INK = "#191919"      # 主要文字
MUTED = "#666666"    # 次要文字
GRID = "#e7e7e7"     # 网格线

with open("history.json") as f:
    history = json.load(f)  # 一个列表，每一轮是一个字典

# 列表推导式：从每一轮的字典里取出同一个键，得到一串数
epochs = [h["epoch"] for h in history]
train_acc = [h["train_acc"] for h in history]
test_acc = [h["test_acc"] for h in history]  # TODO：照着上一行，取出每一轮的测试集准确率

# fig 是整张图，ax 是里面的坐标区，画线、写字都在 ax 上
fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="#ffffff")
ax.set_facecolor("#ffffff")

for name, acc, color in [("Train", train_acc, "#257de0"), ("Test", test_acc, "#f47230")]:
    ax.plot(epochs, acc, color=color, linewidth=2, label=name)
    ax.plot(epochs[-1], acc[-1], "o", color=color, markersize=8)
    ax.annotate(f"{name} {acc[-1]:.1%}", (epochs[-1], acc[-1]), xytext=(10, 0),
                textcoords="offset points", va="center", color=INK)

# 图里用英文，因为 matplotlib 的默认字体显示不了中文
ax.set_title("CIFAR-10 small CNN: accuracy per epoch", loc="left", color=INK)
ax.set_xlabel("Epoch", color=MUTED)
ax.set_ylabel("Accuracy", color=MUTED)
ax.set_xlim(1, epochs[-1] + 3)
ax.set_ylim(0, 1)
ax.set_xticks(range(1, epochs[-1] + 1, 2))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.tick_params(colors=MUTED, length=0)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(loc="upper left", frameon=False, labelcolor=INK)

fig.tight_layout()
fig.savefig("accuracy.png", dpi=150)
print("已保存 accuracy.png")
