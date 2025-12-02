import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("practice_map_0913.csv", header=None,
                 names=["color", "x", "y", "c4", "c5", "c6", "c7"])


color_map = {
    "blue":       "#1f77b4",   # 기본 파랑
    "yellow":     "#ffbf00",   # 진한 노랑
    "big_orange": "#ff2f00"    # 주황-빨강
}

plt.figure(figsize=(10, 6))

for label, group in df.groupby("color"):
    plt.scatter(group["x"], group["y"],
                label=label,
                color=color_map.get(label, "gray"),
                alpha=0.8)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Scatter plot by custom colors")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
