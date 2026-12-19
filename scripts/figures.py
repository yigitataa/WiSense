"""Presentation figures derived from measured data, independent of model training."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from ml.preprocess import LABELS

folder = Path("data/processed")
data = pd.read_csv(folder / "splits.csv").merge(pd.read_csv(folder / "signals.csv"), on="id", validate="1:1")
fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
fig.suptitle("WiSense    /    WiMANS sınıf kayıtları    •    2,4 GHz", fontsize=19, x=.055, ha="left", weight="bold")
navy, mint, pale = "#193a5c", "#0c9785", "#83b2e4"
for ax in axes.flat:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bfcbd4")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e7ed")
    ax.tick_params(length=0, colors=navy, pad=6)
ax = axes[0,0]
ax.set_title("Katılımcı ayrımı ve boş oda blokları", loc="left")
table = pd.crosstab(data.split, data.presence).loc[["train", "validation", "test"]]
x = np.arange(3)
for i, color, label in [(1, navy, "Tek kişi"), (0, mint, "Boş")]:
    bars = ax.bar(x+(.18 if i == 0 else -.18), table[i], width=.35, color=color, label=label)
    ax.bar_label(bars, padding=3)
ax.set(xticks=x, xticklabels=["Eğitim", "Doğrulama", "Test"], ylim=(0,465))
ax.legend(frameon=False)
ax = axes[0,1]
ax.set_title("Paket sayısı  /  3 saniyelik kayıt", loc="left")
ax.hist(data.packets, bins=18, color=navy, edgecolor="white")
ax.set_ylabel("Kayıt sayısı")
ax = axes[1,0]
ax.set_title("Konum etiketi olan 594 kayıt", loc="left")
ax.bar_label(ax.bar(list("ABCDE"), data.location.value_counts().sort_index(), color=mint, width=.68), padding=3)
ax.set_ylim(0,149)
ax = axes[1,1]
ax.set_title("Aktivite başına kayıt sayısı", loc="left")
labels = LABELS["activity"]
ax.bar_label(ax.bar(labels, data.activity.value_counts().reindex(labels),color=pale), padding=3)
ax.set_ylim(0,80)
plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
fig.tight_layout(pad=2.1)
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/dataset.png", dpi=150)
