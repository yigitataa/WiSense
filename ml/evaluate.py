import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, ConfusionMatrixDisplay

from .preprocess import LABELS, write_json


def score(model, part):
    x, y, _ = part
    pred = model.predict(x, batch_size=16, verbose=0)
    result = {}
    for task, labels in LABELS.items():
        is_presence = task == "presence"
        valid = np.ones(len(x), bool) if is_presence else y["presence"].ravel().astype(bool)
        ref = y[task].ravel()[valid]
        guess = ((pred[task].ravel() >= 0.5) if is_presence else pred[task].argmax(axis=1))[valid]
        ids = list(range(len(labels)))
        p, r, f, _ = precision_recall_fscore_support(ref, guess, labels=ids, average="macro", zero_division=0)
        result[task] = dict(n=len(ref), accuracy=float(accuracy_score(ref, guess)), precision=float(p),
                            recall=float(r), macro_f1=float(f), labels=labels,
                            matrix=confusion_matrix(ref, guess, labels=ids).tolist())
    return result


def evaluate(data, root, names):
    root = Path(root)
    metrics = root / "metrics"
    metrics.mkdir(exist_ok=True)
    results = {}
    for name in names:
        model = keras.models.load_model(root / "models" / f"{name}.keras", compile=False)
        history = json.loads((root / "resume" / name / "log.json").read_text())
        val = score(model, data["validation"])
        results[name] = dict(history=history, parameters=model.count_params(), validation=val,
                             epoch=1+int(np.argmin([h["val_loss"] for h in history])),
                             validation_score=float(np.mean([s["macro_f1"] for s in val.values()])))
    best = max(results, key=lambda k: results[k]["validation_score"])
    shutil.copyfile(root / f"models/{best}.keras", root / "models/best.keras")
    rows = []
    for name, info in results.items():
        model = keras.models.load_model(root / "models" / f"{name}.keras", compile=False)
        info["test"] = score(model, data["test"])
        for key, scores in info["test"].items():
            rows.append(dict(model=name, task=key, epoch=info["epoch"],
                             **{k: v for k, v in scores.items() if k not in ("labels", "matrix")}))
    table = pd.DataFrame(rows)
    table.to_csv(metrics / "comparison.csv", index=False)
    print(table.to_string(index=False), "\nSelected on validation:", best)
    result = {"best": best, "models": results}
    write_json(metrics / "results.json", result)
    return result


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_csi(x, frame, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, label in zip(axes, [None, "Nothing", "Walking"]):
        i = np.flatnonzero(frame.activity.isna() if label is None else frame.activity == label)[0]
        ax.plot((np.arange(x.shape[1]) + 0.5) * 3 / x.shape[1], x[i, :, [0, 90, 180]].T)
        ax.set_title(f"{frame.iloc[i].id} • {label or 'Empty'}")
        ax.set_ylabel("Mean log(1 + amp)")
    axes[-1].set_xlabel("Seconds")
    save(fig, folder / "csi.png")


def plots(result, root):
    folder = Path(root) / "figures"
    folder.mkdir(exist_ok=True)
    series = {}
    for name, info in result["models"].items():
        df = pd.DataFrame(info["history"])
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, task in zip(axes.flat, ["total", *LABELS]):
            key = "loss" if task == "total" else task + "_loss"
            for prefix in ("", "val_"):
                ax.plot(df.index+1, df[prefix+key], label=prefix+key)
            ax.set(xlabel="Epoch", title=task)
            ax.legend()
        save(fig, folder / f"{name}-loss.png")
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        series[name] = {}
        for ax, (task, labels) in zip(axes, LABELS.items()):
            key = task + "_acc"
            for prefix in ("", "val_"):
                ax.plot(df.index+1, df[prefix+key], label=prefix+key)
            ax.set(xlabel="Epoch", title=task, ylim=(0, 1.02))
            ax.legend()
            s = info["test"][task]
            series[name][task] = s["macro_f1"]
            matrix = ConfusionMatrixDisplay(np.array(s["matrix"]), display_labels=labels)
            matrix.plot(xticks_rotation=55, colorbar=False, cmap="Blues")
            matrix.ax_.set_title(name + " / " + task)
            save(matrix.figure_, folder / f"{name}-{task}.png")
        save(fig, folder / f"{name}-accuracy.png")
    ax = pd.DataFrame(series).plot.bar(rot=0, ylim=(0, 1.05), ylabel="Test macro F1", figsize=(9, 5))
    save(ax.figure, folder / "comparison.png")


def export(root):
    from .predict import Predictor
    root = Path(root)
    write_json(root / "versions.json", dict(tensorflow=tf.__version__, keras=keras.__version__,
                                           numpy=np.__version__, python=sys.version.split()[0]))
    check = Predictor(root)
    for sample in sorted((root / "demo").glob("*.npy")):
        check.predict(np.load(sample, allow_pickle=False))
    path = root.parent / "WiSense_export.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and "resume" not in p.relative_to(root).parts:
                z.write(p, p.relative_to(root))
    return path
