"""Lock selection before reading the test set or the historical comparison."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib import pyplot as plt

from ml.preprocess import LABELS, write_json
from ml.evaluate import plots, save
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from .features import INPUTS
from .models import NAMES
from .predict import Predictor
from .train import selection_stats, WEIGHTS


def score(model, part):
    x, y, _ = part
    predictions = model(x, training=False)
    result = {}
    for task, labels in LABELS.items():
        valid = y["presence"].ravel().astype(bool) if task != "presence" else slice(None)
        target = y[task].ravel()[valid]
        arr = np.asarray(predictions[task])[valid]
        guess = (arr.ravel() >= .5) if task == "presence" else arr.argmax(1)
        ids = np.arange(len(labels))
        p, r, f, _ = precision_recall_fscore_support(target, guess, labels=ids, average="macro", zero_division=0)
        result[task] = dict(n=len(target), labels=labels, accuracy=float(accuracy_score(target,guess)),
                            precision=float(p), recall=float(r), macro_f1=float(f),
                            matrix=confusion_matrix(target,guess,labels=ids).tolist())
    return result


def choose(models, validation):
    x, y, _ = validation
    estimates = {name:m(x, training=False) for name,m in models.items()}
    estimates["mean"] = {task:np.mean([out[task] for out in estimates.values()], axis=0)
                         for task in LABELS}
    scores = {n:selection_stats(y, out) for n,out in estimates.items()}
    # Prefer the equal-probability average on ties. No tuning against the test set.
    sources = {task:max(["mean", *models], key=lambda n:scores[n]["val_"+task+"_quality"])
               for task in LABELS}
    inputs = {k:keras.Input(shape=v.shape[1:], name=k) for k,v in x.items()}
    outputs = {n:m(inputs, training=False) for n,m in models.items()}
    heads = {}
    for task, source in sources.items():
        if source == "mean":
            heads[task] = keras.layers.Average(name=task)([outputs[n][task] for n in models])
        else:
            heads[task] = keras.layers.Activation("linear", name=task)(outputs[source][task])
    deployment = keras.Model(inputs, heads, name="WiSenseV2")
    checks = deployment(x, training=False)
    for k, src in sources.items():
        np.testing.assert_allclose(checks[k], estimates[src][k], atol=1e-5)
    return deployment, sources, scores


def row(model, task, value):
    return dict(model=model, task=task, **{k:v for k,v in value.items() if k not in ("labels","matrix")})


def evaluate(data, root, baseline_path):
    root = Path(root)
    metrics = root/"metrics"
    metrics.mkdir(exist_ok=True)
    models = {n:keras.models.load_model(root/"models"/f"{n}.keras", compile=False) for n in NAMES}
    validation = data["validation"]
    deployment, sources, scores = choose(models, validation)
    best_single = max(NAMES, key=lambda n:scores[n]["val_quality"])
    write_json(metrics/"selection.json", dict(weights=WEIGHTS, sources=sources, candidates=scores))
    deployment.save(root/"models/best.keras")
    print("Doğrulamaya göre görev kaynakları:", sources)
    result = {"best":"WiSenseV2", "best_single":best_single, "models":{},
              "deployment":dict(sources=sources, validation=score(deployment, validation))}
    for n,m in models.items():
        history = json.loads((root/"resume"/n/"log.json").read_text())
        epoch = 1 + int(np.argmax([h["val_quality"] for h in history]))
        result["models"][n] = dict(epoch=epoch, history=history, parameters=m.count_params(),
                                     validation_score=scores[n]["val_quality"], validation=score(m, validation))

    # Selection is now fixed. Test metrics are diagnostic only.
    rows = []
    for name, model in {**models, "WiSenseV2":deployment}.items():
        test = score(model, data["test"])
        entry = result["deployment"] if name == "WiSenseV2" else result["models"][name]
        entry["test"] = test
        rows.extend(row(name,k,v) for k,v in test.items())
    write_json(metrics/"results.json", result)
    table = pd.DataFrame(rows)
    table.to_csv(metrics/"comparison.csv", index=False)
    old = pd.read_csv(baseline_path)
    old.to_csv(metrics/"v1_reference.csv", index=False)
    compare = []
    for a,b in [("LSTM","WiSenseV2"), *[(n,n) for n in NAMES]]:
        for task in LABELS:
            before = old[(old.model==a)&(old.task==task)].iloc[0]
            after = table[(table.model==b)&(table.task==task)].iloc[0]
            assert before.n == after.n
            compare.append(dict(v1=a, v2=b, task=task, v1_accuracy=before.accuracy,
                                v2_accuracy=after.accuracy, delta_pp=(after.accuracy-before.accuracy)*100,
                                v1_macro_f1=before.macro_f1, v2_macro_f1=after.macro_f1,
                                f1_delta_pp=(after.macro_f1-before.macro_f1)*100))
    deltas = pd.DataFrame(compare)
    deltas.to_csv(metrics/"v1_vs_v2.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(deltas.round(3).to_string(index=False))
    return result


def figures(result, root, frame, features):
    plots(result, root)
    folder = Path(root)/"figures"
    fig, axes = plt.subplots(3, 2, figsize=(12,7))
    active = frame.split.eq("train")
    for pair, label in zip(axes, [None, "Nothing", "Walking"]):
        i = np.flatnonzero(active & (frame.activity.isna() if label is None else frame.activity.eq(label)))[0]
        pair[0].plot((np.arange(100)+.5)*.03, features["trace"][i])
        pair[0].set_title(f"{label or 'Empty'} / log(1 + amplitude)")
        pair[1].plot((np.arange(150)+.5)*.02, np.exp(features["motion"][i,:,4])-1e-4)
        pair[1].set_title("RMS change / 100 ms lag")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    save(fig, folder/"csi.png")
    compare = pd.read_csv(Path(root)/"metrics/v1_vs_v2.csv")
    compare = compare[compare.v2=="WiSenseV2"].set_index("task")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k,ax in zip(("accuracy","macro_f1"), axes):
        compare[[f"v1_{k}", f"v2_{k}"]].plot.bar(ax=ax, rot=0, ylim=(0,1.2), title=k)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.3f")
    save(fig, folder/"v1_vs_v2.png")
    from sklearn.metrics import ConfusionMatrixDisplay
    for task,r in result["deployment"]["test"].items():
        cm = ConfusionMatrixDisplay(np.array(r["matrix"]), display_labels=r["labels"])
        cm.plot(xticks_rotation=55, colorbar=False, cmap="Blues")
        cm.ax_.set_title(f"WiSense V2 / {task}")
        save(cm.figure_, folder/f"WiSenseV2-{task}.png")


def export(root, result):
    root = Path(root)
    write_json(root/"versions.json", dict(tensorflow=tf.__version__, keras=keras.__version__,
                                         python=sys.version.split()[0], numpy=np.__version__))
    # The demo file is deliberately interleaved. Check predictions after reloading in that order.
    runtime = Predictor(root)
    records = json.loads((root/"demo/index.json").read_text())
    with np.load(root/"demo/samples.npz", allow_pickle=False) as pack:
        assert pack["ids"].tolist() == [r["id"] for r in records]
        assert len(records) == 117
        pred = runtime.probabilities({k:pack[k] for k in INPUTS})
    from sklearn.metrics import confusion_matrix
    for task, labels in LABELS.items():
        keep = np.array([task=="presence" or r["truth"]["presence"] for r in records])
        y = [int(r["truth"][task]) if task=="presence" else labels.index(r["truth"][task])
             for r, valid in zip(records,keep) if valid]
        guess = pred[task].ravel() >= .5 if task=="presence" else pred[task].argmax(1)
        matrix = confusion_matrix(y, guess[keep], labels=np.arange(len(labels)))
        np.testing.assert_array_equal(matrix, result["deployment"]["test"][task]["matrix"])
    dest = root.parent/"WiSense_v2_export.zip"
    with ZipFile(dest.with_suffix(".partial"), "w", ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and "resume" not in p.relative_to(root).parts:
                z.write(p, p.relative_to(root))
        for src in ("__init__", "features", "predict"):
            z.write(Path(__file__).with_name(src+".py"), "v2/"+src+".py")
    dest.with_suffix(".partial").replace(dest)
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("Export error")
    return dest
