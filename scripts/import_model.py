"""Validate a trusted Colab export before replacing the local runtime."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
import tensorflow as tf
import keras
import numpy as np

from ml.models import NAMES
from ml.preprocess import LABELS, truth
from backend.replay import ROOT, Replay


def install(archive):
    dest = ROOT / "artifacts"
    with TemporaryDirectory(dir=ROOT) as staging:
        folder = Path(staging) / "artifacts"
        with ZipFile(archive) as z:
            if sum(i.file_size for i in z.infolist()) > 512 * 1024 ** 2:
                raise ValueError("ZIP too large")
            for entry in z.infolist():
                if not (folder / entry.filename).resolve().is_relative_to(folder):
                    raise ValueError("Unsafe path")
            z.extractall(folder)
        versions = json.loads((folder / "versions.json").read_text())
        print("Colab:", versions, "Local:", tf.__version__, keras.__version__)
        engine = Replay(folder)
        if not engine.predictor or not set(engine.metrics["models"]) == set(NAMES):
            raise ValueError("Missing models")
        split = pd.read_csv(folder / "splits.csv")
        test = split[split.split == "test"]
        if (len(test) != 117 or set(engine.records) != set(test.id)
                or split.groupby("group").split.nunique().max() != 1 or split.id.duplicated().any()):
            raise ValueError("Wrong test split")
        for name in NAMES:
            if not (folder / "models" / f"{name}.keras").is_file():
                raise ValueError(name)
        for row in test.itertuples():
            if engine.records[row.id]["truth"] != truth(row):
                raise ValueError(row.id)
        # Recompute test matrices locally including ungated heads for true positives and false negatives.
        from ml.preprocess import normalize
        model = engine.predictor
        features = np.stack([engine.read(k) for k in test.id])
        out = model.model(normalize(features, model.mean, model.std), training=False)
        from sklearn.metrics import confusion_matrix
        for task, labels in LABELS.items():
            if task == "presence":
                y = test.presence
                guess = np.asarray(out[task]).ravel() >= 0.5
            else:
                visible = test.presence == 1
                y = [labels.index(v) for v in test[visible][task]]
                guess = np.asarray(out[task]).argmax(1)[visible]
            actual = confusion_matrix(y, guess, labels=list(range(len(labels)))).tolist()
            expected = engine.metrics["models"][model.model.name]["test"][task]["matrix"]
            if actual != expected:
                raise ValueError(f"Local inference differs from Colab: {task}")
        print("Verified", model.model.name, len(test), "test clips")
        previous = ROOT / "data/processed" / datetime.now().strftime("previous-%Y%m%d-%H%M%S-%f")
        previous.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists():
            dest.rename(previous)
        try:
            folder.rename(dest)
        except Exception:
            if previous.exists():
                previous.rename(dest)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    install(parser.parse_args().archive)
