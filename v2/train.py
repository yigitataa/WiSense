"""Fit on Colab GPU. Validation alone drives checkpoint selection."""
import json
import os
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from ml.preprocess import LABELS, SEED, write_json
from .models import build, NAMES

BATCH = 16
PATIENCE = 9
WEIGHTS = {"presence": .10, "location": .45, "activity": .45}


def stream(part, training=False):
    ds = tf.data.Dataset.from_tensor_slices(part)
    if training:
        ds = ds.shuffle(len(part[1]["presence"]), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(BATCH).prefetch(1)


def pilot(data):
    """Stratify a small dry run by presence, always using the original partitions."""
    rng = np.random.default_rng(SEED)
    tiny = {}
    for split, n in (("train", 48), ("validation", 24)):
        x, y, w = data[split]
        p = y["presence"].ravel()
        sample = np.r_[rng.choice(np.flatnonzero(p == 0), n//6, replace=False),
                       rng.choice(np.flatnonzero(p == 1), n-n//6, replace=False)]
        tiny[split] = tuple({k:a[sample] for k, a in group.items()} for group in (x, y, w))
    return tiny


def selection_stats(y, predictions):
    out = {}
    for task, labels in LABELS.items():
        valid = y["presence"].ravel().astype(bool) if task != "presence" else slice(None)
        ref = y[task].ravel()[valid]
        p = np.asarray(predictions[task])[valid]
        guess = (p.ravel() >= .5) if task == "presence" else p.argmax(1)
        f1 = f1_score(ref, guess, labels=list(range(len(labels))), average="macro", zero_division=0)
        out["val_"+task+"_f1"] = float(f1)
        out["val_"+task+"_quality"] = float((accuracy_score(ref, guess)+f1)/2)
    out["val_quality"] = sum(weight * out["val_"+task+"_quality"] for task, weight in WEIGHTS.items())
    return out


class Quality(keras.callbacks.Callback):
    def __init__(self, validation):
        super().__init__()
        self.x, self.y, _ = validation

    def on_epoch_end(self, epoch, logs=None):
        logs.update(selection_stats(self.y, self.model(self.x, training=False)))


class Persist(keras.callbacks.Callback):
    def __init__(self, state, history):
        super().__init__()
        self.state = state
        self.history = history

    def on_epoch_end(self, epoch, logs=None):
        row = {k: float(v) for k, v in logs.items()}
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Non-finite training value")
        self.model.save(self.state / "next.keras")
        os.replace(self.state / "next.keras", self.state / f"{(epoch+1)%2}.keras")
        self.history.append(row)
        write_json(self.state/"log.json", self.history)


class ResumeStop(keras.callbacks.EarlyStopping):
    def __init__(self, scores):
        super().__init__(monitor="val_quality", mode="max", patience=PATIENCE)
        self.prior = scores

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self.prior:
            self.best = max(self.prior)
            self.wait = len(self.prior)-1-self.prior.index(self.best)


def train(name, data, root, epochs=30):
    if not tf.config.list_physical_devices("GPU") or not Path("/content").exists():
        raise RuntimeError("Google Colab GPU çalışma zamanı seçin.")
    root = Path(root)
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED + NAMES.index(name))
    state = root / "resume" / name
    state.mkdir(parents=True, exist_ok=True)
    best = root / "models" / f"{name}.keras"
    best.parent.mkdir(parents=True, exist_ok=True)
    log = state / "log.json"
    history = json.loads(log.read_text()) if log.exists() else []
    initial = len(history)
    scores = [h["val_quality"] for h in history]
    if initial and not best.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {best}. Start a new RUN.")
    if initial >= epochs or (scores and initial-1-scores.index(max(scores)) >= PATIENCE):
        print(name, "tamamlanmış", initial)
        return history
    shapes = {k:a.shape[1:] for k,a in data["train"][0].items()}
    steps = int(np.ceil(len(data["train"][1]["presence"])/BATCH))
    model = (keras.models.load_model(state / f"{initial%2}.keras") if initial else
             build(name, shapes, steps, epochs))
    print(name, "parametre:", model.count_params(), "başlangıç:", initial)
    callbacks = [Quality(data["validation"]),
                 keras.callbacks.ModelCheckpoint(str(best), monitor="val_quality", mode="max",
                     save_best_only=True, initial_value_threshold=max(scores, default=-1.)),
                 Persist(state, history), ResumeStop(scores)]
    model.fit(stream(data["train"], True), validation_data=stream(data["validation"]),
              epochs=epochs, initial_epoch=initial, callbacks=callbacks, verbose=2)
    print(name, "seçilen epoch:", 1+int(np.argmax([h["val_quality"] for h in history])))
    return history
