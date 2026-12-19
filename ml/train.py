"""Run training only from the hosted Colab notebook."""
import json
import os
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from .models import build
from .preprocess import SEED, write_json


def stream(part, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices(part)
    if shuffle:
        ds = ds.shuffle(len(part[0]), seed=SEED)
    return ds.batch(16).prefetch(1)


def train(name, data, root, epochs=30):
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Select a GPU runtime in Google Colab")
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    root = Path(root)
    folder = root / "models"
    folder.mkdir(parents=True, exist_ok=True)
    state = root / "resume" / name
    state.mkdir(parents=True, exist_ok=True)
    log = state / "log.json"
    best = folder / f"{name}.keras"
    hist = json.loads(log.read_text()) if log.exists() else []
    start = len(hist)
    losses = [row["val_loss"] for row in hist]
    best_loss = min(losses, default=float("inf"))
    if start >= epochs or (losses and start - 1 - losses.index(best_loss) >= 6):
        return hist
    model = (keras.models.load_model(state / f"{start % 2}.keras") if start
             else build(name, data["train"][0].shape[1:]))
    if not start:
        model.summary()

    class Persist(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            self.model.save(state / "next.keras")
            os.replace(state / "next.keras", state / f"{(epoch+1)%2}.keras")
            hist.append({key: float(v) for key, v in logs.items()})
            write_json(log, hist)

    class ResumeStop(keras.callbacks.EarlyStopping):
        def on_train_begin(self, logs=None):
            super().on_train_begin(logs)
            if losses:
                self.best = best_loss
                self.wait = start - 1 - losses.index(best_loss)

    model.fit(stream(data["train"], True), validation_data=stream(data["validation"]),
              epochs=epochs, initial_epoch=start, verbose=2,
              callbacks=[keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss",
                         save_best_only=True, initial_value_threshold=best_loss),
                         Persist(), ResumeStop(monitor="val_loss", patience=6)])
    return hist
