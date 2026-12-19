import json
from pathlib import Path

import numpy as np

from .preprocess import CONFIG, extract, normalize


class Predictor:
    def __init__(self, folder):
        from tensorflow import keras
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text())
        if any(self.config.get(k) != v for k, v in CONFIG.items()):
            raise ValueError("Unsupported preprocessing config")
        with np.load(folder / "normalization.npz") as z:
            self.mean, self.std = z["mean"], z["std"]
        self.model = keras.models.load_model(folder / "models/best.keras", compile=False)
        shape = self.config["input_shape"]
        if (list(self.model.input_shape[1:]) != shape or self.mean.shape != (shape[-1],)
                or self.std.shape != self.mean.shape or not np.isfinite([self.mean, self.std]).all()
                or self.std.min() <= 0):
            raise ValueError("Incompatible model or normalization")
        self.predict(np.zeros(shape, dtype="f"))

    def predict(self, signal):
        x = extract(signal, self.config) if signal.ndim == 4 else signal
        if list(x.shape) != self.config["input_shape"] or not np.isfinite(x).all():
            raise ValueError("Invalid features")
        outputs = self.model(normalize(x[None], self.mean, self.std), training=False)
        prob = float(outputs["presence"][0, 0])
        if not 0 <= prob <= 1:
            raise ValueError("Invalid probability")
        here = prob >= self.config["threshold"]
        result = {"presence": here, "p_present": prob, "scores": {"presence": prob if here else 1 - prob}}
        for key in ("location", "activity"):
            vec = np.asarray(outputs[key][0])
            labels = self.config["labels"][key]
            if vec.shape != (len(labels),) or not np.isclose(vec.sum(), 1):
                raise ValueError("Invalid model output")
            result[key] = labels[int(vec.argmax())] if here else None
            result["scores"][key] = float(vec.max()) if here else None
        return result
