"""Standalone reader for a v2 bundle. Never writes to v1 artifacts."""
import json
from pathlib import Path
import keras
import numpy as np
from .features import VERSION, INPUTS, extract, scale


class Predictor:
    def __init__(self, root):
        root = Path(root)
        self.config = json.loads((root/"config.json").read_text())
        if self.config.get("features") != VERSION:
            raise ValueError("Incorrect WiSense feature version")
        with np.load(root/"normalization.npz") as f:
            self.params = {k:f[k] for k in f.files}
        self.model = keras.models.load_model(root/"models/best.keras", compile=False)

    def probabilities(self, features):
        for k in INPUTS:
            if list(features[k].shape[1:]) != self.config["input_shapes"][k] or not np.isfinite(features[k]).all():
                raise ValueError(f"Invalid input {k}")
        batch = scale(features, self.params)
        return {k:np.asarray(v) for k,v in self.model(batch, training=False).items()}

    def predict(self, sample):
        features = extract(sample) if isinstance(sample, np.ndarray) else sample
        out = self.probabilities({k: features[k][None] for k in INPUTS})
        prob = float(out["presence"][0,0])
        here = prob >= self.config["threshold"]
        result = dict(presence=here, p_present=prob, scores={"presence":prob if here else 1-prob})
        for k in ("location", "activity"):
            v = out[k][0]
            result[k] = self.config["labels"][k][int(v.argmax())] if here else None
            result["scores"][k] = float(v.max()) if here else None
        return result
