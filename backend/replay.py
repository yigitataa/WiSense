import json
import re
from pathlib import Path
from threading import Lock

import numpy as np

from ml.predict import Predictor
from ml.preprocess import CONFIG

ROOT = Path(__file__).resolve().parents[1]


class Replay:
    """Immutable sample order, independent REST playback cursors on each client."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = Lock()
        self.predictor = None
        self.records = {}
        self.metrics = None
        path = self.folder / "demo/index.json"
        if not path.exists():
            return
        records = json.loads(path.read_text())
        for sample in records:
            key = sample["id"]
            if not re.fullmatch(r"act_\d+_\d+", key) or key in self.records:
                raise ValueError("Invalid sample id")
            self.records[key] = sample
        if (self.folder / "models/best.keras").exists():
            self.predictor = Predictor(self.folder)
            self.metrics = json.loads((self.folder / "metrics/results.json").read_text())
            if self.metrics["best"] != self.predictor.model.name:
                raise ValueError("Metrics and model mismatch")

    def read(self, key):
        if key not in self.records:
            raise KeyError(key)
        x = np.load(self.folder / "demo" / f"{key}.npy", allow_pickle=False)
        if x.shape != (CONFIG["bins"], 2 * int(np.prod(CONFIG["axes"]))) or not np.isfinite(x).all():
            raise ValueError("Unexpected signal shape or values")
        return x

    def frame(self, key):
        x = self.read(key)
        prediction = None
        if self.predictor is not None:
            with self.lock:
                prediction = self.predictor.predict(x)
        duration = CONFIG["seconds"] * 1000
        return dict(**self.records[key], prediction=prediction, duration_ms=duration,
                    time_ms=((np.arange(len(x)) + .5) * duration / len(x)).tolist(),
                    signal=x[:, [0, 90, 180]].T.astype(float).round(5).tolist(),
                    unit="mean log(1 + amplitude)", channels=[0, 90, 180])
