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
        self.pack = None
        self.config = CONFIG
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
            self.config = json.loads((self.folder / "config.json").read_text())
            if self.config["version"] == 3:
                from v3.predict import Predictor as V3Predictor
                from v3.features import INPUTS
                self.predictor = V3Predictor(self.folder)
                with np.load(self.folder / "demo/samples.npz", allow_pickle=False) as pack:
                    if pack["ids"].tolist() != list(self.records):
                        raise ValueError("V3 demo order mismatch")
                    self.pack = {k: pack[k] for k in (*INPUTS, "trace")}
                shapes = dict(self.config["input_shapes"], trace=[100, 3])
                for k, a in self.pack.items():
                    if list(a.shape) != [len(records), *shapes[k]] or not np.isfinite(a).all():
                        raise ValueError(k)
                self.positions = {key: i for i, key in enumerate(self.records)}
            else:
                self.predictor = Predictor(self.folder)
            self.metrics = json.loads((self.folder / "metrics/results.json").read_text())
            if self.metrics["best"] != self.predictor.model.name:
                raise ValueError("Metrics and model mismatch")

    def read(self, key):
        if key not in self.records:
            raise KeyError(key)
        if self.pack is not None:
            return {k: v[self.positions[key]] for k, v in self.pack.items()}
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
        trace = x["trace"] if self.pack is not None else x[:, [0, 90, 180]]
        duration = self.config["seconds"] * 1000
        return dict(**self.records[key], prediction=prediction, duration_ms=duration,
                    time_ms=((np.arange(len(trace)) + .5) * duration / len(trace)).tolist(),
                    signal=trace.T.astype(float).round(5).tolist(),
                    unit="mean log(1 + amplitude)", channels=[0, 90, 180])
