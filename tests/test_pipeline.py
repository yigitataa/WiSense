"""Tests use real WiMANS records. No fitting or saved benchmark scores."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.replay import ROOT
from ml.preprocess import inspect_csv, select, split, datasets, extract, normalize, LABELS
from ml.predict import Predictor
from ml.models import build, NAMES
from ml.train import stream

DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw"


class WiSense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            table, counts = inspect_csv(RAW / "annotation.csv")
        cls.frame = split(select(table))
        cls.counts = counts
        with np.load(DATA / "features-v1.npz") as cache:
            np.testing.assert_array_equal(cache["ids"], cls.frame.id)
            cls.x = cache["features"]
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.data = datasets(cls.frame, cls.x, cls.folder.name)

    def test_split(self):
        self.assertEqual(self.counts.sum().sum(), 11286)
        self.assertEqual(self.frame.groupby("split").size().to_dict(), dict(train=459, validation=117, test=117))
        self.assertTrue((self.frame.groupby("group").split.nunique() == 1).all())
        self.assertTrue((self.frame.groupby("subject").split.nunique() == 1).all())
        self.assertEqual(len(self.frame.query('activity == "Nothing" and presence == 1')), 66)
        self.assertEqual(self.frame.activity.isna().sum(), 99)
        self.assertEqual(self.x.shape, (693, 100, 540))
        self.assertTrue(np.isfinite(self.x).all())

    def test_features(self):
        for name in ("act_1_1", "act_201_82", "act_6_96"):
            raw = np.load(RAW / f"wifi_csi/amp/{name}.npy")
            np.testing.assert_allclose(extract(raw), self.x[self.frame.id == name][0])
            raw[0, 0, 0, 0] = np.nan
            self.assertRaises(ValueError, extract, raw)
        with np.load(DATA / "normalization.npz") as z:
            mean = self.x[self.frame.split == "train"].mean((0, 1), dtype=np.float64)
            np.testing.assert_allclose(mean, z["mean"], rtol=1e-6)
            test = normalize(self.x[self.frame.split == "test"], z["mean"], z["std"])
            np.testing.assert_array_equal(self.data["test"][0], test)

    def test_masks(self):
        for part, (_, y, weights) in self.data.items():
            for key in ("location", "activity"):
                np.testing.assert_array_equal(weights[key], y["presence"].ravel())
                valid = self.frame[(self.frame.split == part) & (self.frame.presence == 1)]
                self.assertEqual(list(valid[key]), [LABELS[key][i] for i in y[key][weights[key] == 1]])

    def test_model_round_trip_without_training(self):
        folder = Path(self.folder.name)
        (folder / "models").mkdir(exist_ok=True)
        x, y, weights = next(iter(stream(self.data["validation"])))
        for name in NAMES:
            model = build(name, x.shape[1:])
            keys = model.test_on_batch(x, y, sample_weight=weights, return_dict=True).keys()
            self.assertTrue(all(k+"_acc" in keys and k+"_loss" in keys for k in LABELS))
            model.save(folder / "models/best.keras")
            runtime = Predictor(folder)
            raw = np.load(RAW / "wifi_csi/amp/act_1_1.npy")
            self.assertEqual(runtime.predict(raw), runtime.predict(self.x[0]))
            for task in LABELS:
                np.testing.assert_allclose(model(x, training=False)[task],
                                           runtime.model(x, training=False)[task], atol=1e-6)

    def test_preview(self):
        with TestClient(create_app(DATA)) as c:
            self.assertIsNone(c.get("/api/health").json()["model"])
            self.assertEqual(c.get("/api/metrics").json()["models"], {})
            self.assertEqual(c.post("/api/predict", json={"id":"act_1_1"}).status_code, 503)
            self.assertEqual(c.get("/api/replay/act_3_1").status_code, 404)
            samples = c.get("/api/samples").json()
            self.assertEqual(len(samples), 117)
            for record in samples:
                f = c.get("/api/replay/" + record["id"]).json()
                self.assertIsNone(f["prediction"])
                self.assertEqual(f["truth"], record["truth"])
                self.assertEqual(len(f["time_ms"]), 100)
                self.assertEqual(np.shape(f["signal"]), (3, 100))
                i = self.frame.index[self.frame.id == record["id"]][0]
                np.testing.assert_allclose(f["signal"], self.x[i, :, [0, 90, 180]], atol=1e-5)
                if not f["truth"]["presence"]:
                    self.assertIsNone(f["truth"]["activity"])
                    self.assertIsNone(f["truth"]["location"])


if __name__ == "__main__":
    unittest.main()
