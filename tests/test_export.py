"""Independent verification of a Colab run using local WiMANS signals."""
import json
import unittest

import keras
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.replay import ROOT
from ml.evaluate import score
from ml.models import NAMES
from ml.preprocess import LABELS, normalize, prepare

EXPORT = ROOT / "artifacts"


@unittest.skipUnless((EXPORT / "models/best.keras").exists(), "Import the Colab bundle first")
class ExportTest(unittest.TestCase):
    def test_local_raw_matches_all_models(self):
        report = json.loads((EXPORT / "metrics/results.json").read_text())
        split = pd.read_csv(EXPORT / "splits.csv")
        pd.testing.assert_frame_equal(split, pd.read_csv(ROOT / "data/processed/splits.csv"))
        samples = split[split.split == "test"]
        raw, _ = prepare(ROOT / "data/raw", samples)
        demo = np.stack([np.load(EXPORT / f"demo/{k}.npy") for k in samples.id])
        np.testing.assert_allclose(raw, demo, atol=2e-6)
        targets = {"presence": samples.presence.to_numpy()}
        for key in ("location", "activity"):
            targets[key] = np.array([LABELS[key].index(s) if pd.notna(s) else 0 for s in samples[key]])
        with np.load(ROOT / "data/processed/normalization.npz") as stats:
            x = normalize(raw, stats["mean"], stats["std"])
        for name in NAMES:
            model = keras.models.load_model(EXPORT / f"models/{name}.keras", compile=False)
            actual = score(model, (x, targets, None))
            expected = report["models"][name]["test"]
            for task in LABELS:
                self.assertEqual(actual[task]["matrix"], expected[task]["matrix"], (name, task))
                for metric in ("accuracy", "precision", "recall", "macro_f1"):
                    self.assertAlmostEqual(actual[task][metric], expected[task][metric], places=7)
        best = max(NAMES, key=lambda n: np.mean([r["macro_f1"] for r in report["models"][n]["validation"].values()]))
        self.assertEqual(report["best"], best)

    def test_api_matches_colab_one_clip_at_a_time(self):
        with TestClient(create_app(EXPORT)) as client:
            report = client.get("/api/metrics").json()
            self.assertEqual(client.get("/api/health").json()["model"], report["best"])
            samples = client.get("/api/samples").json()
            self.assertEqual(len(samples), 117)
            matrices = {k: np.zeros((len(v), len(v)), dtype=int) for k, v in LABELS.items()}
            for sample in samples:
                response = client.post("/api/predict", json={"id": sample["id"]})
                self.assertEqual(response.status_code, 200)
                frame = response.json()
                self.assertEqual(frame["truth"], sample["truth"])
                pred, truth = frame["prediction"], sample["truth"]
                self.assertEqual(pred["presence"], pred["p_present"] >= .5)
                matrices["presence"][int(truth["presence"]), int(pred["presence"])] += 1
                for key in ("location", "activity"):
                    if not pred["presence"]:
                        self.assertIsNone(pred[key])
                        self.assertIsNone(pred["scores"][key])
                    else:
                        self.assertTrue(0 <= pred["scores"][key] <= 1)
                        if truth["presence"]:
                            matrices[key][LABELS[key].index(truth[key]), LABELS[key].index(pred[key])] += 1
            for key, matrix in matrices.items():
                # The UI masks missing persons. Compare auxiliary heads only when none were missed.
                if key == "presence" or matrices["presence"][1, 0] == 0:
                    self.assertEqual(matrix.tolist(), report["models"][report["best"]]["test"][key]["matrix"])
