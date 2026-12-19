"""Install a verified Colab V3 export alongside V1."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from backend.replay import ROOT, Replay
from ml.preprocess import LABELS, truth
from v3.features import INPUTS, normalize


def install(archive):
    dest = ROOT / "data/processed/v3"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "bundle"
        with ZipFile(archive) as z:
            for name in ("config.json", "normalization.npz", "splits.csv", "versions.json",
                         "models/best.keras", "demo/index.json", "demo/samples.npz",
                         "metrics/results.json", "metrics/record_predictions.json"):
                z.extract(name, folder)
        replay = Replay(folder)
        frame = pd.read_csv(folder / "splits.csv", dtype={"wifi_band": str})
        test = frame[frame.split.eq("test")]
        if (frame.id.duplicated().any() or frame.groupby("subject").split.nunique().max() != 1
                or test.groupby("wifi_band").size().to_dict() != {"2.4":117, "5":117}
                or test.id.tolist() != list(replay.records)):
            raise ValueError("Invalid V3 split")
        for r in test.itertuples():
            rec = replay.records[r.id]
            if truth(r) != rec["truth"] or r.wifi_band != rec["wifi_band"]:
                raise ValueError(r.id)
        model = replay.predictor
        x = normalize(replay.pack, model.params)
        out = model.model.predict(x, batch_size=32, verbose=0)
        expected = json.loads((folder / "metrics/record_predictions.json").read_text())
        deployment = replay.metrics["deployment"]
        from sklearn.metrics import precision_recall_fscore_support, accuracy_score
        deployment["by_band"] = {"2.4": {}, "5": {}}
        for task, labels in LABELS.items():
            prob = out[task]
            if not np.isfinite(prob).all():
                raise ValueError(task)
            pred = (prob.ravel() >= .5).astype(int) if task == "presence" else prob.argmax(1)
            valid = np.ones(len(test), bool) if task == "presence" else test.presence.eq(1).to_numpy()
            for band in ("both", "2.4", "5"):
                mask = valid if band == "both" else valid & test.wifi_band.eq(band).to_numpy()
                y = [int(v) if task == "presence" else labels.index(v) for v in test[task][mask]]
                matrix = confusion_matrix(y, pred[mask], labels=range(len(labels)))
                if band == "both":
                    np.testing.assert_array_equal(matrix, deployment["test"][task]["matrix"])
                else:
                    precision, recall, f1, _ = precision_recall_fscore_support(
                        y, pred[mask], labels=range(len(labels)), average="macro", zero_division=0)
                    deployment["by_band"][band][task] = dict(
                        labels=labels, matrix=matrix.tolist(), n=len(y), accuracy=accuracy_score(y, pred[mask]),
                        precision=float(precision), recall=float(recall), macro_f1=float(f1))
            for i, sid in enumerate(test.id):
                value = bool(pred[i]) if task == "presence" else (labels[pred[i]] if out["presence"][i,0] >= .5 else None)
                if expected[i]["id"] != sid or expected[i]["prediction"][task] != value:
                    raise ValueError((task, sid))
        (folder / "metrics/results.json").write_text(json.dumps(replay.metrics))
        previous = Path(temp) / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            folder.rename(dest)
        except Exception:
            if previous.exists():
                previous.rename(dest)
            raise
        print("V3 verified", len(test), "records, three verified matrices and six band matrices computed", dest)


if __name__ == "__main__":
    install(sys.argv[1])
