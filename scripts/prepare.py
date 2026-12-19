"""Create a local preview plus a fallback Colab upload from real WiMANS NPY files."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from ml.preprocess import inspect_csv, select, prepare, split, demo, datasets, write_json
from ml.evaluate import plot_csi

root = Path("data/processed")
root.mkdir(exist_ok=True, parents=True)
csv = Path("data/raw/annotation.csv")
frame, counts = inspect_csv(csv)
counts.to_csv(root / "distribution.csv")
parts = split(select(frame))
x, stats = prepare("data/raw", parts)
print(stats.describe().to_string())
print(parts.groupby(["split", "presence"]).size())
stats.to_csv(root / "signals.csv", index=False)
datasets(parts, x, root)
demo(parts, x, root)
plot_csi(x, parts, Path("artifacts/figures"))
cache = root / "features-v1.npz"
np.savez_compressed(cache, features=x, ids=parts.id.to_numpy(dtype=str), stats=stats.to_csv(index=False))
with ZipFile("WiSense_data.zip", "w", ZIP_STORED) as z:
    for f in [csv, cache]:
        z.write(f, f.name)
