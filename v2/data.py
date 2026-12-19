from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

from ml.preprocess import LABELS, ACT, SEED, truth, write_json
from ml.download import download
from .features import VERSION, INPUTS, BINS, extract, scale


def make_cache(frame, raw, dest, previous=None):
    """Read v1 raw files without writing to v1. Store any missing files under v2."""
    def path(base, sid):
        return Path(base) / "wifi_csi" / "amp" / (sid + ".npy")

    existing = {s: path(previous, s) for s in frame.id if previous and path(previous, s).is_file()}
    missing = [s for s in frame.id if s not in existing and not path(raw, s).is_file()]
    if missing:
        print("Kaggle NPY:", len(missing))
        download(raw, missing)
    records, summaries = [], []
    for i, sid in enumerate(frame.id):
        a = np.load(existing.get(sid, path(raw, sid)), allow_pickle=False)
        try:
            records.append(extract(a))
        except ValueError as exc:
            raise ValueError(f"{sid}: {exc}") from exc
        summaries.append([len(a), a.mean(), a.std(), a.max()])
        if (i+1) % 100 == 0:
            print(f"{i+1}/{len(frame)}", flush=True)
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".partial.npz")
    np.savez_compressed(temp, ids=frame.id.to_numpy(dtype=str), version=VERSION, stats=summaries,
                        **{k: np.stack([f[k] for f in records]) for k in records[0]})
    temp.replace(dest)


def load_cache(frame, path):
    with np.load(path, allow_pickle=False) as f:
        if str(f["version"]) != VERSION or not np.array_equal(f["ids"], frame.id.to_numpy()):
            raise ValueError("Wrong feature version or sample IDs")
        result = {k: f[k] for k in (*INPUTS, "trace")}
        stats = pd.DataFrame(f["stats"], columns=["packets", "mean", "std", "max"])
    stats.insert(0, "id", frame.id.to_numpy())
    for k, x in result.items():
        if len(x) != len(frame) or not np.isfinite(x).all():
            raise ValueError(k)
    return result, stats


def datasets(frame, features, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if frame.groupby("group").split.nunique().max() != 1 or not frame.id.is_unique:
        raise ValueError("Groups or IDs overlap")
    if frame.groupby("subject").split.nunique().max() != 1:
        raise ValueError("Subject overlap")
    params = {}
    for key in INPUTS:
        mask = frame.split.eq("train")
        if key != "profile":
            mask &= frame.presence.eq(1)
        train = features[key][mask]
        axes = tuple(range(train.ndim-1))
        params[key+"_mean"] = train.mean(axis=axes, dtype="d").astype("f")
        params[key+"_std"] = np.maximum(train.std(axis=axes, dtype="d"), 1e-5).astype("f")
    np.savez(folder / "normalization.npz", **params)
    frame.to_csv(folder / "splits.csv", index=False)
    config = dict(version=2, features=VERSION, bins=BINS, seconds=3, axes=[3, 3, 30], seed=SEED,
                  environment="classroom", wifi_band="2.4", labels=LABELS, activity_mapping=ACT,
                  threshold=0.5, clip=5, input_shapes={k:list(features[k].shape[1:]) for k in INPUTS})
    write_json(folder / "config.json", config)
    result = {}
    for part in ("train", "validation", "test"):
        mask = frame.split.eq(part)
        sub = frame.loc[mask]
        p = sub.presence.to_numpy(dtype="f")
        targets = {"presence": p[:, None]}
        weights = {"presence": np.ones_like(p)}
        if part == "train":
            weights["presence"] = np.where(p, 0.5 / p.mean(), 0.5 / (1-p.mean())).astype("f")
        for key in ("location", "activity"):
            targets[key] = np.asarray([LABELS[key].index(v) if b else 0
                                       for v, b in zip(sub[key], p)], dtype="int32")
            weights[key] = p.copy()
        x = scale({k: features[k][mask] for k in INPUTS}, params)
        result[part] = x, targets, weights
    return result


def demo(frame, features, folder):
    dest = Path(folder) / "demo"
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    test = frame[frame.split == "test"].copy()
    test["order"] = test.groupby("presence").cumcount() / test.groupby("presence").id.transform("size")
    pack = {}
    for i, row in test.sort_values(["order","presence"], ascending=[True,False]).iterrows():
        rows.append({"id": row.id, "truth": truth(row)})
        for k, a in features.items():
            pack.setdefault(k, []).append(a[frame.index.get_loc(i)])
    np.savez_compressed(dest/"samples.npz", ids=np.asarray([r["id"] for r in rows]),
                        **{k:np.stack(v) for k,v in pack.items()})
    write_json(dest/"index.json", rows)


if __name__ == "__main__":
    from ml.preprocess import inspect_csv, select
    root = Path("data/raw")
    table = select(inspect_csv(root/"annotation.csv")[0])
    cache = Path("data/processed/v2") / (VERSION + ".npz")
    make_cache(table, root, cache)
    load_cache(table, cache)
    with ZipFile("WiSense_v2_data.zip", "w") as archive:
        archive.write(root/"annotation.csv", "annotation.csv")
        archive.write(cache, cache.name)
