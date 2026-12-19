"""WiMANS v1: each row is one complete three-second recording."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ACT = dict(zip("nothing walk rotation jump wave lie_down pick_up sit_down stand_up".split(),
               ["Nothing", "Walking", "Rotation", "Jumping", "Waving", "Lying Down",
                "Picking Up", "Sitting Down", "Standing Up"]))
LABELS = {"presence": ["Empty", "Present"], "location": list("ABCDE"), "activity": list(ACT.values())}
CONFIG = dict(version=1, environment="classroom", wifi_band="2.4", seed=SEED, seconds=3,
              bins=100, axes=[3, 3, 30], features="mean_std_log1p", threshold=0.5,
              labels=LABELS, activity_mapping=ACT)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def inspect_csv(path):
    table = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    if not table.label.is_unique or not table.label.str.fullmatch(r"act_\d+_\d+").all():
        raise ValueError("Invalid recording IDs")
    counts = table.groupby(["environment", "wifi_band", "number_of_users"]).size().unstack(fill_value=0)
    print("WiMANS", table.shape, "\n", counts)
    records = []
    for row in table[table.number_of_users.isin(["0", "1"])].to_dict("records"):
        n = int(row["number_of_users"])
        users = [i for i in range(1, 7) if pd.notna(row[f"user_{i}_location"])]
        if len(users) != n or users != [i for i in range(1, 7) if pd.notna(row[f"user_{i}_activity"])]:
            raise ValueError(row["label"])
        user = users[0] if n else None
        loc = row[f"user_{user}_location"].upper() if n else None
        act = ACT[row[f"user_{user}_activity"]] if n else None
        if n and loc not in LABELS["location"]:
            raise ValueError(loc)
        number = int(row["label"].split("_")[-1])
        records.append(dict(id=row["label"], environment=row["environment"], wifi_band=row["wifi_band"],
                            subject=user, number=number, presence=n, location=loc, activity=act))
    frame = pd.DataFrame(records)
    for key in ("location", "activity"):
        print(frame.groupby(["environment", "wifi_band", key]).size().unstack().to_string())
    return frame, counts


def select(frame):
    return frame[(frame.environment == CONFIG["environment"]) &
                 (frame.wifi_band == CONFIG["wifi_band"])].reset_index(drop=True).copy()


def split(frame, seed=SEED):
    # No participant overlaps. Empty recordings have a single series ID and no subject.
    result = frame.copy()
    people = np.random.default_rng(seed).permutation(sorted(frame.subject.dropna().unique()))
    if len(people) != 6:
        raise ValueError("Expected six WiMANS participants")
    parts = dict(zip(people, ["train"] * 4 + ["validation", "test"]))
    result["group"] = ["user-%d" % u if p else f"empty-{(i-1)//9:02d}"
                       for u, p, i in zip(frame.subject, frame.presence, frame.number)]
    result["split"] = [parts[u] if p else "train" if i <= 63 else "validation" if i <= 81 else "test"
                       for u, p, i in zip(frame.subject, frame.presence, frame.number)]
    if result.groupby("group").split.nunique().max() != 1 or result.id.duplicated().any():
        raise ValueError("Group overlap")
    return result


def extract(raw, config=CONFIG):
    if raw.ndim != 4 or list(raw.shape[1:]) != config["axes"] or len(raw) < config["bins"]:
        raise ValueError(f"Unexpected CSI shape: {raw.shape}")
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() == 0:
        raise ValueError("Invalid amplitude")
    z = np.log1p(raw.reshape(len(raw), -1).astype(np.float32))
    edges = np.linspace(0, len(z), config["bins"] + 1, dtype=int)
    # Double precision reduces cancellation in nearly constant channels.
    def mean(a):
        return np.add.reduceat(a, edges[:-1], axis=0, dtype=np.float64) / np.diff(edges)[:, None]
    mu = mean(z)
    sigma = np.sqrt(np.maximum(0, mean(z * z) - mu ** 2))
    return np.concatenate([mu, sigma], axis=1).astype(np.float32)


def prepare(root, frame):
    rows, stats = [], []
    for label in frame.id:
        raw = np.load(Path(root) / "wifi_csi" / "amp" / f"{label}.npy", allow_pickle=False)
        try:
            rows.append(extract(raw))
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        stats.append([label, len(raw), raw.dtype.name, raw.min(), raw.mean(), raw.std(), raw.max()])
    return np.stack(rows), pd.DataFrame(stats, columns="id packets dtype min mean std max".split())


def normalize(x, mean, std):
    return np.clip((x - mean) / std, -8, 8).astype(np.float32)


def datasets(frame, x, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if len(frame) != len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid feature cache")
    train = x[frame.split == "train"]
    mean = train.mean((0, 1), dtype=np.float64).astype("f")
    std = np.maximum(train.std((0, 1), dtype=np.float64), 1e-5).astype("f")
    np.savez(output / "normalization.npz", mean=mean, std=std)
    config = dict(CONFIG, input_shape=list(x.shape[1:]))
    write_json(output / "config.json", config)
    frame.to_csv(output / "splits.csv", index=False)
    result = {}
    for part in ("train", "validation", "test"):
        mask = frame.split == part
        sub = frame.loc[mask]
        p = sub.presence.to_numpy(dtype="f")
        if set(p) != {0, 1}:
            raise ValueError(f"Missing presence class in {part}")
        targets = {"presence": p[:, None]}
        weights = {"presence": np.ones_like(p)}
        if part == "train":
            weights["presence"] = np.where(p, 0.5 / p.mean(), 0.5 / (1-p.mean())).astype("f")
        for key in ("location", "activity"):
            targets[key] = np.array([LABELS[key].index(v) if present else 0
                                     for v, present in zip(sub[key], p)], dtype="int32")
            weights[key] = p.copy()
        result[part] = (normalize(x[mask], mean, std), targets, weights)
    return result


def truth(row):
    return dict(presence=bool(row.presence), location=row.location if row.presence else None,
                activity=row.activity if row.presence else None)


def demo(frame, features, output):
    folder = Path(output) / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    # Interleave empty and occupied clips for presentation. These are independent clips.
    subset = frame[frame.split == "test"].copy()
    subset["order"] = subset.groupby("presence").cumcount() / subset.groupby("presence").id.transform("size")
    for i, row in subset.sort_values(["order", "presence"], ascending=[True, False]).iterrows():
        np.save(folder / (row.id + ".npy"), features[frame.index.get_loc(i)])
        records.append(dict(id=row.id, truth=truth(row)))
    write_json(folder / "index.json", records)
