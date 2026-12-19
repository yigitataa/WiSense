"""Fetch only public WiMANS metadata and requested amplitude files, with a disk cache."""
import csv
import io
import os
import re
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np

BASE = "https://api.kaggle.com/v1/datasets/download/shuokanghuang/wimans/"


def fetch(root, name):
    dest = Path(root) / name
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".part")
    for attempt in range(4):
        try:
            raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "100", "--max-filesize",
                                           "16000000", BASE + quote(name, safe="")])
            if raw.startswith(b"PK"):
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    entry, = archive.infolist()
                    if Path(entry.filename).name != dest.name or entry.file_size > 16000000:
                        raise ValueError("Unexpected archive")
                    raw = archive.read(entry)
            if name.endswith(".npy"):
                np.load(io.BytesIO(raw), allow_pickle=False)
            elif b"number_of_users" not in raw[:512]:
                raise ValueError("Kaggle did not return annotation.csv")
            temp.write_bytes(raw)
            temp.replace(dest)
            return dest
        except (ValueError, OSError, zipfile.BadZipFile, subprocess.CalledProcessError):
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def metadata(root):
    return fetch(root, "annotation.csv")


def download(root, ids, workers=4):
    def get(label):
        if not re.fullmatch(r"act_\d+_\d+", label):
            raise ValueError(label)
        try:
            fetch(root, f"wifi_csi/amp/{label}.npy")
        except Exception as error:
            print(label, error, flush=True)
            return label
    failures = []
    with ThreadPoolExecutor(workers) as pool:
        for i, failure in enumerate(pool.map(get, ids), 1):
            if failure:
                failures.append(failure)
            if i % 20 == 0 or i == len(ids):
                print(f"{i}/{len(ids)} ({len(failures)} missing)", flush=True)
    if failures:
        raise RuntimeError(f"Kaggle: retry or copy missing NPY files to {root}/wifi_csi/amp: {failures}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with metadata(args.root).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = [r["label"] for r in rows if (r["environment"], r["wifi_band"]) == ("classroom", "2.4")
           and r["number_of_users"] in ("0", "1")]
    download(args.root, sorted(ids, key=lambda s: int(s.split("_")[-1])) if args.full else
             [s for s in ids if int(s.split("_")[-1]) in (*range(1, 10), *range(64, 73), *range(82, 91))])
