"""Deterministic, one-record CSI transforms shared by Colab and local inference."""
import numpy as np

BINS = 150
VERSION = "rms-motion-v2.1"
INPUTS = ("motion", "rhythm", "spatial", "profile")


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x), axis=axis) + 1e-12)


def smooth(a, width):
    # Odd-length moving average with reflected boundaries.
    n = width // 2
    padded = np.pad(a, ((n, n), (0, 0)), mode="reflect")
    integral = np.vstack([np.zeros(a.shape[1]), np.cumsum(padded, axis=0)])
    return (integral[width:] - integral[:-width]) / width


def pooled(raw):
    if raw.ndim != 4 or raw.shape[1:] != (3, 3, 30) or len(raw) < BINS:
        raise ValueError(f"Unexpected CSI shape {raw.shape}")
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() <= 0:
        raise ValueError("Invalid CSI amplitude")
    a = raw.astype(np.float64, copy=False)
    # Reduce the first antenna dimension, preserving 3 receiving paths x 30 carriers.
    envelope = np.linalg.norm(a, axis=1).reshape(len(a), 90)
    scale = envelope.mean(axis=1, keepdims=True)
    if np.any(scale <= 0):
        raise ValueError("Zero-energy packet")
    relative = envelope / scale
    # Exactly equal packet membership to np.array_split. No padding to a guessed packet count.
    bins = np.full(BINS, len(a) // BINS, dtype=int)
    bins[:len(a) % BINS] += 1
    starts = np.r_[0, np.cumsum(bins[:-1])]
    signal = np.add.reduceat(relative, starts, axis=0) / bins[:, None]
    # Keep three channels comparable with the v1 visualisation. They never enter the model.
    plot = np.log1p(a[:, :, 0, 0])
    edges = np.linspace(0, len(a), 101, dtype=int)
    trace = np.add.reduceat(plot, edges[:-1], axis=0) / np.diff(edges)[:, None]
    return signal, trace.astype("f")


def motion_features(x):
    # Activity: invariance to a static offset on each path. Do not normalise away speed.
    z = smooth(x, 3)
    first, last = z[:8].mean(0), z[-8:].mean(0)
    centered = z - z.mean(0)
    curves, stats = [], []
    for lag in (1, 3, 5, 10, 20):
        speed = rms(z[lag:] - z[:-lag])
        envelope = np.pad(speed, (lag // 2, lag - lag // 2), mode="edge")
        curves.extend([np.log(envelope + 1e-4), envelope / (envelope.mean() + 1e-5)])
        stats.extend(np.log(np.quantile(speed, [.1, .5, .9]) + 1e-4))
        stats.extend([speed.std() / (speed.mean()+1e-5),
                      (speed[:35].mean()-speed[-35:].mean()) / (speed.mean()+1e-5)])
    for ref in (first, last, z.mean(0)):
        dist = rms(z-ref)
        curves.extend([np.log(dist+1e-4), dist / (dist.mean()+1e-5)])
    # Recurrence at different time offsets and direction-sensitive endpoint distances.
    size = rms(centered, axis=None)
    stats.extend([np.log(size), rms(last-first) / size, rms(z[:30]-first, None) / size,
                  rms(z[-30:]-last, None) / size])
    for lag in (3, 6, 10, 15, 20, 25, 32, 40, 50, 65, 80):
        stats.append(np.mean(centered[lag:]*centered[:-lag]) / size**2)
    power = np.square(np.abs(np.fft.rfft((x-x.mean(0))*np.hanning(len(x))[:, None], axis=0))).sum(1)
    limits = (1, 3, 6, 10, 16, 25, 38, 55, 76)
    for start, end in zip(limits, limits[1:]):
        stats.append(np.log(1e-7 + power[start:end].sum() / (power[1:].sum()+1e-10)))
    # A short temporal sequence with relative time, useful for sit vs stand.
    curves.append(np.linspace(-1, 1, len(x)))
    return np.stack(curves, axis=1), np.array(stats)


def spatial_features(x):
    # Compare changes across carriers and paths instead of learning the absolute user baseline.
    z = x.reshape(BINS, 3, 30)
    center = z - z.mean(0)
    stats = []
    for delta in (center, z[5:]-z[:-5], z[20:]-z[:-20]):
        global_rms = rms(delta, None)
        stats.append(np.log(global_rms))
        stats.append(rms(delta - delta.mean(-1, keepdims=True), None) / global_rms)
        for lag in (1, 5, 12, 20):
            stats.append(rms(delta[:, :, lag:]-delta[:, :, :-lag], None) / global_rms)
        relative = delta / (z.mean(0)+.08)
        energy = rms(relative, axis=(0, 2))
        stats.extend(energy / energy.mean())
        shape = relative / energy[None, :, None]
        for left, right in ((0, 1), (0, 2), (1, 2)):
            stats.append(np.mean(shape[:, left]*shape[:, right]))
        stats.extend(rms(np.diff(shape, axis=2), (0, 2)))
    for lag in (1, 3, 5, 10, 20):
        stats.append(rms(z[lag:]-z[:-lag], None) / rms(center, None))
    # Relative changes in five sub-bands of each receiving path.
    bands = rms(center.reshape(BINS, 3, 5, 6), (0, 3))
    stats.extend((bands / bands.mean(1, keepdims=True)).ravel())
    return np.asarray(stats)


def extract(raw):
    x, trace = pooled(raw)
    motion, rhythm = motion_features(x)
    features = dict(motion=motion, rhythm=rhythm, spatial=spatial_features(x),
                    profile=x.mean(0).reshape(3, 10, 3).mean(-1).ravel(), trace=trace)
    if not all(np.isfinite(a).all() for a in features.values()):
        raise ValueError("Feature matrix is not finite")
    return {k: a.astype("f") for k, a in features.items()}


def scale(features, params):
    return {k: np.clip((features[k]-params[k+"_mean"]) / params[k+"_std"], -5, 5).astype("f")
            for k in INPUTS}
