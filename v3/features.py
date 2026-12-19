"""Shared record transforms. UT-HAR and WiMANS use the same motion encoder."""
import numpy as np
from scipy.io import loadmat
from v2.features import motion_features, spatial_features

BINS = 150
VERSION = 'hybrid-phase-v3.1'
INPUTS = ('motion', 'rhythm', 'spatial', 'profile', 'phase', 'band')


def resample(a, time=None, bins=BINS):
    a = np.asarray(a)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError('Invalid signal')
    t = np.linspace(0, 1, len(a)) if time is None else time
    grid = np.linspace(0, 1, bins + 1)
    # Interpolate cumulative integrals to obtain time-bin averages with anti-aliasing.
    flat = a.reshape(len(a), -1)
    cum = np.vstack([np.zeros((1, flat.shape[1])), np.cumsum((flat[1:] + flat[:-1]) * .5 * np.diff(t)[:, None], axis=0)])
    out = np.stack([np.diff(np.interp(grid, t, col)) * bins for col in cum.T], axis=1)
    return out.reshape((bins,) + a.shape[1:]).astype('f')


def relative(a, time=None):
    a = np.abs(a).reshape(len(a), 90).astype('f')
    return resample(a / np.maximum(a.mean(1, keepdims=True), 1e-8), time)


def ut_motion(a):
    return motion_features(relative(a))


def read_mat(source):
    trace = np.asarray(loadmat(source, squeeze_me=True, struct_as_record=False)['trace']).ravel()
    csi = np.stack([r.csi for r in trace])
    timestamp = np.array([int(r.timestamp_low) for r in trace], dtype=np.int64)
    if csi.ndim != 4 or csi.shape[1:] != (3, 3, 30) or not np.iscomplexobj(csi):
        raise ValueError(f'Unexpected complex CSI {csi.shape}')
    delta = np.mod(np.diff(timestamp), 2**32)
    if np.any(delta > 500000) or delta.sum() == 0:
        raise ValueError('Invalid packet timestamps')
    time = np.r_[0, np.cumsum(delta)] / delta.sum()
    # Duplicate timestamps can occur; retain the last observation for each timestamp.
    keep = np.r_[np.diff(time) > 0, True]
    return csi[keep], time[keep]


def extract(csi, time, band):
    if csi.shape[1:] != (3, 3, 30) or not np.isfinite(csi).all() or not np.iscomplexobj(csi):
        raise ValueError('Invalid complex CSI')
    amp = np.abs(csi)
    envelope = relative(np.linalg.norm(amp, axis=1), time)
    motion, rhythm = motion_features(envelope)
    # Preserve both antenna axes and static relative channel fingerprints.
    relative_amp = amp / np.maximum(amp.mean((1, 2, 3), keepdims=True), 1e-8)
    static = resample(relative_amp, time)
    profile = np.concatenate([static.mean(0).ravel(), static.std(0).ravel()])
    phase = []
    for left, right in ((0, 1), (0, 2), (1, 2)):
        h1, h2 = csi[:, :, left, :], csi[:, :, right, :]
        cross = h1 * h2.conj()
        power = np.abs(cross)
        valid = power > np.maximum(np.median(power, axis=0, keepdims=True) * .05, 1e-8)
        unit = np.where(valid, cross / np.maximum(power, 1e-8), 0)
        z = resample(np.stack([unit.real, unit.imag], axis=-1), time)
        phase.extend([z.mean(0).ravel(), z.std(0).ravel(), np.abs(np.diff(z, axis=0)).mean(0).ravel()])
    trace = resample(np.log1p(amp[:, :, 0, 0]), time, 100)
    result = dict(motion=motion, rhythm=rhythm, spatial=spatial_features(envelope), profile=profile,
                  phase=np.concatenate(phase), band=np.array([float(str(band) == '5')]), trace=trace)
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError('Non-finite feature')
    return {key: np.asarray(value, dtype='f') for key, value in result.items()}


def normalize(features, params):
    return {k: np.clip((features[k] - params[k+'_mean']) / params[k+'_std'], -6, 6).astype('f') for k in INPUTS}
