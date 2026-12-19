"""Download specific source files and persist reproducible feature shards."""
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile
import numpy as np
import pandas as pd
from ml.download import BASE, metadata
from ml.preprocess import inspect_csv, split, LABELS, write_json
from .features import VERSION, INPUTS, read_mat, extract, ut_motion, normalize

UT_FOLDER = 'https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt'
UT_LABELS = ['Lying Down', 'Fall', 'Walking', 'Picking Up', 'Run', 'Sitting Down', 'Standing Up']


def records(cache):
    table, counts = inspect_csv(metadata(cache))
    frame = table[table.environment.eq('classroom')].reset_index(drop=True)
    assert len(frame) == 1386 and frame.groupby('wifi_band').size().to_dict() == {'2.4':693, '5':693}
    frame = split(frame)
    frame.loc[frame.presence.eq(0), 'group'] = frame.loc[frame.presence.eq(0)].apply(lambda r: f'empty-{r.wifi_band}-{(r.number-1)//9}', axis=1)
    assert frame[frame.presence.eq(1)].groupby('subject').split.nunique().max() == 1
    return frame, counts


def one(row, cache):
    dest = cache / f'{row.id}.npz'
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            if str(z['version']) == VERSION and str(z['id']) == row.id:
                return {k:z[k] for k in (*INPUTS, 'trace')}
    name = f'wifi_csi/mat/{row.id}.mat'
    url = BASE + quote(name, safe='')
    raw = subprocess.check_output(['curl','-fsSL','--retry','5','--retry-delay','2','--max-time','150','--max-filesize','32000000',url])
    if raw.startswith(b'PK'):
        with ZipFile(io.BytesIO(raw)) as z:
            entry, = z.infolist()
            if Path(entry.filename).name != Path(name).name or entry.file_size > 64000000:
                raise ValueError('Unexpected MAT archive')
            raw = z.read(entry)
    csi, time = read_mat(io.BytesIO(raw))
    result = extract(csi, time, row.wifi_band)
    tmp = dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp, id=row.id, version=VERSION, **result)
    tmp.replace(dest)
    return result


def features(frame, directory):
    directory = Path(directory)/VERSION
    directory.mkdir(parents=True, exist_ok=True)
    rows = list(frame.itertuples(index=False))
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = []
        for i, value in enumerate(pool.map(lambda row: one(row, directory), rows), 1):
            result.append(value)
            if i%50 == 0 or i == len(rows):
                print(f'WiMANS {i}/{len(rows)}', flush=True)
    return {k:np.stack([r[k] for r in result]) for k in result[0]}


def ut_data(base, cache):
    import gdown
    base, cache = Path(base), Path(cache)
    dest = cache/'ut-motion-v3.npz'
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            return z['motion'], z['rhythm'], z['labels']
    # Only source training files are extracted; the provider archive is temporary.
    base.mkdir(parents=True, exist_ok=True)
    x, y = base/'X_train.csv', base/'y_train.csv'
    if not (x.is_file() and y.is_file()):
        archive = next(iter(base.rglob('UT_HAR.zip')), None)
        if archive is None:
            archive = Path('/content/UT_HAR.zip')
            if not archive.is_file():
                gdown.download(id='1fEiI3nAoOsddR5qcJQXqz4ocM3aMAcwz', output=str(archive), quiet=False)
        if not archive.is_file():
            raise FileNotFoundError(f'UT_HAR.zip: {UT_FOLDER}; manuel olarak {base} altına koyun.')
        import shutil
        with ZipFile(archive) as z:
            for dest, parent in ((x,'data'),(y,'label')):
                matches = [entry for entry in z.infolist() if Path(entry.filename).name == dest.name and Path(entry.filename).parent.name == parent and not entry.is_dir()]
                if len(matches) != 1 or matches[0].file_size > 1500000000:
                    raise ValueError(f'Unexpected UT-HAR archive: {dest.name}')
                tmp = dest.with_suffix('.partial')
                with z.open(matches[0]) as src, tmp.open('wb') as out:
                    shutil.copyfileobj(src,out)
                tmp.replace(dest)
    raw = np.load(x, allow_pickle=False, mmap_mode='r')
    labels = np.load(y, allow_pickle=False).ravel()
    if len(raw) != len(labels) or len(labels) != 3977 or set(labels) != set(range(7)) or raw.size != len(labels)*250*90:
        raise ValueError('Unexpected SenseFi training dataset')
    pairs = [ut_motion(r.reshape(250,90)) for r in raw]
    m, r = [np.stack(s).astype('f') for s in zip(*pairs)]
    tmp = dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp, motion=m, rhythm=r, labels=labels.astype('i'))
    tmp.replace(dest)
    return m, r, labels.astype('i')


def prepare(frame, f, root):
    train = frame.split.eq('train')
    params = {}
    for k in INPUTS:
        x = f[k][train]
        axes = tuple(range(x.ndim-1))
        params[k+'_mean'] = x.mean(axes, dtype='d').astype('f')
        params[k+'_std'] = np.maximum(x.std(axes, dtype='d'),1e-5).astype('f')
    np.savez(root/'normalization.npz', **params)
    frame.to_csv(root/'splits.csv', index=False)
    write_json(root/'config.json', dict(version=3, features=VERSION, labels=LABELS, threshold=.5, environment='classroom', wifi_band=['2.4','5'], seconds=3, input_shapes={k:list(f[k].shape[1:]) for k in INPUTS}, ut_labels=UT_LABELS))
    result = {}
    for part in ('train','validation','test'):
        mask = frame.split.eq(part)
        sub = frame[mask]
        p = sub.presence.to_numpy('f')
        y = {'presence':p[:,None]}
        w = {'presence':np.ones_like(p)}
        for k in ('location','activity'):
            y[k] = np.array([LABELS[k].index(v) if b else 0 for v,b in zip(sub[k],p)],dtype='i')
            w[k] = p.copy()
            if part == 'train' and k == 'location':
                counts = np.bincount(y[k][p==1], minlength=5)
                w[k] *= (counts.sum()/(5*counts))[y[k]]
        result[part] = normalize({k:f[k][mask] for k in INPUTS},params), y,w
    return result,params
