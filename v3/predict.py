"""Local inference on exported features or original MAT files."""
from pathlib import Path
import json
import keras
import numpy as np
from .features import INPUTS, VERSION, normalize, read_mat, extract

class Predictor:
    def __init__(self, root):
        root=Path(root)
        self.config=json.loads((root/'config.json').read_text())
        if self.config['features']!=VERSION: raise ValueError('Feature version mismatch')
        with np.load(root/'normalization.npz',allow_pickle=False) as z: self.params={k:z[k] for k in z.files}
        self.model=keras.models.load_model(root/'models/best.keras',compile=False)
    def predict(self, features, band=None):
        if isinstance(features,(str,Path)):
            if str(band) not in ('2.4','5'): raise ValueError('Supply recording band')
            csi,t=read_mat(features)
            features=extract(csi,t,band)
        for k in INPUTS:
            if list(features[k].shape)!=self.config['input_shapes'][k] or not np.isfinite(features[k]).all(): raise ValueError(k)
        p=self.model(normalize({k:features[k][None] for k in INPUTS},self.params),training=False)
        probability=float(p['presence'][0,0]); present=probability>=self.config['threshold']
        result={'presence':present,'p_present':probability,'scores':{'presence':probability if present else 1-probability}}
        for k in ('activity','location'):
            values=np.asarray(p[k][0]); result[k]=self.config['labels'][k][int(values.argmax())] if present else None
            result['scores'][k]=float(values.max()) if present else None
        return result
