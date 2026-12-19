"""CPU integration tests. No optimizer updates, no modifications to the running system."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/WiSense_Training_v2.ipynb"


def preflight():
    cells = json.loads(NB.read_text())["cells"]
    before = []
    for c in cells:
        if c["cell_type"] != "code":
            continue
        src = "".join(l for l in c["source"] if not l.startswith(("%","from IPython.display")))
        compile(src, c["id"], "exec")
        if "tiny = pilot(data)" in src:
            break
        if "from google.colab import drive" in src:
            src = src[src.index("BASE = "):]
        if "assert gpus," in src:
            src = src[:src.index("assert gpus,")]
        before.append(src)
    return "display = lambda *args: None\n" + "\n".join(before)


class Notebook(unittest.TestCase):
    def check_source(self, source, checks):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)/"drive/MyDrive/WiSense"
            base.mkdir(parents=True)
            (base/"classroom24-v1/artifacts").mkdir(parents=True)
            (base/"classroom24-v1/artifacts/splits.csv").symlink_to(ROOT/"artifacts/splits.csv")
            if source == "raw":
                (base/"raw").symlink_to(ROOT/"data/raw")
                (base/"annotation.csv").symlink_to(ROOT/"data/raw/annotation.csv")
            else:
                (base/"WiSense_v2_data.zip").symlink_to(ROOT/"WiSense_v2_data.zip")
            program = preflight().replace("/content/",td+"/") + "\n" + checks
            file = Path(td)/"check.py"
            file.write_text(program)
            subprocess.run([sys.executable, str(file)], cwd=td, check=True, stdout=subprocess.DEVNULL)
            for p in ("features","train","data","models","predict","report"):
                self.assertEqual((Path(td)/f"wisense_v2_src/v2/{p}.py").read_bytes(),
                                 (ROOT/f"v2/{p}.py").read_bytes())

    def test_raw_cache(self):
        self.check_source("raw", """
from v2.features import extract
assert len(data['train'][0]['motion']) == 459
assert len(data['validation'][0]['motion']) == len(data['test'][0]['motion']) == 117
cached, _ = load_cache(selected,CACHE)
for i in (0,100,305,692):
    sample = np.load(BASE/'raw/wifi_csi/amp'/f"{selected.id.iloc[i]}.npy")
    feat = extract(sample)
    for key in INPUTS:
        np.testing.assert_allclose(cached[key][i],feat[key],atol=1e-6)
with np.load(ROOT/'normalization.npz') as p:
    for key in INPUTS:
        rows = parts.split=='train'
        if key!='profile':
            rows &= parts.presence.eq(1)
        ref = features[key][rows].reshape(-1,features[key].shape[-1]).mean(0,dtype='d')
        np.testing.assert_allclose(p[key+'_mean'],ref,rtol=1e-6,atol=1e-7)
""")

    def test_backup_and_keras(self):
        self.check_source("backup", """
from v2.models import build
from v2.train import Quality, stream, Persist, ResumeStop
from v2.report import choose, score
from v2.predict import Predictor
from ml.preprocess import LABELS
tiny=pilot(data)
assert len(tiny['train'][0]['profile'])==48 and len(tiny['validation'][0]['profile'])==24
models={}
x,y,w=next(iter(stream(tiny['validation'])))
(ROOT/'models').mkdir()
for name in NAMES:
    model=build(name,{k:v.shape[1:] for k,v in x.items()},steps=3)
    logs=model.test_on_batch(x,y,sample_weight=w,return_dict=True)
    assert all(k+'_acc' in logs and k+'_loss' in logs for k in LABELS)
    model.optimizer.build(model.trainable_variables)
    cb=Quality(tiny['validation'])
    cb.set_model(model)
    cb.on_epoch_end(0,logs)
    assert 0 <= logs['val_quality'] <= 1
    checkpoint=keras.callbacks.ModelCheckpoint(str(ROOT/'models'/f'{name}.keras'), monitor='val_quality',
                mode='max', initial_value_threshold=-1., save_best_only=True)
    checkpoint.set_model(model)
    checkpoint.on_epoch_end(0,logs)
    state=ROOT/'resume'/name
    state.mkdir(parents=True)
    history=[]
    persist=Persist(state,history)
    persist.set_model(model)
    persist.on_epoch_end(0,logs)
    restored=keras.models.load_model(state/'1.keras')
    assert restored.optimizer.iterations.numpy()==0
    stop=ResumeStop([.3,.25]);stop.set_model(restored);stop.on_train_begin()
    assert stop.wait==1
    models[name]=keras.models.load_model(ROOT/'models'/f'{name}.keras',compile=False)
deployed,selection,quality=choose(models,data['validation'])
deployed.save(ROOT/'models/best.keras')
pred=Predictor(ROOT)
for k,v in deployed(x,training=False).items():
    np.testing.assert_allclose(pred.model(x,training=False)[k],v,atol=1e-6)
test_shapes=score(pred.model,data['validation'])
assert test_shapes['presence']['n']==117 and test_shapes['activity']['n']==99
demo(parts,features,ROOT)
with np.load(ROOT/'demo/samples.npz') as z:
    assert z['trace'].shape == (117,100,3)
    assert set(z['ids'])==set(parts.loc[parts.split.eq('test'),'id'])
""")

if __name__ == "__main__":
    unittest.main()
