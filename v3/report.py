"""Export real metrics and verify model reload on all held-out clips."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import keras
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from ml.preprocess import LABELS, truth, write_json
from ml.evaluate import plots, save
from v2.report import score, row
from .features import INPUTS, normalize
from .models import NAMES
from .train import choose


def finish(frame, f, data, params, root):
    metrics=root/'metrics'; metrics.mkdir(exist_ok=True)
    models={n:keras.models.load_model(root/'models'/f'{n}.keras',compile=False) for n in NAMES}
    model, selection=choose(models,data['validation'])
    write_json(metrics/'selection.json',selection)
    model.save(root/'models/best.keras')
    result={'best':'WiSenseV3','models':{},'deployment':{'selection':selection,'validation':score(model,data['validation'])}}
    rows=[]
    test=frame.split.eq('test')
    bands=frame.loc[test,'wifi_band'].to_numpy()
    for name, candidate in {**models,'WiSenseV3':model}.items():
        history=json.loads((root/'resume'/name/'log.json').read_text()) if name in models else []
        entry=dict(history=history,epoch=1+int(np.argmax([h['val_quality'] for h in history])) if history else None,parameters=candidate.count_params(),validation=score(candidate,data['validation']),test=score(candidate,data['test']))
        if name in models: result['models'][name]=entry
        else:
            result['deployment'].update(entry)
            entry = result['deployment']
        for band in ('2.4','5'):
            part=tuple({k:v[bands==band] for k,v in group.items()} for group in data['test'])
            entry.setdefault('by_band',{})[band]=score(candidate,part)
            rows.extend(dict(band=band,**row(name,k,v)) for k,v in entry['by_band'][band].items())
        rows.extend(dict(band='both',**row(name,k,v)) for k,v in entry['test'].items())
    write_json(metrics/'results.json',result)
    table=pd.DataFrame(rows); table.to_csv(metrics/'comparison.csv',index=False)
    # Historical comparison uses only the matched 2.4 GHz test set.
    reference=pd.read_csv('v2/results/v1_vs_v2.csv').iloc[:3]
    current=table[(table.model=='WiSenseV3') & (table.band=='2.4')].set_index('task')
    comparison=reference[['task','v1_accuracy','v2_accuracy','v1_macro_f1','v2_macro_f1']].copy()
    for key in ('accuracy','macro_f1'):
        comparison['v3_'+key]=comparison.task.map(current[key]); comparison['delta_'+key+'_pp']=100*(comparison['v3_'+key]-comparison['v2_'+key])
    comparison.to_csv(metrics/'v1_v2_v3.csv',index=False)
    print(comparison.to_string(index=False))
    plots(result,root)
    folder=root/'figures'
    for k,v in result['deployment']['test'].items():
        display=ConfusionMatrixDisplay(np.array(v['matrix']),display_labels=v['labels']); display.plot(xticks_rotation=55,cmap='Blues',colorbar=False); save(display.figure_,folder/f'WiSenseV3-{k}.png')
    fig, ax=plt.subplots(figsize=(10,4)); comparison.set_index('task')[['v1_accuracy','v2_accuracy','v3_accuracy']].plot.bar(ax=ax,rot=0,ylim=(0,1)); save(fig,folder/'v1_v2_v3.png')
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for ax,label in zip(axes,[None,'Nothing','Walking']):
        selected=frame.split.eq('train') & (frame.activity.isna() if label is None else frame.activity.eq(label))
        i=np.flatnonzero(selected)[0]; ax.plot((np.arange(100)+.5)*.03,f['trace'][i]); ax.set_title(label or 'Empty')
    axes[-1].set_xlabel('Seconds'); save(fig,folder/'csi.png')
    # Real predictions and archive, including unnormalized replay features and their band.
    demo=root/'demo'; demo.mkdir(exist_ok=True)
    records=[dict(id=r.id,wifi_band=r.wifi_band,environment=r.environment,truth=truth(r)) for r in frame[test].itertuples()]
    write_json(demo/'index.json',records)
    np.savez_compressed(demo/'samples.npz',ids=frame.loc[test,'id'].to_numpy(dtype=str),**{k:v[test] for k,v in f.items()})
    loaded=keras.models.load_model(root/'models/best.keras',compile=False)
    with np.load(demo/'samples.npz',allow_pickle=False) as pack:
        assert pack['ids'].tolist()==[r['id'] for r in records]
        x=normalize({k:pack[k] for k in INPUTS},params)
    a=model.predict(x,batch_size=32,verbose=0); b=loaded.predict(x,batch_size=32,verbose=0)
    for k in LABELS: np.testing.assert_allclose(a[k],b[k],atol=1e-6)
    for k,v in score(loaded,data['test']).items(): assert v['matrix']==result['deployment']['test'][k]['matrix']
    presence=b['presence'].ravel()>=.5
    for i,r in enumerate(records):
        r['prediction']={'presence':bool(presence[i]),**{k:LABELS[k][int(b[k][i].argmax())] if presence[i] else None for k in ('activity','location')}}
    write_json(metrics/'record_predictions.json',records)
    write_json(root/'versions.json',dict(python=sys.version.split()[0],keras=keras.__version__,tensorflow=tf.__version__,numpy=np.__version__))
    zip_path=root.parent/'WiSense_v3_export.zip'; tmp=zip_path.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in root.rglob('*'):
            if p.is_file() and 'resume' not in p.relative_to(root).parts: z.write(p,p.relative_to(root))
        for path in ('v3/__init__.py','v3/features.py','v3/predict.py','v2/__init__.py','v2/features.py'):
            z.write(path,path)
    tmp.replace(zip_path)
    with ZipFile(zip_path) as z: assert z.testzip() is None
    return result,zip_path
