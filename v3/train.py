"""Colab training and validation-only class-wise probability fusion."""
import json
from pathlib import Path
import numpy as np
import keras
from scipy.optimize import minimize
from ml.preprocess import LABELS, write_json
from v2.train import Quality, Persist, ResumeStop, stream, selection_stats
from .models import NAMES, build, pretrainer


def pretrain(ut, params, shapes, root, epochs=15):
    m,r,y = ut
    x = {k:np.clip((v-params[k+'_mean'])/params[k+'_std'],-6,6).astype('f') for k,v in [('motion',m),('rhythm',r)]}
    path = root/'models/UT-pretrained.keras'
    path.parent.mkdir(exist_ok=True,parents=True)
    history_path = root/'metrics/ut_pretrain.json'
    # Use only source training examples. Fixed epochs avoid selecting on overlapping UT windows.
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    if len(history) and not path.exists():
        raise ValueError('UT checkpoint missing')
    keras.utils.set_random_seed(42)
    model = keras.models.load_model(path) if history else pretrainer(shapes)
    class Save(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            temp = path.with_name('ut-next.keras')
            self.model.save(temp)
            temp.replace(path)
            history.append({k:float(v) for k,v in logs.items()})
            write_json(history_path,history)
    if len(history)<epochs:
        model.fit(x,y,batch_size=32,epochs=epochs,initial_epoch=len(history),callbacks=[Save()],verbose=2)
    return model


def train(name,data,root,epochs=30,pretrained=None):
    keras.utils.set_random_seed(42 if name in ('Conv1D','Amplitude-Only','UT-Transfer') else 42 + NAMES.index(name))
    state=root/'resume'/name
    state.mkdir(parents=True,exist_ok=True)
    best=root/'models'/f'{name}.keras'
    best.parent.mkdir(parents=True,exist_ok=True)
    log=state/'log.json'
    history=json.loads(log.read_text()) if log.exists() else []
    scores=[h['val_quality'] for h in history]
    initial=len(history)
    if initial>=epochs or (scores and initial-1-scores.index(max(scores))>=9):
        if not best.exists(): raise FileNotFoundError(best)
        return history
    shapes={k:v.shape[1:] for k,v in data['train'][0].items()}
    model=keras.models.load_model(state/f'{initial%2}.keras') if initial else build(name,shapes,pretrained)
    model.fit(stream(data['train'],True),validation_data=stream(data['validation']),epochs=epochs,initial_epoch=initial,verbose=2,
              callbacks=[Quality(data['validation']),keras.callbacks.ModelCheckpoint(str(best),monitor='val_quality',mode='max',save_best_only=True,initial_value_threshold=max(scores,default=-1)),Persist(state,history),ResumeStop(scores)])
    return history


def mix(probs,weights):
    value=np.einsum('nmc,mc->nc',probs,weights)
    return value / np.maximum(value.sum(1,keepdims=True),1e-9)


def fit_weights(probs,y):
    # Regularized likelihood on held-out WiMANS validation participant only.
    n,m,c=probs.shape
    uniform=np.full((m,c),1/m)
    def objective(flat):
        w=flat.reshape(m,c)
        pred=mix(probs,w)
        return -np.log(np.maximum(pred[np.arange(n),y],1e-8)).mean()+.12*np.square(w-uniform).sum()/c
    result=minimize(objective,uniform.ravel(),method='SLSQP',bounds=[(0.,1.)]*(m*c),constraints=[{'type':'eq','fun':lambda f:f.reshape(m,c).sum(0)-1}],options={'maxiter':150,'ftol':1e-7})
    return result.x.reshape(m,c) if result.success else uniform


def choose(models, validation):
    x,y,_=validation
    predictions={name:model.predict(x,batch_size=32,verbose=0) for name,model in models.items()}
    inputs={k:keras.Input(v.shape[1:],name=k) for k,v in x.items()}
    out={n:m(inputs,training=False) for n,m in models.items()}
    ops=keras.ops
    heads={}; selection={}
    for task,labels in LABELS.items():
        names=list(models)
        valid=np.ones(len(y['presence']),bool) if task=='presence' else y['presence'].ravel().astype(bool)
        target=y[task].ravel()[valid].astype(int)
        raw=np.stack([predictions[n][task][valid] for n in names],axis=1)
        if task=='presence': raw=np.concatenate([1-raw,raw],axis=-1)
        m,c=raw.shape[1:]
        from sklearn.metrics import f1_score, accuracy_score
        def quality(p):
            pred=p.argmax(1)
            return (accuracy_score(target,pred)+f1_score(target,pred,labels=range(c),average='macro',zero_division=0))/2
        options={'mean':np.full((m,c),1/m),'classwise':fit_weights(raw,target)}
        for i,n in enumerate(names):
            w=np.zeros((m,c)); w[i,:]=1; options[n]=w
        scores={n:float(quality(mix(raw,w))) for n,w in options.items()}
        winner=max(options,key=scores.get); w=options[winner]
        tensors=[ops.concatenate([1-out[n][task],out[n][task]],axis=-1) if task=='presence' else out[n][task] for n in names]
        # Fixed Dense kernels avoid custom serialization, one multiplier per model and class.
        weighted=[keras.layers.Dense(c,use_bias=False,trainable=False,kernel_initializer=keras.initializers.Constant(np.diag(row)),name=f'{task}_weight_{i}')(t) for i,(row,t) in enumerate(zip(w,tensors))]
        total=keras.layers.Add()(weighted)
        prob=ops.divide(total,ops.maximum(ops.sum(total,axis=-1,keepdims=True),1e-9))
        heads[task]=keras.layers.Activation('linear',name=task)(prob[:,1:] if task=='presence' else prob)
        selection[task]=dict(selected=winner,models=names,labels=labels,weights=w.tolist(),validation_scores=scores,learned_classwise=options['classwise'].tolist())
    return keras.Model(inputs,heads,name='WiSenseV3'),selection
