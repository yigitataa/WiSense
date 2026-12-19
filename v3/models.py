"""Standard Keras layers only, including transferable activity backbone."""
import keras
from keras import layers as L
from .features import INPUTS

NAMES = ('Conv1D', 'LSTM', 'CNN-LSTM-Attention', 'UT-Transfer', 'Amplitude-Only')


def encoder(kind, shapes):
    motion = keras.Input(shapes['motion'], name='motion')
    rhythm = keras.Input(shapes['rhythm'], name='rhythm')
    x = L.GaussianNoise(.025)(motion)
    if kind == 'LSTM':
        x = L.AveragePooling1D(3)(x)
        x = L.Bidirectional(L.LSTM(32, return_sequences=True))(x)
    else:
        x = L.Concatenate()([L.Conv1D(24,k,padding='same',activation='swish')(x) for k in (5,15)])
        x = L.MaxPooling1D(3)(x)
        x = L.Conv1D(48,5,padding='same',activation='swish')(x)
        if kind == 'CNN-LSTM-Attention':
            x = L.Bidirectional(L.LSTM(24, return_sequences=True))(x)
            attention = L.MultiHeadAttention(2,12,dropout=.1)(x,x)
            x = L.LayerNormalization()(L.Add()([x,attention]))
    x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x), L.Dense(48,activation='swish')(rhythm)])
    x = L.Dropout(.25)(x)
    return keras.Model({'motion':motion,'rhythm':rhythm},L.Dense(64,activation='swish')(x),name='activity_encoder')


def pretrainer(shapes):
    enc = encoder('Conv1D',shapes)
    inputs = {k:keras.Input(shapes[k],name=k) for k in ('motion','rhythm')}
    model = keras.Model(inputs,L.Dense(7,activation='softmax')(enc(inputs)),name='UT_HAR_pretraining')
    model.compile(keras.optimizers.Adam(0.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return model


def build(name, shapes, pretrained=None):
    inputs = {k:keras.Input(shapes[k],name=k) for k in INPUTS}
    kind = 'Conv1D' if name in ('UT-Transfer','Amplitude-Only') else name
    enc = encoder(kind, shapes)
    if pretrained is not None:
        enc.set_weights(pretrained.get_layer('activity_encoder').get_weights())
    h = enc({k:inputs[k] for k in ('motion','rhythm')})
    activity = L.Dense(9,activation='softmax',name='activity')(h)
    profile = L.Dense(64,activation='swish',kernel_regularizer=keras.regularizers.l2(.001))(inputs['profile'])
    phase_input = L.Rescaling(0.)(inputs['phase']) if name == 'Amplitude-Only' else inputs['phase']
    phase = L.Dense(64,activation='swish',kernel_regularizer=keras.regularizers.l2(.001))(phase_input)
    spatial = L.Dense(48,activation='swish')(inputs['spatial'])
    s = L.Concatenate()([profile,phase,spatial,inputs['band']])
    s = L.Dense(64,activation='swish')(L.Dropout(.35)(s))
    location = L.Dense(5,activation='softmax',name='location')(s)
    p = L.Concatenate()([profile, L.GlobalAveragePooling1D()(inputs['motion']),inputs['band']])
    presence = L.Dense(1,activation='sigmoid',name='presence')(L.Dense(24,activation='swish')(p))
    model = keras.Model(inputs,dict(activity=activity,location=location,presence=presence),name=name)
    model.compile(keras.optimizers.AdamW(.0005 if pretrained is not None else .001,weight_decay=.001,global_clipnorm=2),
        loss={'presence':'binary_crossentropy','location':'sparse_categorical_crossentropy','activity':'sparse_categorical_crossentropy'},
        loss_weights={'presence':.4,'location':1.,'activity':1.}, metrics={'presence':[keras.metrics.BinaryAccuracy(name='acc')]},
        weighted_metrics={k:[keras.metrics.SparseCategoricalAccuracy(name='acc')] for k in ('location','activity')},jit_compile=False)
    return model
