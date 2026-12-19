import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

from .preprocess import LABELS

NAMES = ("Conv1D", "LSTM", "CNN-LSTM-Attention")


def build(name, shape):
    signal = keras.Input(shape=shape, name="csi")
    if name == NAMES[0]:
        x = L.Conv1D(48, 5, padding="same", activation="relu")(signal)
        x = L.MaxPooling1D(2)(x)
        x = L.Conv1D(64, 3, padding="same", activation="relu")(x)
        x = L.GlobalAveragePooling1D()(x)
    elif name == NAMES[1]:
        x = L.LSTM(64)(signal)
        x = L.Dropout(0.3)(x)
    elif name == NAMES[2]:
        x = L.Conv1D(48, 5, padding="same", use_bias=False)(signal)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPooling1D(2)(x)
        x = L.LSTM(64, return_sequences=True)(x)
        x = L.Attention(use_scale=True, name="temporal_attention")([x, x])
        x = L.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(name)
    x = L.Dense(64, activation="relu")(x)
    x = L.Dropout(0.25)(x)
    outputs = {k: L.Dense(1, activation="sigmoid", name=k)(x) if k == "presence"
               else L.Dense(len(labels), activation="softmax", name=k)(x) for k, labels in LABELS.items()}
    model = keras.Model(signal, outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss={k: "binary_crossentropy" if k == "presence" else "sparse_categorical_crossentropy"
                        for k in outputs},
                  metrics={"presence": [keras.metrics.BinaryAccuracy(name="acc")]},
                  weighted_metrics={k: [keras.metrics.SparseCategoricalAccuracy(name="acc")]
                                    for k in ("location", "activity")}, jit_compile=False)
    return model
