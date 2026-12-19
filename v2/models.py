"""Keras-only v2 networks. No custom layers at inference."""
import keras
from keras import layers as L
from .features import INPUTS

NAMES = ("Conv1D", "LSTM", "CNN-LSTM-Attention")


def build(name, shapes, steps, epochs=30):
    if name not in NAMES:
        raise ValueError(name)
    inputs = {k: keras.Input(shape=tuple(shapes[k]), name=k) for k in INPUTS}
    # Static profile is reserved for presence. It cannot leak subject offsets into activity.
    p = L.GaussianNoise(.035)(inputs["profile"])
    p = L.Dense(32, activation="swish")(p)
    p = L.Concatenate()([p, L.GlobalAveragePooling1D()(inputs["motion"])])
    p = L.Dense(16, activation="swish")(p)
    presence = L.Dense(1, activation="sigmoid", name="presence")(p)

    # Learn the spatial signature from carrier and antenna variations.
    s = L.GaussianNoise(.055)(inputs["spatial"])
    s = L.Dense(64, activation="swish")(s)
    s = L.Dropout(.28)(s)
    if name == NAMES[1]:
        s = L.Concatenate()([s, L.Dense(12, activation="tanh")(inputs["rhythm"])])
    elif name == NAMES[2]:
        s = L.Add()([s, L.Dense(64, activation="swish")(s)])
    s = L.Dense(32, activation="swish")(s)
    location = L.Dense(5, activation="softmax", name="location")(s)

    # Encode temporal change and separately preserve clip-wide rhythm and endpoint cues.
    m = L.GaussianNoise(.03)(inputs["motion"])
    if name == NAMES[0]:
        paths = [L.Conv1D(20, k, padding="same", activation="relu")(m) for k in (5, 15)]
        x = L.MaxPooling1D(3)(L.Concatenate()(paths))
        x = L.Conv1D(40, 5, padding="same", activation="relu")(x)
        x = L.Conv1D(32, 3, padding="same", dilation_rate=3, activation="relu")(x)
    elif name == NAMES[1]:
        x = L.AveragePooling1D(3)(m)
        x = L.Bidirectional(L.LSTM(24, return_sequences=True))(x)
        x = L.Dropout(.18)(x)
    else:
        x = L.Conv1D(32, 7, padding="same", use_bias=False)(m)
        x = L.BatchNormalization()(x)
        x = L.MaxPooling1D(3)(L.ReLU()(x))
        x = L.Bidirectional(L.LSTM(20, return_sequences=True))(x)
        context = L.MultiHeadAttention(num_heads=2, key_dim=12, dropout=.12)(x, x)
        x = L.LayerNormalization()(L.Add()([x, context]))
    summary = L.Dense(40, activation="swish")(inputs["rhythm"])
    h = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x), summary])
    h = L.Dropout(.28)(h)
    h = L.Dense(48, activation="swish")(h)
    activity = L.Dense(9, activation="softmax", name="activity")(h)
    model = keras.Model(inputs, dict(presence=presence, location=location, activity=activity), name=name)
    schedule = keras.optimizers.schedules.CosineDecay(.0015, steps * epochs, alpha=.12)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=schedule, weight_decay=.001, global_clipnorm=2),
                  loss=dict(presence="binary_crossentropy", location="sparse_categorical_crossentropy",
                            activity="sparse_categorical_crossentropy"),
                  loss_weights=dict(presence=.4, location=1., activity=1.),
                  metrics={"presence":[keras.metrics.BinaryAccuracy(name="acc")]},
                  weighted_metrics={k:[keras.metrics.SparseCategoricalAccuracy(name="acc")]
                                    for k in ("location", "activity")}, jit_compile=False)
    return model
