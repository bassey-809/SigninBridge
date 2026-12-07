"""Model definitions. TensorFlow is imported lazily so data.py stays testable without it.

Only layers that TensorFlow.js can run are used (LSTM, GRU, Conv1D, Dense...).
A transformer (MultiHeadAttention) is intentionally NOT offered: TensorFlow.js cannot load it
from the Keras layers format, so it would break the browser export.
"""
from __future__ import annotations

from config import FEATURE_DIM, SEQ_LEN

ARCHITECTURES = ("lstm", "gru", "conv")


def build_model(num_classes: int, arch: str = "lstm"):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    if arch not in ARCHITECTURES:
        raise ValueError(f"arch must be one of {ARCHITECTURES}")

    inp = layers.Input(shape=(SEQ_LEN, FEATURE_DIM), name="landmarks")
    if arch == "lstm":
        x = layers.LSTM(96, return_sequences=True)(inp)
        x = layers.Dropout(0.3)(x)
        x = layers.LSTM(64)(x)
    elif arch == "gru":
        # reset_after=False = the classic GRU formulation that TensorFlow.js implements.
        x = layers.GRU(96, return_sequences=True, reset_after=False)(inp)
        x = layers.Dropout(0.3)(x)
        x = layers.GRU(64, reset_after=False)(x)
    else:  # conv: fastest in the browser, good when signs are short
        x = layers.Conv1D(64, 5, padding="same", activation="relu")(inp)
        x = layers.Conv1D(96, 5, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = models.Model(inp, out, name=f"signbridge_{arch}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
