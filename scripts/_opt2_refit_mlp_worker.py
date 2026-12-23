"""Isolated TensorFlow/Keras worker for Stage 3 Multi-Encoder MLP 100%-train refit."""

from __future__ import annotations

import argparse
import math
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf


def build_low_var_ordinal_mlp(
    input_dim: int, in_drop: float = 0.20, h1_drop: float = 0.45, h2_drop: float = 0.45
) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), dtype="float32"),
            tf.keras.layers.Dropout(in_drop),
            tf.keras.layers.Dense(192),
            tf.keras.layers.LayerNormalization(epsilon=1e-5),
            tf.keras.layers.Activation("silu"),
            tf.keras.layers.Dropout(h1_drop),
            tf.keras.layers.Dense(64),
            tf.keras.layers.LayerNormalization(epsilon=1e-5),
            tf.keras.layers.Activation("silu"),
            tf.keras.layers.Dropout(h2_drop),
            tf.keras.layers.Dense(2),
        ],
        name="low_var_ordinal_mlp",
    )


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def predict_proba(model: tf.keras.Model, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    chunks = []
    X_f = np.asarray(X, dtype=np.float32)
    for i in range(0, len(X_f), batch_size):
        xb = tf.convert_to_tensor(X_f[i : i + batch_size], dtype=tf.float32)
        chunks.append(tf.nn.sigmoid(model(xb, training=False)).numpy())
    return np.vstack(chunks).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--epochs", type=int, default=33)
    ap.add_argument("--label-smooth", type=float, default=0.05)
    args = ap.parse_args()

    data = np.load(args.in_npz)
    X_tr = data["X_tr"].astype(np.float32)
    Y_tr_raw = data["Y_tr"].astype(np.float32)
    X_te = data["X_te"].astype(np.float32)

    ls = float(args.label_smooth)
    Y_tr_sm = Y_tr_raw * (1.0 - ls) + 0.5 * ls

    device_label = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    seeds = [42, 1042, 2042]
    batch_size = 256
    steps_per_epoch = math.ceil(len(X_tr) / batch_size)

    tr_acc = np.zeros((len(X_tr), 2), dtype=np.float64)
    te_acc = np.zeros((len(X_te), 2), dtype=np.float64)

    for s in seeds:
        tf.keras.backend.clear_session()
        set_all_seeds(s)
        model = build_low_var_ordinal_mlp(
            input_dim=X_tr.shape[1], in_drop=0.20, h1_drop=0.45, h2_drop=0.45
        )
        lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=8e-4,
            decay_steps=args.epochs * steps_per_epoch,
            alpha=1e-4 / 8e-4,
        )
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(
                learning_rate=lr_schedule, weight_decay=3e-2, global_clipnorm=1.0
            ),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        )
        model.fit(
            X_tr,
            Y_tr_sm,
            batch_size=batch_size,
            epochs=args.epochs,
            shuffle=True,
            verbose=0,
        )
        tr_acc += predict_proba(model, X_tr) / len(seeds)
        te_acc += predict_proba(model, X_te) / len(seeds)

    np.savez(args.out_npz, tr_probs=tr_acc, te_probs=te_acc, device=np.array([device_label]))


if __name__ == "__main__":
    main()
