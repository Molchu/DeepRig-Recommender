from __future__ import annotations

import json

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs
from sklearn.model_selection import train_test_split

from neuralrig.config import (
    CANDIDATE_NUMERIC_FEATURES,
    CANDIDATE_STRING_FEATURES,
    QUERY_STRING_FEATURES,
    TrainConfig,
)
from neuralrig.models.two_tower import NeuralRigModel


def _cast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    casted = df.copy()
    string_cols = set(QUERY_STRING_FEATURES + CANDIDATE_STRING_FEATURES + ["interaction_id"])
    for col in casted.columns:
        if col in string_cols:
            casted[col] = casted[col].astype(str)
        else:
            casted[col] = casted[col].astype(np.float32)
    return casted


def dataframe_to_tf_dataset(
    df: pd.DataFrame,
    batch_size: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    casted = _cast_dataframe(df)
    ds = tf.data.Dataset.from_tensor_slices(dict(casted))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(casted), seed=seed, reshuffle_each_iteration=True)
    if batch_size is not None:
        ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_vocabularies(interactions: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, list[str]]:
    vocab: dict[str, list[str]] = {}
    for feature in QUERY_STRING_FEATURES:
        vocab[feature] = sorted(interactions[feature].astype(str).unique().tolist())
    for feature in CANDIDATE_STRING_FEATURES:
        vocab[feature] = sorted(candidates[feature].astype(str).unique().tolist())
    return vocab


def train_and_export(config: TrainConfig) -> dict[str, float]:
    candidates_path = config.data_dir / "candidates.csv"
    interactions_path = config.data_dir / "interactions.csv"

    if not candidates_path.exists() or not interactions_path.exists():
        raise FileNotFoundError(
            "No se encontraron los datos en data/raw. Ejecuta primero scripts/generate_synthetic_data.py"
        )

    candidates = pd.read_csv(candidates_path)
    interactions = pd.read_csv(interactions_path)

    train_df, val_df = train_test_split(
        interactions,
        test_size=config.validation_split,
        random_state=config.random_seed,
    )

    train_ds = dataframe_to_tf_dataset(
        train_df,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.random_seed,
    )
    val_ds = dataframe_to_tf_dataset(
        val_df,
        batch_size=config.batch_size,
        shuffle=False,
        seed=config.random_seed,
    )
    candidate_ds = dataframe_to_tf_dataset(
        candidates[CANDIDATE_STRING_FEATURES + CANDIDATE_NUMERIC_FEATURES],
        batch_size=None,
        shuffle=False,
        seed=config.random_seed,
    )

    vocabularies = build_vocabularies(interactions, candidates)
    model = NeuralRigModel(
        vocabularies=vocabularies,
        candidate_dataset=candidate_ds,
        embedding_dim=config.embedding_dim,
        ranking_weight=config.ranking_weight,
        thermal_weight=config.thermal_weight,
        bottleneck_weight=config.bottleneck_weight,
    )
    model.compile(optimizer=tf.keras.optimizers.Adagrad(config.learning_rate))

    config.model_dir.mkdir(parents=True, exist_ok=True)
    tb_callback = tf.keras.callbacks.TensorBoard(
        log_dir=str(config.model_dir / "tb"),
        histogram_freq=1,
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=[tb_callback],
        verbose=1,
    )

    model.save_weights(config.model_dir / "model.weights.h5")

    index = tfrs.layers.factorized_top_k.BruteForce(model.query_model)
    index.index_from_dataset(
        candidate_ds.batch(256).map(
            lambda x: (x["candidate_id"], model.candidate_model(x))
        )
    )
    tf.saved_model.save(index, str(config.model_dir / "retrieval_index"))

    history_path = config.model_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)

    metrics = {
        "train_loss": float(history.history["loss"][-1]),
        "val_loss": float(history.history["val_loss"][-1]),
    }
    for candidate_key in ("val_rmse", "val_root_mean_squared_error"):
        if candidate_key in history.history:
            metrics["val_rmse"] = float(history.history[candidate_key][-1])
            break
    return metrics
