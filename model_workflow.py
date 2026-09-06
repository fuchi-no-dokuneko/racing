"""Deterministic maintained model training and serialized inference."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from pipeline_io import atomic_write_json


class ModelInputError(ValueError):
    pass


def dataset_to_xy(dataset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if dataset.ndim != 2 or dataset.shape[0] == 0 or dataset.shape[1] < 4:
        raise ModelInputError("dataset must contain races, at least two horses, distance, and label")
    features = []
    labels = []
    for row in dataset:
        feature_parts = [np.asarray(part, dtype=float).reshape(-1) for part in row[:-1]]
        features.append(np.concatenate(feature_parts))
        labels.append(int(row[-1]))
    feature_array = np.asarray(features, dtype=float)
    label_array = np.asarray(labels, dtype=int)
    if not np.isfinite(feature_array).all():
        raise ModelInputError("features must contain only finite numbers")
    return feature_array, label_array


def train_model(dataset_path: str | Path, model_path: str | Path) -> Path:
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    dataset = np.load(dataset_path, allow_pickle=True)
    features, labels = dataset_to_xy(dataset)
    model = DecisionTreeClassifier(max_depth=4, random_state=0)
    model.fit(features, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=model_path.name + ".", dir=model_path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        joblib.dump(model, temporary)
        temporary.replace(model_path)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_write_json(
        model_path.with_suffix(model_path.suffix + ".json"),
        {
            "schema_version": "racing-tree-v1",
            "training_rows": int(features.shape[0]),
            "feature_count": int(features.shape[1]),
            "completion_status": "complete",
            "random_state": 0,
        },
    )
    return model_path


def predict_model(model_path: str | Path, dataset_path: str | Path) -> np.ndarray:
    model = joblib.load(model_path)
    dataset = np.load(dataset_path, allow_pickle=True)
    features, _labels = dataset_to_xy(dataset)
    return np.asarray(model.predict(features), dtype=int)
