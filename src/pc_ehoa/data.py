"""Reproducible benchmark datasets used by the experiments."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_wine,
    make_classification,
)


def load_dataset(name: str, seed: int = 42) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a public or deterministic synthetic classification dataset."""
    if name == "breast_cancer":
        bunch = load_breast_cancer()
        return bunch.data.astype(float), bunch.target.astype(int), list(bunch.feature_names)
    if name == "wine":
        bunch = load_wine()
        return bunch.data.astype(float), bunch.target.astype(int), list(bunch.feature_names)
    if name == "digits":
        bunch = load_digits()
        keep = np.var(bunch.data, axis=0) > 0
        names = [f"pixel_{index}" for index in np.flatnonzero(keep)]
        return bunch.data[:, keep].astype(float), bunch.target.astype(int), names
    if name == "synthetic_hd":
        X, y = make_classification(
            n_samples=500,
            n_features=200,
            n_informative=20,
            n_redundant=30,
            n_repeated=0,
            n_classes=2,
            weights=[0.65, 0.35],
            class_sep=1.2,
            flip_y=0.02,
            random_state=seed,
        )
        return X.astype(float), y.astype(int), [f"x_{index}" for index in range(X.shape[1])]
    raise ValueError(f"Unknown dataset: {name}")


DATASETS = ("breast_cancer", "wine", "digits", "synthetic_hd")
