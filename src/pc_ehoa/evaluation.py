"""Leakage-safe, perturbation-aware subset evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


Array = np.ndarray


@dataclass(frozen=True)
class PreparedFold:
    X_train: Array
    y_train: Array
    validation_views: tuple[Array, ...]
    y_valid: Array


@dataclass(frozen=True)
class FitnessRecord:
    fitness: float
    mean_balanced_accuracy: float
    std_balanced_accuracy: float
    robust_balanced_accuracy: float
    selected_count: int
    redundancy: float


def _perturbed_views(
    X: Array,
    *,
    rng: np.random.Generator,
    noise_scale: float,
    missing_rate: float,
    repeats: int,
) -> tuple[Array, ...]:
    """Return clean plus deterministic noise/missingness environments."""
    views: list[Array] = [X.copy()]
    for _ in range(repeats):
        noisy = X + rng.normal(0.0, noise_scale, size=X.shape)
        views.append(noisy)
        missing = X.copy()
        missing[rng.random(X.shape) < missing_rate] = 0.0
        views.append(missing)
    return tuple(views)


def prepare_folds(
    X: Array,
    y: Array,
    *,
    n_folds: int,
    seed: int,
    perturbations: int,
    noise_scale: float,
    missing_rate: float,
) -> tuple[list[PreparedFold], Array]:
    """Fit all preprocessing inside training folds and prebuild validation views."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    minimum_class = int(np.bincount(y).min())
    splits = min(n_folds, minimum_class)
    if splits < 2:
        raise ValueError("Each class must contain at least two observations")

    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    folds: list[PreparedFold] = []
    for fold_index, (train_index, valid_index) in enumerate(cv.split(X, y)):
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_train = scaler.fit_transform(imputer.fit_transform(X[train_index]))
        X_valid = scaler.transform(imputer.transform(X[valid_index]))
        rng = np.random.default_rng(seed + 10_000 + fold_index)
        views = _perturbed_views(
            X_valid,
            rng=rng,
            noise_scale=noise_scale,
            missing_rate=missing_rate,
            repeats=perturbations,
        )
        folds.append(PreparedFold(X_train, y[train_index], views, y[valid_index]))

    imputed = SimpleImputer(strategy="median").fit_transform(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.nan_to_num(np.abs(np.corrcoef(imputed, rowvar=False)), nan=0.0)
    np.fill_diagonal(correlation, 0.0)
    return folds, correlation


class SubsetEvaluator:
    """Risk-sensitive wrapper objective with an explicit redundancy term."""

    def __init__(
        self,
        folds: list[PreparedFold],
        correlation: Array,
        *,
        accuracy_weight: float = 0.95,
        sparsity_weight: float = 0.03,
        redundancy_weight: float = 0.02,
        risk_aversion: float = 0.50,
        clean_only: bool = False,
    ) -> None:
        weights = accuracy_weight + sparsity_weight + redundancy_weight
        if not np.isclose(weights, 1.0):
            raise ValueError("Objective weights must sum to one")
        self.folds = folds
        self.correlation = correlation
        self.accuracy_weight = accuracy_weight
        self.sparsity_weight = sparsity_weight
        self.redundancy_weight = redundancy_weight
        self.risk_aversion = risk_aversion
        self.clean_only = clean_only
        self.cache: dict[bytes, FitnessRecord] = {}
        self.evaluations = 0

    def evaluate(self, mask: Array) -> FitnessRecord:
        mask = np.asarray(mask, dtype=bool)
        key = np.packbits(mask.astype(np.uint8)).tobytes() + len(mask).to_bytes(4, "little")
        if key in self.cache:
            return self.cache[key]
        selected = np.flatnonzero(mask)
        if not len(selected):
            record = FitnessRecord(1.0, 0.0, 0.0, 0.0, 0, 1.0)
            self.cache[key] = record
            return record

        scores: list[float] = []
        for fold in self.folds:
            model = KNeighborsClassifier(n_neighbors=min(5, len(fold.y_train)))
            model.fit(fold.X_train[:, selected], fold.y_train)
            views = fold.validation_views[:1] if self.clean_only else fold.validation_views
            for view in views:
                prediction = model.predict(view[:, selected])
                scores.append(balanced_accuracy_score(fold.y_valid, prediction))

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        robust_score = float(np.clip(mean_score - self.risk_aversion * std_score, 0.0, 1.0))
        if len(selected) > 1:
            block = self.correlation[np.ix_(selected, selected)]
            redundancy = float(block.sum() / (len(selected) * (len(selected) - 1)))
        else:
            redundancy = 0.0
        sparsity = len(selected) / len(mask)
        fitness = (
            self.accuracy_weight * (1.0 - robust_score)
            + self.sparsity_weight * sparsity
            + self.redundancy_weight * redundancy
        )
        record = FitnessRecord(
            float(fitness), mean_score, std_score, robust_score, len(selected), redundancy
        )
        self.cache[key] = record
        self.evaluations += 1
        return record
