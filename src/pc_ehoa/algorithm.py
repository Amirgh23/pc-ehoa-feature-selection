"""PC-EHOA: perturbation-risk fitness plus entropy-gated elite consensus."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import pandas as pd

from .evaluation import FitnessRecord, SubsetEvaluator, prepare_folds


Array = np.ndarray


@dataclass(frozen=True)
class PCEHOAConfig:
    n_hikers: int = 12
    max_iter: int = 15
    n_folds: int = 5
    sf_max: float = 3.0
    sf_min: float = 1.0
    w_max: float = 0.9
    w_min: float = 0.4
    c1: float = 2.0
    c2: float = 2.0
    consensus_strength: float = 1.25
    elite_fraction: float = 0.25
    perturbations: int = 1
    noise_scale: float = 0.10
    missing_rate: float = 0.05
    risk_aversion: float = 0.50
    accuracy_weight: float = 0.95
    sparsity_weight: float = 0.03
    redundancy_weight: float = 0.02
    seed: int = 42
    verbose: bool = False


@dataclass(frozen=True)
class PCEHOAResult:
    mask: Array
    fitness: float
    mean_balanced_accuracy: float
    std_balanced_accuracy: float
    robust_balanced_accuracy: float
    redundancy: float
    evaluations: int
    runtime_seconds: float


def normalized_binary_entropy(probability: Array) -> Array:
    """Binary entropy in [0, 1], used as an elite-disagreement measure."""
    p = np.clip(np.asarray(probability, dtype=float), 1e-9, 1.0 - 1e-9)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def _tent_sequence(size: int, x0: float = 0.7, split: float = 0.4) -> Array:
    values = np.empty(size, dtype=float)
    x = x0
    for index in range(size):
        x = x / split if x < split else (1.0 - x) / (1.0 - split)
        x = float(np.clip(x, 1e-8, 1.0 - 1e-8))
        values[index] = x
    return values


class PCEHOA:
    """Binary EHOA with optional perturbation risk and consensus guidance.

    Variants:
    - ``ehoa``: clean-fold objective, no redundancy and no consensus.
    - ``robust_ehoa``: perturbation-risk objective without consensus guidance.
    - ``pc_ehoa``: full proposed method.
    """

    def __init__(self, variant: str = "pc_ehoa", config: PCEHOAConfig | None = None) -> None:
        if variant not in {"ehoa", "robust_ehoa", "pc_ehoa"}:
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self.config = config or PCEHOAConfig()
        if self.config.n_hikers < 4 or self.config.max_iter < 1:
            raise ValueError("n_hikers must be >= 4 and max_iter must be positive")
        if not 0.0 < self.config.elite_fraction <= 0.5:
            raise ValueError("elite_fraction must be in (0, 0.5]")

    def _mask(self, position: Array) -> Array:
        probability = 1.0 / (1.0 + np.exp(-np.clip(position, -40.0, 40.0)))
        mask = self.rng.random(position.shape) < probability
        if not np.any(mask):
            mask[np.argmax(probability)] = True
        return mask

    @staticmethod
    def _elite_consensus(masks: Array, fitness: Array, elite_fraction: float) -> tuple[Array, Array]:
        elite_count = max(2, int(np.ceil(len(masks) * elite_fraction)))
        elite = masks[np.argsort(fitness)[:elite_count]]
        probability = elite.mean(axis=0)
        confidence = 1.0 - normalized_binary_entropy(probability)
        consensus_position = np.log(np.clip(probability, 0.05, 0.95) / np.clip(1.0 - probability, 0.05, 0.95))
        return consensus_position, confidence

    def fit(self, X: Array, y: Array) -> PCEHOAResult:
        started = time.perf_counter()
        cfg = self.config
        self.rng = np.random.default_rng(cfg.seed)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X and y are not aligned")

        clean_only = self.variant == "ehoa"
        perturbations = 0 if clean_only else cfg.perturbations
        folds, correlation = prepare_folds(
            X,
            y,
            n_folds=cfg.n_folds,
            seed=cfg.seed,
            perturbations=perturbations,
            noise_scale=cfg.noise_scale,
            missing_rate=cfg.missing_rate,
        )
        if clean_only:
            weights = dict(accuracy_weight=0.99, sparsity_weight=0.01, redundancy_weight=0.0)
            risk_aversion = 0.0
        else:
            weights = dict(
                accuracy_weight=cfg.accuracy_weight,
                sparsity_weight=cfg.sparsity_weight,
                redundancy_weight=cfg.redundancy_weight,
            )
            risk_aversion = cfg.risk_aversion
        evaluator = SubsetEvaluator(
            folds,
            correlation,
            risk_aversion=risk_aversion,
            clean_only=clean_only,
            **weights,
        )

        n_features = X.shape[1]
        lower, upper = -6.0, 6.0
        population = lower + _tent_sequence(cfg.n_hikers * n_features).reshape(cfg.n_hikers, n_features) * (upper - lower)
        velocity = self.rng.uniform(-1.0, 1.0, population.shape)
        personal_position = population.copy()
        personal_fitness = np.full(cfg.n_hikers, np.inf)
        masks = np.zeros((cfg.n_hikers, n_features), dtype=bool)
        records: list[FitnessRecord] = []

        best_record: FitnessRecord | None = None
        best_mask: Array | None = None
        best_position: Array | None = None
        for index in range(cfg.n_hikers):
            masks[index] = self._mask(population[index])
            record = evaluator.evaluate(masks[index])
            records.append(record)
            personal_fitness[index] = record.fitness
            if best_record is None or record.fitness < best_record.fitness:
                best_record, best_mask, best_position = record, masks[index].copy(), population[index].copy()

        self.history: list[dict[str, float]] = []
        current_fitness = np.array([record.fitness for record in records])
        consensus_memory = np.full(n_features, 0.5, dtype=float)
        for iteration in range(1, cfg.max_iter + 1):
            assert best_position is not None and best_record is not None
            progress = iteration / cfg.max_iter
            sf = cfg.sf_max - progress * (cfg.sf_max - cfg.sf_min)
            inertia = cfg.w_max - progress * (cfg.w_max - cfg.w_min)
            consensus_position, confidence = self._elite_consensus(masks, current_fitness, cfg.elite_fraction)
            current_probability = 1.0 / (1.0 + np.exp(-consensus_position))
            consensus_memory = 0.75 * consensus_memory + 0.25 * current_probability
            memory_confidence = 1.0 - normalized_binary_entropy(consensus_memory)
            memory_target = consensus_memory >= 0.5
            consensus_on = self.variant == "pc_ehoa"

            next_fitness = np.empty(cfg.n_hikers)
            for index in range(cfg.n_hikers):
                r1 = self.rng.random(n_features)
                r2 = self.rng.random(n_features)
                cognitive = cfg.c1 * r1 * (personal_position[index] - population[index])
                social = cfg.c2 * r2 * (best_position - population[index])
                consensus = 0.0
                if consensus_on:
                    r3 = self.rng.random(n_features)
                    consensus = cfg.consensus_strength * progress * r3 * confidence * (consensus_position - population[index])
                velocity[index] = np.clip(inertia * velocity[index] + sf * (cognitive + social) + consensus, -12.0, 12.0)
                population[index] = np.clip(population[index] + velocity[index], lower, upper)
                masks[index] = self._mask(population[index])
                if consensus_on:
                    repair_probability = 0.50 * progress * memory_confidence
                    repair = self.rng.random(n_features) < repair_probability
                    masks[index, repair] = memory_target[repair]
                    if not masks[index].any():
                        masks[index, np.argmax(consensus_memory)] = True
                record = evaluator.evaluate(masks[index])
                next_fitness[index] = record.fitness
                if record.fitness < personal_fitness[index]:
                    personal_fitness[index] = record.fitness
                    personal_position[index] = population[index].copy()
                if record.fitness < best_record.fitness:
                    best_record, best_mask, best_position = record, masks[index].copy(), population[index].copy()
            current_fitness = next_fitness
            self.history.append(
                {
                    "iteration": iteration,
                    "fitness": best_record.fitness,
                    "robust_balanced_accuracy": best_record.robust_balanced_accuracy,
                    "selected_features": best_record.selected_count,
                    "population_diversity": float(np.mean(np.std(population, axis=0))),
                    "mean_consensus_confidence": float(np.mean(memory_confidence)),
                }
            )
            if cfg.verbose:
                print(
                    f"{self.variant} iter={iteration:03d} fitness={best_record.fitness:.5f} "
                    f"robust_ba={best_record.robust_balanced_accuracy:.4f} "
                    f"features={best_record.selected_count}/{n_features}"
                )

        assert best_record is not None and best_mask is not None
        if self.variant == "pc_ehoa":
            archive_mask = consensus_memory >= 0.5
            if not archive_mask.any():
                archive_mask[np.argmax(consensus_memory)] = True
            archive_record = evaluator.evaluate(archive_mask)
            # Stable archive decoding is preferred only inside a narrow
            # near-optimal band, avoiding a large robustness trade-off.
            if archive_record.fitness <= best_record.fitness + 0.003:
                best_record, best_mask = archive_record, archive_mask.copy()
        self.result_ = PCEHOAResult(
            mask=best_mask.astype(np.uint8),
            fitness=best_record.fitness,
            mean_balanced_accuracy=best_record.mean_balanced_accuracy,
            std_balanced_accuracy=best_record.std_balanced_accuracy,
            robust_balanced_accuracy=best_record.robust_balanced_accuracy,
            redundancy=best_record.redundancy,
            evaluations=evaluator.evaluations,
            runtime_seconds=time.perf_counter() - started,
        )
        return self.result_

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)
