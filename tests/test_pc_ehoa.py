import numpy as np
from sklearn.datasets import make_classification

from pc_ehoa.algorithm import PCEHOA, PCEHOAConfig, normalized_binary_entropy
from pc_ehoa.evaluation import SubsetEvaluator, prepare_folds


def test_entropy_is_zero_at_consensus_and_one_at_disagreement():
    entropy = normalized_binary_entropy(np.array([1e-12, 0.5, 1.0 - 1e-12]))
    assert entropy[0] < 1e-6
    assert np.isclose(entropy[1], 1.0)
    assert entropy[2] < 1e-6


def test_perturbation_evaluator_is_deterministic():
    X, y = make_classification(n_samples=80, n_features=10, random_state=3)
    folds, correlation = prepare_folds(
        X, y, n_folds=3, seed=7, perturbations=1, noise_scale=0.1, missing_rate=0.05
    )
    evaluator = SubsetEvaluator(folds, correlation)
    mask = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    assert evaluator.evaluate(mask) == evaluator.evaluate(mask)
    assert evaluator.evaluations == 1


def test_pc_ehoa_returns_a_valid_nonempty_mask():
    X, y = make_classification(n_samples=90, n_features=12, n_informative=4, random_state=4)
    selector = PCEHOA(
        "pc_ehoa",
        PCEHOAConfig(n_hikers=4, max_iter=2, n_folds=2, perturbations=1, seed=11),
    )
    result = selector.fit(X, y)
    assert result.mask.shape == (12,)
    assert result.mask.sum() > 0
    assert 0.0 <= result.robust_balanced_accuracy <= 1.0
    assert len(selector.history_frame()) == 2


def test_all_variants_are_runnable():
    X, y = make_classification(n_samples=70, n_features=8, n_informative=3, random_state=9)
    config = PCEHOAConfig(n_hikers=4, max_iter=1, n_folds=2, seed=5)
    for variant in ("ehoa", "robust_ehoa", "pc_ehoa"):
        result = PCEHOA(variant, config).fit(X, y)
        assert np.isfinite(result.fitness)
