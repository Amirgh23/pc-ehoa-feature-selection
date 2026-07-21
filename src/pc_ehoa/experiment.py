"""Reproducible benchmark and ablation study for PC-EHOA."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from .algorithm import PCEHOA, PCEHOAConfig
from .data import DATASETS, load_dataset


METHOD_LABELS = {
    "all_features": "All features",
    "mutual_info": "Mutual information",
    "ehoa": "EHOA",
    "robust_ehoa": "Risk-EHOA (ablation)",
    "pc_ehoa": "PC-EHOA (proposed)",
}


def _nonempty(mask: np.ndarray, score: np.ndarray | None = None) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool).copy()
    if not mask.any():
        mask[np.argmax(score) if score is not None else 0] = True
    return mask


def mutual_information_mask(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    imputed = SimpleImputer(strategy="median").fit_transform(X)
    scores = mutual_info_classif(imputed, y, random_state=seed)
    keep = max(1, X.shape[1] // 2)
    indices = np.argsort(scores)[-keep:]
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[indices] = True
    return _nonempty(mask, scores)


def evaluate_holdout(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    mask: np.ndarray,
    seed: int,
) -> dict[str, float]:
    selected = np.flatnonzero(mask)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_p = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_p = scaler.transform(imputer.transform(X_test))
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_p[:, selected], y_train)
    clean_prediction = model.predict(X_test_p[:, selected])
    clean_ba = balanced_accuracy_score(y_test, clean_prediction)
    clean_f1 = f1_score(y_test, clean_prediction, average="macro")

    rng = np.random.default_rng(seed + 91_000)
    corrupted_scores: list[float] = []
    for _ in range(5):
        noisy = X_test_p + rng.normal(0.0, 0.10, size=X_test_p.shape)
        corrupted_scores.append(
            balanced_accuracy_score(y_test, model.predict(noisy[:, selected]))
        )
        missing = X_test_p.copy()
        missing[rng.random(missing.shape) < 0.05] = 0.0
        corrupted_scores.append(
            balanced_accuracy_score(y_test, model.predict(missing[:, selected]))
        )
    return {
        "clean_balanced_accuracy": float(clean_ba),
        "clean_macro_f1": float(clean_f1),
        "perturbed_balanced_accuracy": float(np.mean(corrupted_scores)),
        "perturbed_std": float(np.std(corrupted_scores, ddof=1)),
    }


def pairwise_jaccard(masks: list[np.ndarray]) -> float:
    if len(masks) < 2:
        return 1.0
    values = []
    for left, right in combinations(masks, 2):
        union = np.logical_or(left, right).sum()
        values.append(np.logical_and(left, right).sum() / union if union else 1.0)
    return float(np.mean(values))


def _selector_config(args: argparse.Namespace, seed: int) -> PCEHOAConfig:
    return PCEHOAConfig(
        n_hikers=args.hikers,
        max_iter=args.iterations,
        n_folds=args.folds,
        perturbations=args.perturbations,
        seed=seed,
        verbose=args.verbose,
    )


def run(args: argparse.Namespace) -> pd.DataFrame:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    stored_masks: dict[str, list[int]] = {}
    histories: list[pd.DataFrame] = []
    methods = ["all_features", "mutual_info", "ehoa", "robust_ehoa", "pc_ehoa"]

    for dataset in args.datasets.split(","):
        dataset = dataset.strip()
        if not dataset:
            continue
        X, y, _ = load_dataset(dataset, args.seed)
        for run_index in range(args.runs):
            seed = args.seed + run_index
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=seed, stratify=y
            )
            masks: dict[str, np.ndarray] = {
                "all_features": np.ones(X.shape[1], dtype=bool),
                "mutual_info": mutual_information_mask(X_train, y_train, seed),
            }
            metadata: dict[str, dict[str, float]] = {
                "all_features": {"fitness": np.nan, "runtime_seconds": 0.0, "evaluations": 0},
                "mutual_info": {"fitness": np.nan, "runtime_seconds": 0.0, "evaluations": 1},
            }
            for variant in ("ehoa", "robust_ehoa", "pc_ehoa"):
                selector = PCEHOA(variant, _selector_config(args, seed))
                result = selector.fit(X_train, y_train)
                masks[variant] = result.mask.astype(bool)
                metadata[variant] = {
                    "fitness": result.fitness,
                    "runtime_seconds": result.runtime_seconds,
                    "evaluations": result.evaluations,
                }
                history = selector.history_frame()
                history.insert(0, "run", run_index + 1)
                history.insert(0, "dataset", dataset)
                history.insert(0, "method", variant)
                histories.append(history)

            for method in methods:
                mask = masks[method]
                metrics = evaluate_holdout(X_train, y_train, X_test, y_test, mask, seed)
                rows.append(
                    {
                        "dataset": dataset,
                        "run": run_index + 1,
                        "seed": seed,
                        "method": method,
                        "samples": len(X),
                        "total_features": X.shape[1],
                        "selected_features": int(mask.sum()),
                        "reduction_ratio": float(1.0 - mask.mean()),
                        **metrics,
                        **metadata[method],
                    }
                )
                stored_masks[f"{dataset}/{run_index + 1}/{method}"] = np.flatnonzero(mask).tolist()
            print(f"completed dataset={dataset} run={run_index + 1}/{args.runs}")

    runs = pd.DataFrame(rows)
    runs.to_csv(output / "runs.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(output / "convergence.csv", index=False)
    (output / "selected_masks.json").write_text(
        json.dumps(stored_masks, indent=2), encoding="utf-8"
    )

    summary_rows: list[dict[str, object]] = []
    for (dataset, method), group in runs.groupby(["dataset", "method"], sort=False):
        masks = []
        for run_index in group["run"]:
            selected = stored_masks[f"{dataset}/{int(run_index)}/{method}"]
            mask = np.zeros(int(group["total_features"].iloc[0]), dtype=bool)
            mask[selected] = True
            masks.append(mask)
        summary_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "clean_ba_mean": group["clean_balanced_accuracy"].mean(),
                "clean_ba_std": group["clean_balanced_accuracy"].std(ddof=1),
                "perturbed_ba_mean": group["perturbed_balanced_accuracy"].mean(),
                "perturbed_ba_std": group["perturbed_balanced_accuracy"].std(ddof=1),
                "features_mean": group["selected_features"].mean(),
                "reduction_mean": group["reduction_ratio"].mean(),
                "jaccard_stability": pairwise_jaccard(masks),
                "runtime_mean": group["runtime_seconds"].mean(),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "summary.csv", index=False)
    _write_statistics(runs, output)
    _plot_results(summary, output)
    _write_latex_table(summary, output.parent / "paper" / "generated_results.tex")
    _write_metadata(args, output)
    return summary


def _write_statistics(runs: pd.DataFrame, output: Path) -> None:
    pivot = runs.pivot_table(
        index=["dataset", "run"], columns="method", values="perturbed_balanced_accuracy"
    ).dropna()
    proposed = pivot["pc_ehoa"].to_numpy()
    baseline = pivot["ehoa"].to_numpy()
    try:
        statistic, pvalue = wilcoxon(proposed, baseline, zero_method="zsplit")
    except ValueError:
        statistic, pvalue = 0.0, 1.0
    payload = {
        "test": "paired two-sided Wilcoxon signed-rank",
        "metric": "held-out perturbed balanced accuracy",
        "pairs": int(len(pivot)),
        "pc_ehoa_mean": float(np.mean(proposed)),
        "ehoa_mean": float(np.mean(baseline)),
        "mean_difference": float(np.mean(proposed - baseline)),
        "statistic": float(statistic),
        "p_value": float(pvalue),
        "interpretation": "Exploratory; dataset-seed pairs are not a substitute for an external clinical validation cohort.",
    }
    (output / "statistics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_results(summary: pd.DataFrame, output: Path) -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plot = summary.copy()
    plot["Method"] = plot["method"].map(METHOD_LABELS)
    plot["Dataset"] = plot["dataset"].str.replace("_", " ").str.title()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(data=plot, x="Dataset", y="perturbed_ba_mean", hue="Method", ax=axes[0])
    axes[0].set(ylabel="Perturbed held-out balanced accuracy", xlabel="", ylim=(0.35, 1.0))
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend_.remove()
    sns.barplot(data=plot, x="Dataset", y="jaccard_stability", hue="Method", ax=axes[1])
    axes[1].set(ylabel="Selection stability (mean Jaccard)", xlabel="", ylim=(0.0, 1.05))
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "main_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.5, 5.2))
    sns.scatterplot(
        data=plot,
        x="reduction_mean",
        y="perturbed_ba_mean",
        hue="Method",
        style="Dataset",
        s=110,
        ax=axis,
    )
    axis.set(xlabel="Feature reduction ratio", ylabel="Perturbed balanced accuracy")
    axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "robustness_tradeoff.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_latex_table(summary: pd.DataFrame, target: Path) -> None:
    rows = []
    for _, row in summary.iterrows():
        method = METHOD_LABELS[row["method"]].replace("_", "\\_")
        dataset = str(row["dataset"]).replace("_", "\\_")
        rows.append(
            f"{dataset} & {method} & {row['clean_ba_mean']:.3f} & "
            f"{row['perturbed_ba_mean']:.3f} & {row['features_mean']:.1f} & "
            f"{row['jaccard_stability']:.3f} \\\\"
        )
    table = "\n".join(rows)
    content = f"""% Generated by pc_ehoa.experiment; do not edit by hand.
\\begin{{table*}}[t]
\\centering
\\caption{{Mean held-out results. BA denotes balanced accuracy and stability is the mean pairwise Jaccard index across runs.}}
\\label{{tab:main-results}}
\\small
\\begin{{tabular}}{{llrrrr}}
\\toprule
Dataset & Method & Clean BA & Perturbed BA & Features & Stability \\\\
\\midrule
{table}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""
    target.write_text(content, encoding="utf-8")


def _write_metadata(args: argparse.Namespace, output: Path) -> None:
    payload = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (output / "experiment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "paper"], default="smoke")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hikers", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--perturbations", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> pd.DataFrame:
    args = build_parser().parse_args(argv)
    defaults = {
        "smoke": {"hikers": 6, "iterations": 5, "folds": 3, "runs": 2},
        "paper": {"hikers": 12, "iterations": 15, "folds": 5, "runs": 5},
    }[args.profile]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    started = time.perf_counter()
    summary = run(args)
    print(summary.to_string(index=False))
    print(f"total_runtime_seconds={time.perf_counter() - started:.2f}")
    return summary
