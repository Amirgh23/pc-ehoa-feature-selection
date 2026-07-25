# PC-EHOA: Perturbation-Consensus Feature Selection

[![Tests](https://github.com/Amirgh23/pc-ehoa-feature-selection/actions/workflows/tests.yml/badge.svg)](https://github.com/Amirgh23/pc-ehoa-feature-selection/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-green.svg)](paper/LICENSE)

Reference implementation and reproducible research artifacts for **PC-EHOA**, a perturbation-consensus extension of the Enhanced Hiking Optimization Algorithm for stable and robust feature selection.

## Proposed contribution

PC-EHOA adds two coupled mechanisms to binary EHOA:

1. **Perturbation-risk fitness** evaluates each subset across clean, additive-noise, and missing-at-random validation environments. It optimizes a lower-confidence surrogate, `mean balanced accuracy - rho * standard deviation`, together with sparsity and redundancy.
2. **Entropy-gated elite consensus** estimates a Bernoulli selection probability for every feature from the current elite masks. Consensus attracts the continuous search only when elite disagreement is low; uncertain bits remain free to explore.

The repository also includes **Risk-EHOA**, an ablation that uses the new fitness without consensus guidance, so the two contributions can be evaluated separately.

## Important novelty statement

The exact PC-EHOA mechanism and implementation were not found in the related literature reviewed for this project. However, no literature search can guarantee worldwide novelty. Stability selection, perturbation ensembles, and risk-sensitive evaluation have prior art and are cited explicitly in the paper. The claimed contribution is their specific coupling through feature-wise elite entropy inside EHOA, not the invention of those general concepts.

## Repository contents

- `src/pc_ehoa/algorithm.py`: EHOA, Risk-EHOA, and the proposed PC-EHOA.
- `src/pc_ehoa/evaluation.py`: leakage-safe perturbation-risk objective.
- `src/pc_ehoa/experiment.py`: datasets, baselines, ablation, statistics, and figures.
- `tests/`: deterministic unit and integration tests.
- `results/`: exact CSV/JSON artifacts and publication figures.
- `paper/main.tex`: complete English LaTeX manuscript.
- `paper/pc_ehoa_paper.pdf`: compiled and visually verified manuscript.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

## Reproduce the experiments

Fast smoke profile:

```powershell
.venv\Scripts\python run_experiments.py --profile smoke
```

Paper profile:

```powershell
.venv\Scripts\python run_experiments.py --profile paper
```

Run the tests:

```powershell
.venv\Scripts\python -m pytest
```

## Experimental protocol

- Public scikit-learn datasets: Breast Cancer Wisconsin, Wine, and Digits.
- One deterministic high-dimensional synthetic dataset with known informative/redundant structure.
- A 25% untouched stratified hold-out set for final reporting.
- Imputation and scaling fitted on training data only.
- Identical train/test splits and seeds for all compared methods.
- Clean and perturbed held-out balanced accuracy, macro F1, reduction, runtime, and cross-run Jaccard stability.
- Baselines: all features, mutual-information filter, binary EHOA, and Risk-EHOA ablation.

The included study is a reproducible computational experiment, not a clinical validation. Results must not be interpreted as evidence for medical deployment.

## Author

**Amirreza Ghaffarian**<br>
Independent Researcher, Mashhad, Iran<br>
[GitHub profile](https://github.com/Amirgh23)

## Licensing

- Source code: MIT License, Copyright (c) 2026 Amirreza Ghaffarian.
- Manuscript text and original figures: Creative Commons Attribution 4.0 International.
- Third-party datasets and cited works retain their original licenses.

## Citation

See [`CITATION.cff`](CITATION.cff) and the BibTeX entry in the manuscript directory. This repository is a research artifact and has no DOI unless one is later issued by an archive or publisher.

---

## فارسی

این مخزن شامل کد و مستندات پروژهٔ **pc-ehoa-feature-selection** است. برای نصب، اجرا و جزئیات فنی، دستورهای بخش انگلیسی را دنبال کنید.

---

## فارسی — Appendix

این بخش ترجمهٔ فارسی و راهنمای کوتاه این مخزن است. برای نصب، اجرا و جزئیات کامل، ابتدا بخش انگلیسی را بخوانید و دستورهای همان بخش را اجرا کنید.
