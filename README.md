# LSFS: Label-Aware Feature Selection via MinHash and Locality-Sensitive Hashing

This repository provides the Python implementation and evaluation scripts for **LSFS**, a supervised feature-selection framework for high-dimensional binary classification. LSFS uses label-aware MinHash or weighted MinHash signatures, locality-sensitive hashing (LSH) for candidate retrieval, mutual-information-based relevance refinement, and correlation-based redundancy filtering.

## Repository contents

| File or folder | Purpose |
| --- | --- |
| `lsfs.py` | LSFS feature-selection implementation and CSV data loader. |
| `run_lsfs_only.py` | LSFS evaluation with five-fold stratified cross-validation, plus optional parameter sensitivity analysis. |
| `lsfs_benchmark.py` | Cross-validated comparison of LSFS with other feature-selection methods. Imports the LSFS implementation from `lsfs.py`. |
| `lsfs_runtime.py` | Runtime experiments and stage-level timing. See the note below on experimental consistency. |
| `DBS/` | Benchmark CSV datasets. |
| `dataset_sources.md` | Dataset provenance and sources. |
| `requirements.txt` | Python dependencies. |

## Data format

Input datasets are CSV files with a header row, numeric feature columns, and the class label in the **last column**. The loader removes rows with missing or nonnumeric values and converts labels to binary values when needed. See `dataset_sources.md` for dataset information.

The benchmark datasets are ALLAML, GLIOMA, Prostate_GE, SMK_CAN_187, TOX_171, Colon, Leukemia, Pixraw10P, ARCENE, and DOROTHEA. Place the corresponding CSV files under `DBS/`.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

The main LSFS workflow requires NumPy, pandas, scikit-learn, and datasketch. The full comparison additionally uses `mrmr-selection` and `skrebate`; `pyHSICLasso` is optional for HSIC Lasso and may require platform-specific installation.

## LSFS evaluation

Run the default LSFS experiment over the CSV datasets in `DBS/`:

```bash
python run_lsfs_only.py --data DBS --output results_lsfs
```

To run the one-factor-at-a-time parameter sensitivity grid:

```bash
python run_lsfs_only.py --data DBS --output results_sensitivity --sensitivity
```

To evaluate selected datasets only:

```bash
python run_lsfs_only.py --data DBS --datasets Colon Leukemia
```

The LSFS-only script writes fold-level performance, dataset-level summaries, diagnostics, selected feature indices, and the parameter configurations used. Sensitivity results are summarized in `table15_sensitivity_summary.csv`.

## Comparison with other feature-selection methods

```bash
python lsfs_benchmark.py --data DBS --output results_benchmark
```

The comparison includes LSFS, mutual information (MI), random-forest feature importance (RF-Imp), ANOVA, mRMR, ReliefF, recursive feature elimination (RFE), L1-regularized logistic regression, L1-regularized linear SVC, and HSIC Lasso (if available). Each method is evaluated with logistic regression, random forest, and SVM classifiers. Feature selection is performed on training folds only.

To run a smaller subset of methods:

```bash
python lsfs_benchmark.py --data DBS --methods LSFS MI RF-Imp ANOVA
```

The comparison writes `performance_by_fold.csv`, `performance_by_dataset.csv`, `lsfs_diagnostics_by_fold.csv`, and `selected_features_by_fold.csv`. Unavailable optional baselines are reported as warnings; inspect the output to ensure the intended methods and folds completed.

## Default LSFS configuration

- MinHash signature length: `k = 100`
- LSH bands and rows: `(b, r) = (25, 4)`
- Candidate target: `min_candidates = 10`
- Hybrid ranking weight: `alpha = 0.35`
- Correlation threshold: `corr_thresh = 0.90`
- Feature budget: `k_final = 50`
- Five-fold stratified cross-validation, with random seed 42

LSFS selects features within each training fold. Candidate retrieval and subsequent feature-budget completion are distinct operations; diagnostics report the candidate pool and the final selected feature count separately.

## Runtime analysis

`lsfs_runtime.py` provides additional timing experiments. Because runtime comparisons depend on the precise selector implementation and machine environment, verify that its LSFS calls use the same configuration and implementation as `lsfs.py` before interpreting its output alongside the other experiments.

## Reproducibility notes

Run experiments from the repository root. The scripts produce new experimental results; numerical values can vary with dependency versions, available datasets, and runtime environment. The output CSV files should be checked against the results reported in the manuscript rather than assumed to match automatically.

## Citation

Citation details will be provided upon publication.
