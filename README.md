# LSFS: Label-Aware Feature Selection via MinHash and LSH

This repository contains the implementation and reproducibility code for
**LSFS (Label-Aware Sketch-Based Feature Selection)**.

## Main files

- `lsfs.py` — standalone LSFS implementation.
- `lsfs_benchmark.py` — main benchmark experiments, including the baseline
  feature-selection methods, cross-validation evaluation, stability, overlap,
  diagnostics, and sensitivity analysis.
- `lsfs_runtime.py` — runtime comparison and detailed LSFS stage-level timing.

## Data

Place the benchmark CSV files in the `DBS/` directory. The experiments use:
ALLAML, GLIOMA, Prostate_GE, SMK_CAN_187, TOX_171, Colon, Leukemia,
Pixraw10P, ARCENE, and DOROTHEA.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Main benchmark

```bash
python lsfs_benchmark.py
```

## Runtime analysis

```bash
python lsfs_runtime.py
```

The runtime script reruns LSFS because stage-level timing must be measured
inside the LSFS pipeline.

## Paper

**LSFS: Label-Aware Feature Selection via MinHash and LSH**

Citation information will be added after publication.
