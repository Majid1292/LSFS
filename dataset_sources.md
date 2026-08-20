# Dataset Sources

The LSFS experiments use ten public high-dimensional benchmark datasets. The
sources below point to the original/public benchmark distributions used to
identify and obtain these datasets.

> **File-format note.** Most datasets obtained from the scikit-feature
> repository are distributed in MATLAB `.mat` format rather than CSV format.
> The LSFS experiment scripts in this repository expect CSV input files in the
> `DBS/` directory, with feature columns followed by the target label in the
> final column. Therefore, `.mat` datasets must be converted to the CSV
> representation expected by the experiment scripts before running the
> experiments. The converted data should preserve the original feature matrix
> and labels (subject to the label-processing procedure documented in the
> manuscript).

## Datasets

| Dataset | Samples | Features | Original source / download |
|---|---:|---:|---|
| ALLAML | 72 | 7,129 | https://jundongl.github.io/scikit-feature/files/datasets/ALLAML.mat |
| GLIOMA | 50 | 4,434 | https://jundongl.github.io/scikit-feature/files/datasets/GLIOMA.mat |
| Prostate_GE | 102 | 5,966 | https://jundongl.github.io/scikit-feature/files/datasets/Prostate_GE.mat |
| SMK_CAN_187 | 187 | 19,993 | https://jundongl.github.io/scikit-feature/files/datasets/SMK_CAN_187.mat |
| TOX_171 | 171 | 5,748 | https://jundongl.github.io/scikit-feature/files/datasets/TOX_171.mat |
| Colon | 62 | 2,000 | https://jundongl.github.io/scikit-feature/files/datasets/colon.mat |
| Leukemia | 72 | 7,070 | https://jundongl.github.io/scikit-feature/files/datasets/leukemia.mat |
| Pixraw10P | 100 | 10,000 | https://jundongl.github.io/scikit-feature/files/datasets/pixraw10P.mat |
| ARCENE | 200 | 10,000 | https://jundongl.github.io/scikit-feature/files/datasets/arcene.mat |
| DOROTHEA | 1,150 used in the study | 100,000 | https://archive.ics.uci.edu/dataset/169/dorothea |

## Source collections

### scikit-feature / Feature Selection @ ASU

Dataset catalog:

https://jundongl.github.io/scikit-feature/datasets.html

The catalog provides the benchmark versions of ALLAML, GLIOMA,
Prostate_GE, SMK_CAN_187, TOX_171, Colon, Leukemia, Pixraw10P, and ARCENE.
These files are generally provided as MATLAB `.mat` files containing the
feature matrix and labels.

### DOROTHEA — UCI Machine Learning Repository

Dataset page:

https://archive.ics.uci.edu/dataset/169/dorothea

DOROTHEA is distributed by UCI in its original sparse representation rather
than as a conventional dense CSV file. It therefore also requires preparation
before it can be used directly by the CSV-based experiment scripts.

## Preparing the data

The experiment scripts expect files in the following form:

```text
DBS/
├── ALLAML.csv
├── GLIOMA.csv
├── Prostate_GE.csv
├── SMK_CAN_187.csv
├── TOX_171.csv
├── Colon.csv
├── Leukemia.csv
├── Pixraw10P.csv
├── ARCENE.csv
└── DOROTHEA.csv
```

Each CSV should contain one sample per row, the feature values in the first
columns, and the target label in the final column.

Before claiming exact reproduction from the source files, the converted files
should be checked against the dimensions and label-processing protocol reported
in the manuscript, particularly for originally multiclass datasets.
