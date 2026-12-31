# Interpretable cardiac disease diagnosis from cine MRI with Tsetlin Machines

Code, features, configurations and per-patient results for the paper

> L. Ait Tghjdin, C. Corsi, P. Halvorsen, M. Maleckar, V. Thambawita, *Intrinsically Interpretable
> Cardiac Disease Diagnosis from Cine MRI Using Tsetlin Machines* (manuscript, 2026).

A Tsetlin Machine (TM), a random forest (RF) and a multilayer perceptron (MLP, "DNN" in the paper)
classify the five diagnostic groups of the ACDC dataset (DCM, HCM, MINF, NOR, RV) from features computed
on the end-diastolic and end-systolic segmentations. All models share the split (patients 001–100 for
training, 101–150 for testing), the Optuna search, nested cross-validation, temperature scaling, ten
training seeds and the paired tests.

## Main results (test set, mean ± SD over 10 seeds)

| Features | TM | RF | MLP |
|---|---|---|---|
| 26 | 0.854 ± 0.019 | 0.904 ± 0.013 | 0.864 ± 0.036 |
| 43 | 0.946 ± 0.025 | 0.920 ± 0.000 | 0.890 ± 0.024 |
| 57 | 0.930 ± 0.022 | 0.918 ± 0.006 | 0.866 ± 0.035 |

Full tables (macro-F1, ECE, Brier score, NLL, bootstrap CIs, paired tests): `results/comparison/`.

## Automatic segmentation masks (43 features)

The features of the paper come from the expert masks. `automatic_masks.py` recomputes the 43 features
from the masks of a 2D U-Net (companion repository [`acdc-unet-dimensionality`](https://github.com/Lobnaait/acdc-unet-dimensionality),
`acdc_segment.py`:
out-of-fold predictions for patients 001–100, ensemble of the five fold models for 101–150; mean Dice
0.919 on the test patients and 0.901 out of fold) and runs the final models with the hyper-parameters,
temperatures and ten seeds of the paper.

| Trained on | Tested on | TM | RF | MLP |
|---|---|---|---|---|
| expert-mask features | expert-mask features | 0.942 ± 0.026 | 0.920 ± 0.000 | 0.890 ± 0.022 |
| expert-mask features | automatic-mask features | 0.950 ± 0.019 | 0.914 ± 0.010 | 0.868 ± 0.034 |
| automatic-mask features | automatic-mask features | 0.938 ± 0.018 | 0.920 ± 0.000 | 0.912 ± 0.036 |

Test accuracy, mean ± SD over the 10 seeds. The models of the second row are those of the first, so only
the test features change: 96.4% (TM), 95.4% (RF) and 92.4% (MLP) of their predictions stay the same. The
ECE stays between 0.042 and 0.079 in every setting (`results/automatic_masks/summary.json`).

Checks: the features recomputed from the expert masks equal `features/43f` (maximum difference 5e-13),
and the RF gives back the per-seed accuracies of the paper exactly. The TM and the MLP differ from the
paper by one test patient on two seeds each (TM mean 0.942 instead of 0.946; MLP mean unchanged). This
run used Windows 11, Python 3.14.7 and torch 2.14.0 (paper: Python 3.13, torch 2.15.0), and
`torch.compile` found no C++ compiler, so `torchtsetlin` used its eager code path.

```bash
python automatic_masks.py --gt-root <ACDC> --pred-root <automatic masks in the ACDC layout>
```

## Contents

| Path | What it is |
|---|---|
| `features/26f/` | 26 standard indices (`Extraction_26f.py`) and the feature tables used in the paper |
| `features/57f/` | 57 features (`extract_features.py`); the 14 dynamic ones are taken from `merged_features_reduced.csv` (full-cycle segmentations of Isensee et al.) |
| `features/43f/` | the 43 static features (the first 43 of the 57-feature set) |
| `features/43f_automatic/` | the 43 features computed from the automatic masks of the 2D U-Net |
| `features/acdc_feature_formulas.xlsx` | definition of every feature |
| `acdc_tm.ipynb` | Tsetlin Machine (`torchtsetlin` 0.6.1): selection, nested CV, calibration, 10 seeds, rules and explanations |
| `acdc_common.py` | protocol shared by the RF and the MLP (same steps as the notebook) |
| `acdc_rf.py`, `acdc_dnn.py`, `dnn_shap.py` | RF and MLP, SHAP explanations |
| `compare_models.py` | summary tables and paired tests (`results/comparison/`) |
| `make_figures.py` | confusion-matrix and importance figures (`figures/`) |
| `automatic_masks.py` | the final 43-feature models evaluated on features from automatic segmentation masks |
| `results/f26`, `f43`, `f57` | per model: `results.json`, per-seed metrics, test predictions, Optuna trials, nested CV; TM clauses and rules |
| `results/automatic_masks/` | per-seed metrics, per-patient error rates, feature differences (automatic − expert) and summary |
| `logs_*.txt` | logs of the RF and MLP runs |

## Data

ACDC is not redistributed here. Download it from the organisers
(<https://www.creatis.insa-lyon.fr/Challenge/acdc/>) and cite O. Bernard et al., IEEE Trans. Med.
Imaging 37(11):2514–2525, 2018. The feature tables in `features/` are derived from the ACDC reference
masks (in `features/43f_automatic/`, from automatic masks of the ACDC images) and patient information.

## Reproducing the paper

```bash
# features from an ACDC folder with training/ and testing/
python features/26f/Extraction_26f.py --data_root <ACDC> --out features/26f
python features/57f/extract_features.py --root <ACDC>     # writes features_training.csv / features_testing.csv into <ACDC>

# models (43 features shown; same for 26 and 57)
python acdc_rf.py  --train features/43f/features_training.csv --test features/43f/features_testing.csv --out results/f43/rf
python acdc_dnn.py --train features/43f/features_training.csv --test features/43f/features_testing.csv --out results/f43/dnn
python dnn_shap.py features/43f/features_training.csv features/43f/features_testing.csv results/f43/dnn
# TM: run acdc_tm.ipynb with ACDC_TM_DATA=features/43f, ACDC_TRAIN_CSV=features_training.csv,
#     ACDC_TEST_CSV=features_testing.csv and ACDC_OUT=<results folder>

# tables and figures
python compare_models.py --sets f26=results/f26 f43=results/f43 f57=results/f57 --out results/comparison
python make_figures.py
```

The results were computed with Python 3.13 on a CPU, with the package versions in `requirements.txt`.

## License

Code: MIT (see `LICENSE`). The ACDC data and the tables derived from them remain subject to the terms
of the ACDC organisers.
