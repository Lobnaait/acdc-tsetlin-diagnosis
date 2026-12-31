#!/usr/bin/env python
"""
Diagnosis from automatic segmentation masks (43-feature set, final models of the paper).

The classifiers of the paper are trained and tested on features computed from the expert masks of ACDC.
This script measures how they behave when the features come from automatic masks instead.

1. Features. The 43 static features (8 Wolterink, 4 Khened, 31 Isensee: ED and ES masks, height and
   weight) are computed with features/57f/extract_features.py, the script that produced features/43f:
     - from the expert masks: they must equal features/43f/*.csv (checked below);
     - from automatic masks stored in the ACDC layout
       (<pred-root>/{training,testing}/patientXXX/{Info.cfg, patientXXX_frameYY_gt.nii.gz}).
2. Models. TM, RF and MLP with the selected hyper-parameters, number of epochs and temperature saved in
   results/f43/*/results.json, trained with the 10 seeds of the paper's final runs on
     expert     features, as in the paper; each trained model scores the test features from the expert
                masks and from the automatic masks, so the two test sets differ only in the masks;
     automatic  features, tested on automatic-mask features (no new selection or calibration); the
                automatic masks of the training patients should be out-of-fold predictions.
   Check: trained and tested on expert-mask features, the models must give back the per-seed test
   accuracies of the paper (results/f43/*/runs_metrics.csv). The RF does; the TM and the MLP can differ
   slightly on another platform (e.g. torchtsetlin uses its eager code path when torch.compile finds no
   C++ compiler).

Usage
    python automatic_masks.py --gt-root <ACDC folder> --pred-root <automatic masks folder>
Outputs: --out (default results/automatic_masks): runs.csv, per_patient.csv, feature_differences.csv,
summary.json; --features-out (default features/43f_automatic): the automatic-mask features.
"""
import argparse
import importlib.util
import json
import platform
import sys
import time
import types
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import optuna  # noqa: F401  (imported by acdc_common; not used here: no hyper-parameter search)
except ImportError:
    _stub = types.ModuleType("optuna")
    _stub.logging = types.SimpleNamespace(set_verbosity=lambda *a, **k: None, WARNING=30)
    sys.modules["optuna"] = _stub
import acdc_common as C  # noqa: E402
import acdc_dnn as DNN  # noqa: E402
import acdc_rf as RF  # noqa: E402
import torchtsetlin as tt  # noqa: E402

CLASSES = C.CLASSES
RUN_SEEDS = [C.SEED * 1000 + 1000 + r for r in range(C.N_RUNS)]    # final runs, as in run_protocol / notebook
SETTINGS = [("expert", "expert"), ("expert", "automatic"), ("automatic", "automatic")]  # (training, test features)


# ---- features ----------------------------------------------------------------------------------------
def load_extractor(path):
    spec = importlib.util.spec_from_file_location("extract_features", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.find_seg4d = lambda *a, **k: None      # static features only: no full-cycle segmentation needed
    return mod


def extract(ef, root, split, feats, n_expected):
    df = ef.process_split(Path(root) / split)  # dyn_* features are not computed (not in the 43-feature set)
    if len(df) != n_expected:
        raise RuntimeError(f"{root}/{split}: {len(df)} patients, expected {n_expected}")
    return df[["pid", "group"] + feats].sort_values("pid").reset_index(drop=True)


def matrix(df, feats, medians):
    return df[feats].fillna(medians).to_numpy(np.float64)


# ---- Tsetlin Machine: verbatim from acdc_tm.ipynb (Sections 3 and 8) ---------------------------------
N_STATES = 100
DEVICE = "cpu"


class QuantileThermometer:
    def __init__(self, n_bins):
        self.n_bins = n_bins
        self.thresholds = None

    def fit(self, X):
        qs = np.linspace(0, 1, self.n_bins + 2)[1:-1]
        self.thresholds = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        return self

    def transform(self, X):
        cols = [(X[:, [j]] > thr[None, :]) for j, thr in enumerate(self.thresholds)]
        return np.hstack(cols).astype(np.uint8)


def make_tm(seed, clauses, t, s):
    tt.seed_everything(int(seed))
    return tt.TsetlinMachine(None, len(CLASSES), int(clauses), int(t), float(s), weighted=True,
                             n_states=N_STATES, feedback_mode="sequential").to(DEVICE)


def tm_fit(tm, X, y, epochs):
    X = torch.tensor(np.asarray(X, dtype=bool), device=DEVICE)
    y = torch.tensor(np.asarray(y, dtype=np.int64), device=DEVICE)
    tm.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), device=DEVICE)
        tm.update(X[perm], y[perm])
    return tm


def tm_predict(tm, X):
    tm.eval()
    return tm.predict(np.asarray(X, dtype=bool)).cpu().numpy()


def clause_model(tm, n_literals):
    K = len(CLASSES)
    include = tm.included_mask().view(K, tm.n_clauses, 2 * n_literals).cpu().numpy().astype(np.uint8)
    signed_w = tm._signed_weights().view(K, tm.n_clauses).cpu().numpy().astype(np.int64)
    return include, signed_w


def clause_fires(include, Xb):
    L = np.hstack([Xb, 1 - Xb]).astype(np.int32)
    out = np.zeros((Xb.shape[0], len(CLASSES), include.shape[1]), dtype=bool)
    for c in range(len(CLASSES)):
        violated = (1 - L) @ include[c].T.astype(np.int32)
        out[:, c, :] = (violated == 0) & (include[c].sum(axis=1) > 0)[None, :]
    return out


def class_sums(model, Xb, t):
    include, signed_w = model
    F = clause_fires(include, Xb)
    return np.clip((F * signed_w[None]).sum(axis=2), -t, t).astype(float)


# ---- the three models: returns, per seed, (predictions, scores) for every evaluation set --------------
def run_tm(res, Xtr, ytr, Xevs):
    s = res["selection"]
    torch.use_deterministic_algorithms(True, warn_only=True)
    enc = QuantileThermometer(s["best_n_bins"]).fit(Xtr)
    Xtr_b, Xev_b = enc.transform(Xtr), [enc.transform(X) for X in Xevs]
    out = []
    for seed in RUN_SEEDS:
        tm = tm_fit(make_tm(seed, s["best_clauses"], s["best_T"], s["best_s"]), Xtr_b, ytr, s["best_epoch"])
        cm = clause_model(tm, Xtr_b.shape[1])
        out.append([(tm_predict(tm, Xb), class_sums(cm, Xb, s["best_T"])) for Xb in Xev_b])
    return out


def run_rf(res, Xtr, ytr, Xevs):
    p = res["selection"]["best_params"]
    out = []
    for seed in RUN_SEEDS:
        rf = RF.make_rf(p, seed, -1).fit(Xtr, ytr)
        sets = []
        for X in Xevs:
            proba = np.zeros((len(X), len(CLASSES)))
            proba[:, rf.classes_] = rf.predict_proba(X)
            z = np.log(proba + RF.EPS)
            sets.append((z.argmax(1), z))
        out.append(sets)
    return out


def run_mlp(res, Xtr, ytr, Xevs):
    p = res["selection"]["best_params"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = []
    for seed in RUN_SEEDS:
        Xtr_t, *Xev_t = DNN.standardise(Xtr, *Xevs)    # statistics of the training set only
        model, opt = DNN.make_model(Xtr.shape[1], p, seed)
        for _ in range(p["epochs"]):
            DNN.train_epoch(model, opt, Xtr_t, torch.tensor(ytr), p["batch_size"])
        sets = []
        for X in Xev_t:
            z = DNN.logits_of(model, X)
            sets.append((z.argmax(1), z))
        out.append(sets)
    return out


MODELS = [("tm", "Tsetlin Machine", run_tm), ("rf", "Random forest", run_rf), ("dnn", "MLP", run_mlp)]


def sd(x):
    return C.sd(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gt-root", required=True, help="ACDC folder with training/ and testing/ (expert masks)")
    ap.add_argument("--pred-root", required=True, help="automatic masks in the ACDC layout")
    ap.add_argument("--features", default=str(HERE / "features"))
    ap.add_argument("--results", default=str(HERE / "results" / "f43"))
    ap.add_argument("--out", default=str(HERE / "results" / "automatic_masks"))
    ap.add_argument("--features-out", default=str(HERE / "features" / "43f_automatic"))
    args = ap.parse_args()
    out, fout = Path(args.out), Path(args.features_out)
    out.mkdir(parents=True, exist_ok=True)
    fout.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. features
    ref = {s: pd.read_csv(Path(args.features) / "43f" / f"features_{s}.csv").sort_values("pid")
           .reset_index(drop=True) for s in ("training", "testing")}
    feats = [c for c in ref["training"].columns if c not in ("pid", "group")]
    ef = load_extractor(Path(args.features) / "57f" / "extract_features.py")
    expert, auto, check = {}, {}, {}
    for s in ("training", "testing"):
        expert[s] = extract(ef, args.gt_root, s, feats, len(ref[s]))
        same = expert[s].pid.equals(ref[s].pid) and expert[s].group.equals(ref[s].group)
        diff = float(np.nanmax(np.abs(expert[s][feats].to_numpy() - ref[s][feats].to_numpy())))
        check[s] = {"same_patients_and_groups": bool(same), "max_abs_difference": diff}
        print(f"expert-mask features, {s}: same patients/groups {same}; max |difference| to features/43f {diff:.2e}")
        auto[s] = extract(ef, args.pred_root, s, feats, len(ref[s]))
        if not (auto[s].pid.equals(ref[s].pid) and auto[s].group.equals(ref[s].group)):
            raise RuntimeError(f"automatic masks, {s}: patients or groups differ from the expert set")
        auto[s].to_csv(fout / f"features_{s}.csv", index=False)
    n_nan = {s: int(auto[s][feats].isna().sum().sum()) for s in auto}
    print(f"automatic-mask features saved to {fout} (missing values: {n_nan}) [{time.time() - t0:.0f}s]")

    # feature differences on the test set (automatic - expert), in units of the expert training SD
    d = auto["testing"][feats].to_numpy() - ref["testing"][feats].to_numpy()
    sd_tr = ref["training"][feats].std(ddof=1).to_numpy()
    pd.DataFrame({"feature": feats, "mean_difference": np.nanmean(d, 0), "mean_abs_difference": np.nanmean(np.abs(d), 0),
                  "mean_abs_difference_in_training_sd": np.nanmean(np.abs(d), 0) / sd_tr}
                 ).to_csv(out / "feature_differences.csv", index=False)

    # 2. models
    y_tr = ref["training"].group.map(CLASSES.index).to_numpy(np.int64)
    y_te = ref["testing"].group.map(CLASSES.index).to_numpy(np.int64)
    med_e, med_a = ref["training"][feats].median(), auto["training"][feats].median()
    Xtr_e, Xte_e = matrix(ref["training"], feats, med_e), matrix(ref["testing"], feats, med_e)
    Xte_ae = matrix(auto["testing"], feats, med_e)                         # automatic test, expert-training medians
    Xtr_a, Xte_a = matrix(auto["training"], feats, med_a), matrix(auto["testing"], feats, med_a)

    rows, per_patient, summary = [], {"patient": ref["testing"].pid, "true": ref["testing"].group}, {}
    for key, name, run in MODELS:
        res = json.load(open(Path(args.results) / key / "results.json"))
        tau = res["calibration"]["temperature"]
        t1 = time.time()
        on_expert = run(res, Xtr_e, y_tr, [Xte_e, Xte_ae])
        on_auto = run(res, Xtr_a, y_tr, [Xte_a])
        preds = {("expert", "expert"): [r[0] for r in on_expert],
                 ("expert", "automatic"): [r[1] for r in on_expert],
                 ("automatic", "automatic"): [r[0] for r in on_auto]}
        for (tr, te), lst in preds.items():
            for i, (pred, z) in enumerate(lst):
                rows.append({"model": name, "training_features": tr, "test_features": te, "run": i + 1,
                             "seed": RUN_SEEDS[i], "accuracy": accuracy_score(y_te, pred),
                             "macro_f1": f1_score(y_te, pred, average="macro"),
                             "ece": C.ece_score(C.softmax(z / tau), y_te)})
            per_patient[f"{key}_train_{tr}_test_{te}_error_rate"] = np.mean([p != y_te for p, _ in lst], axis=0)
        R = pd.DataFrame([r for r in rows if r["model"] == name])
        paper = pd.read_csv(Path(args.results) / key / "runs_metrics.csv")
        mine = R[(R.training_features == "expert") & (R.test_features == "expert")].accuracy.to_numpy()
        reproduced = bool(np.allclose(mine, paper.accuracy.to_numpy()))
        agree = [np.mean(a[0] == b[0]) for a, b in zip(preds[("expert", "expert")], preds[("expert", "automatic")])]
        summary[name] = {
            "paper_test_accuracy": {"mean": float(paper.accuracy.mean()), "std": sd(paper.accuracy)},
            "reproduced_per_seed_accuracies": reproduced,
            **{f"train_{tr}_test_{te}": {m: {"mean": float(R[(R.training_features == tr) & (R.test_features == te)][m].mean()),
                                             "std": sd(R[(R.training_features == tr) & (R.test_features == te)][m])}
                                         for m in ("accuracy", "macro_f1", "ece")}
               for tr, te in SETTINGS},
            "same_prediction_expert_vs_automatic_test": {"mean": float(np.mean(agree)), "min": float(np.min(agree))},
            "temperature": tau,
        }
        s = summary[name]
        acc = {(tr, te): s[f"train_{tr}_test_{te}"]["accuracy"] for tr, te in SETTINGS}
        print(f"[{name}] paper {s['paper_test_accuracy']['mean']:.3f} | reproduced per seed: {reproduced} | "
              + " | ".join(f"train {tr}, test {te} {a['mean']:.3f} ± {a['std']:.3f}" for (tr, te), a in acc.items())
              + f" | same prediction {np.mean(agree):.3f} [{time.time() - t1:.0f}s]")

    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(per_patient).to_csv(out / "per_patient.csv", index=False)
    json.dump({"settings": {"training_features": {"expert": "trained on expert-mask features (as in the paper)",
                                                  "automatic": "trained on automatic-mask features"},
                            "seeds": RUN_SEEDS, "hyper_parameters_and_temperature": str(Path(args.results).name)},
               "feature_check_expert_masks": check, "automatic_missing_values": n_nan, "models": summary,
               "versions": {**{p: version(p) for p in ("torchtsetlin", "torch", "scikit-learn", "numpy", "pandas",
                                                       "scipy", "scikit-image", "nibabel")},
                            "python": platform.python_version(), "platform": platform.platform()},
               "time_s": time.time() - t0},
              open(out / "summary.json", "w"), indent=1)
    print(f"written: {out} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
