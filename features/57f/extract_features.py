import argparse
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import kurtosis, skew
from skimage import measure

RV, MYO, LV = 1, 2, 3
CROSS = ndi.generate_binary_structure(2, 1)

# The 57 features of merged_features_reduced.csv, in the same order and with the same
# source prefixes: W__ = Wolterink, K__ = Khened, I__ = Isensee.
FEATURE_ORDER = [
    "W__RV_LV_ED", "W__MYO_LV_ED", "W__RV_LV_ES", "W__MYO_LV_ES", "W__EF_LV", "W__EF_RV",
    "W__weight", "W__height",
    "K__ES_MWT_mean_std", "K__ES_MWT_std_std", "K__ED_MWT_mean_std", "K__ED_MWT_std_std",
    "I__ED_LVM_max_thickness", "I__ED_LVM_min_thickness", "I__ED_LVM_std_thickness",
    "I__ED_LVM_mean_thickness", "I__ED_LVM_septum_std_thickness",
    "I__ED_LVM_septum_mean_thickness", "I__ED_RVC_mean_circularity",
    "I__ED_RVC_max_circumference", "I__ED_RVC_mean_circumference",
    "I__ED_LVC_mean_circularity", "I__ED_LVC_max_circumference",
    "I__ED_LVC_mean_circumference", "I__ED_RVC_size_apical", "I__ED_RVC_volume_per_bsa",
    "I__ED_LVM_volume_per_bsa", "I__ED_LVC_volume_per_bsa",
    "I__ES_LVM_max_thickness", "I__ES_LVM_min_thickness", "I__ES_LVM_std_thickness",
    "I__ES_LVM_mean_thickness", "I__ES_LVM_septum_std_thickness",
    "I__ES_LVM_septum_mean_thickness", "I__ES_RVC_mean_circularity",
    "I__ES_RVC_max_circumference", "I__ES_RVC_mean_circumference",
    "I__ES_LVC_mean_circularity", "I__ES_LVC_max_circumference",
    "I__ES_LVC_mean_circumference", "I__ES_RVC_size_apical", "I__ES_RVC_volume_per_bsa",
    "I__ES_LVC_volume_per_bsa",
    "I__dyn_RVC_vol_median", "I__dyn_RVC_vol_kurtosis", "I__dyn_RVC_vol_skewness",
    "I__dyn_RVC_vol_std", "I__dyn_LVM_dyn_EF", "I__dyn_LVM_vol_kurtosis",
    "I__dyn_LVM_vol_skewness", "I__dyn_LVM_vol_std", "I__dyn_LVC_vol_median",
    "I__dyn_LVC_vol_kurtosis", "I__dyn_LVC_vol_skewness", "I__dyn_LVC_vol_std",
    "I__dyn_dt_vmin_LVC_RVC", "I__dyn_dt_vmax_LVC_RVC",
]


# ----------------------------------------------------------------------------- I/O
def read_info(path: Path) -> dict:
    info = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def load_labels(path: Path):
    img = nib.load(str(path))
    data = np.rint(np.asarray(img.dataobj)).astype(np.int16)
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return data, spacing


def find_file(folder: Path, stem: str):
    hits = sorted(folder.glob(stem + ".nii*"))
    return hits[0] if hits else None


def find_seg4d(pdir: Path, pid: str, seg4d_dir):
    cands = [pdir / f"{pid}_4d_gt", pdir / f"{pid}_4d_seg"]
    if seg4d_dir:
        d = Path(seg4d_dir)
        cands += [d / f"{pid}_4d_seg", d / f"{pid}_4d_gt", d / pid]
    for c in cands:
        f = find_file(c.parent, c.name)
        if f is not None:
            return f
    return None


# ----------------------------------------------------------------------------- helpers
def safe_stat(fn, x):
    x = np.asarray(x, dtype=float)
    return float(fn(x)) if x.size else np.nan


def volume_ml(mask, spacing):
    return float(mask.sum()) * float(np.prod(spacing)) / 1000.0


def ratio(a, b):
    return a / b if b and b > 0 else np.nan


def perimeter_mm(mask2d, sx, sy):
    """Sub-pixel contour length of a 2D binary mask, in mm."""
    if not mask2d.any():
        return 0.0
    padded = np.pad(mask2d.astype(float), 1)
    total = 0.0
    for c in measure.find_contours(padded, 0.5):
        d = np.diff(c, axis=0) * np.array([sx, sy])
        total += np.sqrt((d ** 2).sum(axis=1)).sum()
    return total


def apical_slice(seg3d):
    """Index of the most apical slice containing LV (cavity or myocardium)."""
    lv_area = np.isin(seg3d, (LV, MYO)).sum(axis=(0, 1))
    idx = np.nonzero(lv_area)[0]
    if idx.size == 0:
        return None
    n = max(1, idx.size // 3)
    head, tail = lv_area[idx[:n]].mean(), lv_area[idx[-n:]].mean()
    return int(idx[-1]) if tail <= head else int(idx[0])


# ----------------------------------------------------------------------------- features
def shape_features(seg3d, label, spacing):
    sx, sy, _ = spacing
    perims, circs = [], []
    for z in range(seg3d.shape[2]):
        m = seg3d[:, :, z] == label
        if not m.any():
            continue
        p = perimeter_mm(m, sx, sy)
        perims.append(p)
        if p > 0:
            circs.append(4 * np.pi * m.sum() * sx * sy / p ** 2)
    return {
        "max_circumference": safe_stat(np.max, perims),
        "mean_circumference": safe_stat(np.mean, perims),
        "mean_circularity": safe_stat(np.mean, circs),
    }


def thickness_features(seg3d, spacing):
    sx, sy, _ = spacing
    all_t, sept_t, per_slice_std = [], [], []
    for z in range(seg3d.shape[2]):
        s = seg3d[:, :, z]
        lv, myo, rv = s == LV, s == MYO, s == RV
        if not lv.any() or not myo.any():
            continue
        epi = lv | myo
        dist, inds = ndi.distance_transform_edt(epi, sampling=(sx, sy), return_indices=True)
        endo = myo & ndi.binary_dilation(lv, CROSS)
        if not endo.any():
            continue
        t = dist[endo]
        all_t.append(t)
        per_slice_std.append(t.std())
        if rv.any():
            rv_near = ndi.binary_dilation(rv, CROSS, iterations=2)
            septal = rv_near[inds[0][endo], inds[1][endo]]
            if septal.any():
                sept_t.append(t[septal])
    all_t = np.concatenate(all_t) if all_t else np.array([])
    sept_t = np.concatenate(sept_t) if sept_t else np.array([])
    return {
        "LVM_max_thickness": safe_stat(np.max, all_t),
        "LVM_mean_thickness": safe_stat(np.mean, all_t),
        "LVM_min_thickness": safe_stat(np.min, all_t),
        "LVM_std_thickness": safe_stat(np.std, all_t),
        "LVM_septum_mean_thickness": safe_stat(np.mean, sept_t),
        "LVM_septum_std_thickness": safe_stat(np.std, sept_t),
        "MWT_mean_std": safe_stat(np.mean, per_slice_std),
        "MWT_std_std": safe_stat(np.std, per_slice_std),
    }


def phase_features(seg3d, spacing, bsa):
    f = {}
    for name, lab in (("LVC", LV), ("RVC", RV)):
        for k, v in shape_features(seg3d, lab, spacing).items():
            f[f"{name}_{k}"] = v
    vols = {n: volume_ml(seg3d == l, spacing) for n, l in (("LVC", LV), ("LVM", MYO), ("RVC", RV))}
    f["LVC_volume_per_bsa"] = ratio(vols["LVC"], bsa)
    f["RVC_volume_per_bsa"] = ratio(vols["RVC"], bsa)
    f["LVM_volume_per_bsa"] = ratio(vols["LVM"], bsa)
    f.update(thickness_features(seg3d, spacing))
    z = apical_slice(seg3d)
    f["RVC_size_apical"] = (
        float((seg3d[:, :, z] == RV).sum()) * spacing[0] * spacing[1] if z is not None else np.nan
    )
    return f, vols


def curve_stats(v):
    if v.size < 3 or np.allclose(v, v[0]):
        return np.nan, np.nan
    return float(skew(v)), float(kurtosis(v))


def dynamic_features(seg4d, spacing):
    T = seg4d.shape[3]
    vox = float(np.prod(spacing)) / 1000.0
    curves = {
        n: np.array([(seg4d[..., t] == l).sum() for t in range(T)], dtype=float) * vox
        for n, l in (("LVC", LV), ("LVM", MYO), ("RVC", RV))
    }
    f = {}
    for n, v in curves.items():
        sk, ku = curve_stats(v)
        f[f"dyn_{n}_vol_skewness"] = sk
        f[f"dyn_{n}_vol_kurtosis"] = ku
        f[f"dyn_{n}_vol_std"] = float(v.std())
        f[f"dyn_{n}_vol_median"] = float(np.median(v))
    m = curves["LVM"]
    f["dyn_LVM_dyn_EF"] = ratio(m.max() - m.min(), m.max())

    def cyc(a, b):
        d = abs(int(a) - int(b))
        return min(d, T - d)

    f["dyn_dt_vmax_LVC_RVC"] = cyc(np.argmax(curves["LVC"]), np.argmax(curves["RVC"]))
    f["dyn_dt_vmin_LVC_RVC"] = cyc(np.argmin(curves["LVC"]), np.argmin(curves["RVC"]))
    return f


# ----------------------------------------------------------------------------- per patient
def process_patient(pdir: Path, seg4d_dir=None):
    pid = pdir.name
    info = read_info(pdir / "Info.cfg")
    ed, es = int(info["ED"]), int(info["ES"])
    height, weight = float(info["Height"]), float(info["Weight"])
    bsa = np.sqrt(height * weight / 3600.0)

    row = {"pid": int(pid.replace("patient", "")), "group": info.get("Group", "")}
    row["height"], row["weight"] = height, weight

    vols = {}
    for phase, fr in (("ED", ed), ("ES", es)):
        f = find_file(pdir, f"{pid}_frame{fr:02d}_gt")
        if f is None:
            raise FileNotFoundError(f"{pid}: missing ground truth for frame {fr}")
        seg, spacing = load_labels(f)
        feats, vols[phase] = phase_features(seg, spacing, bsa)
        row.update({f"{phase}_{k}": v for k, v in feats.items()})

    row["EF_LV"] = ratio(vols["ED"]["LVC"] - vols["ES"]["LVC"], vols["ED"]["LVC"])
    row["EF_RV"] = ratio(vols["ED"]["RVC"] - vols["ES"]["RVC"], vols["ED"]["RVC"])
    for ph in ("ED", "ES"):
        row[f"MYO_LV_{ph}"] = ratio(vols[ph]["LVM"], vols[ph]["LVC"])
        row[f"RV_LV_{ph}"] = ratio(vols[ph]["RVC"], vols[ph]["LVC"])

    f4d = find_seg4d(pdir, pid, seg4d_dir)
    if f4d is not None:
        seg4d, spacing = load_labels(f4d)
        if seg4d.ndim == 4:
            row.update(dynamic_features(seg4d, spacing))
        else:
            warnings.warn(f"{pid}: {f4d.name} is not 4D, dynamic features skipped")
    return row, f4d is not None


def load_isensee_dyn(path: Path) -> pd.DataFrame:
    """I__dyn_* columns from the reference CSV (Isensee et al. full-cycle segmentations)."""
    dyn_cols = [c for c in FEATURE_ORDER if c.startswith("I__dyn_")]
    ref = pd.read_csv(path)
    missing = [c for c in ["pid"] + dyn_cols if c not in ref.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return ref[["pid"] + dyn_cols].set_index("pid")


def process_split(split_dir: Path, seg4d_dir=None, isensee_dyn=None) -> pd.DataFrame:
    rows, n_dyn = [], 0
    patients = sorted(p for p in split_dir.iterdir() if p.is_dir() and p.name.startswith("patient"))
    for i, pdir in enumerate(patients, 1):
        try:
            row, has_dyn = process_patient(pdir, seg4d_dir)
            rows.append(row)
            n_dyn += has_dyn
        except Exception as e:
            print(f"  ! {pdir.name}: {e}")
        print(f"  {split_dir.name}: {i}/{len(patients)}", end="\r")
    print()
    df = pd.DataFrame(rows)
    out = df[["pid", "group"]].copy()
    for c in FEATURE_ORDER:
        name = c.split("__", 1)[1]
        out[c] = df[name] if name in df.columns else np.nan

    if isensee_dyn is not None:
        found = out["pid"].isin(isensee_dyn.index)
        vals = isensee_dyn.reindex(out["pid"]).to_numpy()
        out[list(isensee_dyn.columns)] = vals
        print(f"  dynamic features: Isensee values used for {found.sum()}/{len(out)} patients")
    elif n_dyn < len(rows):
        print(f"  dynamic features: 4D segmentation found for {n_dyn}/{len(rows)} patients "
              f"(dyn_* are NaN for the rest)")
    return out


def main():
    ap = argparse.ArgumentParser(description="Extract handcrafted features from ACDC masks.")
    ap.add_argument("--root", default=Path(__file__).resolve().parent, type=Path,
                    help="folder containing 'training' and 'testing' (default: script folder)")
    ap.add_argument("--seg4d-dir", default=None,
                    help="optional folder with full-cycle 4D segmentations for dyn_* features")
    args = ap.parse_args()

    # The 14 dyn_* features come from Isensee et al.: merged_features_reduced.csv must sit
    # in the same folder as this script.
    isensee_csv = Path(__file__).resolve().parent / "merged_features_reduced.csv"
    isensee_dyn = None
    if isensee_csv.is_file():
        isensee_dyn = load_isensee_dyn(isensee_csv)
        print(f"Dynamic features taken from {isensee_csv.name}")
    else:
        print(f"! {isensee_csv.name} not found next to the script: dyn_* features will be NaN")

    for split in ("training", "testing"):
        d = args.root / split
        if not d.is_dir():
            print(f"Skipping '{split}': folder not found at {d}")
            continue
        print(f"Processing {split} ...")
        df = process_split(d, args.seg4d_dir, isensee_dyn)
        out = args.root / f"features_{split}.csv"
        df.to_csv(out, index=False)
        print(f"  saved {len(df)} patients -> {out}")


if __name__ == "__main__":
    main()
