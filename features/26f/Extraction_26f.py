import os
import argparse

import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

CLASSES = ["DCM", "HCM", "MINF", "NOR", "RV"]
MYO_DENSITY = 1.05  # g/mL


def read_info(path):
    info = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    return info


def wall_thickness(myo_mask, spacing_xy):
    """Spessore miocardico per slice (mm): 2 x distanza dal bordo sullo scheletro."""
    per_slice_mean, per_slice_max = [], []
    for z in range(myo_mask.shape[2]):
        sl = myo_mask[:, :, z]
        if sl.sum() < 10:
            continue
        dt = distance_transform_edt(sl, sampling=spacing_xy)
        skel = skeletonize(sl)
        if skel.sum() == 0:
            continue
        t = 2.0 * dt[skel]
        per_slice_mean.append(t.mean())
        per_slice_max.append(t.max())
    if not per_slice_mean:
        return 0.0, 0.0, 0.0
    return float(np.max(per_slice_max)), float(np.mean(per_slice_mean)), float(np.std(per_slice_mean))


def frame_measures(gt_path):
    img = nib.load(gt_path)
    mask = np.asarray(img.dataobj).astype(np.uint8)
    sp = img.header.get_zooms()[:3]
    voxel_ml = float(np.prod(sp)) / 1000.0
    myo = mask == 2
    tmax, tmean, tstd = wall_thickness(myo, sp[:2])
    return {
        "RV": (mask == 1).sum() * voxel_ml,
        "MYO": myo.sum() * voxel_ml,
        "LV": (mask == 3).sum() * voxel_ml,
        "T_max": tmax, "T_mean": tmean, "T_std": tstd,
    }


def patient_features(pdir):
    pid = os.path.basename(pdir)
    info = read_info(os.path.join(pdir, "Info.cfg"))
    ed = frame_measures(os.path.join(pdir, f"{pid}_frame{int(info['ED']):02d}_gt.nii.gz"))
    es = frame_measures(os.path.join(pdir, f"{pid}_frame{int(info['ES']):02d}_gt.nii.gz"))
    h, w = float(info["Height"]), float(info["Weight"])
    bsa = np.sqrt(h * w / 3600.0)  # Mosteller, m^2
    eps = 1e-6

    feats = {
        "LV_EDV": ed["LV"], "LV_ESV": es["LV"],
        "LV_EF": (ed["LV"] - es["LV"]) / (ed["LV"] + eps),
        "RV_EDV": ed["RV"], "RV_ESV": es["RV"],
        "RV_EF": (ed["RV"] - es["RV"]) / (ed["RV"] + eps),
        "MYO_mass_ED": ed["MYO"] * MYO_DENSITY, "MYO_vol_ES": es["MYO"],
        "LV_EDV_idx": ed["LV"] / bsa, "LV_ESV_idx": es["LV"] / bsa,
        "RV_EDV_idx": ed["RV"] / bsa, "RV_ESV_idx": es["RV"] / bsa,
        "MYO_mass_idx": ed["MYO"] * MYO_DENSITY / bsa,
        "RV_LV_EDV_ratio": ed["RV"] / (ed["LV"] + eps),
        "RV_LV_ESV_ratio": es["RV"] / (es["LV"] + eps),
        "MYO_LV_ED_ratio": ed["MYO"] / (ed["LV"] + eps),
        "MYO_LV_ES_ratio": es["MYO"] / (es["LV"] + eps),
        "Thick_max_ED": ed["T_max"], "Thick_mean_ED": ed["T_mean"], "Thick_std_ED": ed["T_std"],
        "Thick_max_ES": es["T_max"], "Thick_mean_ES": es["T_mean"], "Thick_std_ES": es["T_std"],
        "Height": h, "Weight": w, "BSA": bsa,
    }
    return feats, CLASSES.index(info["Group"])


def load_split(split_dir):
    pdirs = sorted(d for d in (os.path.join(split_dir, x) for x in os.listdir(split_dir))
                   if os.path.isdir(d) and os.path.basename(d).startswith("patient"))
    rows, ys, ids = [], [], []
    for d in pdirs:
        f, y = patient_features(d)
        rows.append(f); ys.append(y); ids.append(os.path.basename(d))
    names = list(rows[0].keys())
    X = np.array([[r[n] for n in names] for r in rows], dtype=np.float64)
    return X, np.array(ys, dtype=np.uint32), ids, names


def save_csv(path, X, y, ids, names):
    with open(path, "w") as f:
        f.write("patient,label," + ",".join(names) + "\n")
        for pid, lab, row in zip(ids, y, X):
            f.write(f"{pid},{CLASSES[lab]}," + ",".join(f"{v:.4f}" for v in row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help="Cartella che contiene 'training' e 'testing'")
    ap.add_argument("--out", default="tm_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("Extracting features...")
    X_train, y_train, train_ids, names = load_split(os.path.join(args.data_root, "training"))
    X_test, y_test, test_ids, _ = load_split(os.path.join(args.data_root, "testing"))
    print(f"Train: {len(train_ids)} patients | Test: {len(test_ids)} patients | {len(names)} features")

    save_csv(os.path.join(args.out, "features_train.csv"), X_train, y_train, train_ids, names)
    save_csv(os.path.join(args.out, "features_test.csv"), X_test, y_test, test_ids, names)
    print(f"Saved features_train.csv and features_test.csv to ./{args.out}/")


if __name__ == "__main__":
    main()