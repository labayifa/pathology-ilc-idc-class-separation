"""Reader-stratified CPTAC metrics.

CPTAC-BRCA slides were decoded by two readers in the original pipeline:
OpenSlide's DICOM backend for baseline-JPEG slides, and the custom
`dicom_tiled_slide.DicomTiledSlide` reader for JPEG-2000 / YBR_FULL_422
slides that OpenSlide could not decode (cohort/cptac_reader.csv, derived
from each slide's DICOM TransferSyntaxUID). The diversity-aware re-extraction
(results_diversity/) ran a later `open_slide_any()` that sends *every* DICOM
slide through the custom reader, so for the OpenSlide subset that comparison
changes the reader as well as the tile selection.

Reader is confounded with class (custom: 53 IDC / 3 ILC; OpenSlide: 41 IDC /
9 ILC), so subset AUROC is reported for completeness but is not interpretable
for the custom subset. The informative per-reader quantities are the
class-conditional ones: Brier and mean P(IDC) among IDC patients, and IDC
conformal coverage.

Operates only on saved prediction CSVs (no GPU, no checkpoints). All
randomness (the AUROC bootstrap) is seeded with RNG_SEED.

Usage:
    python cptac_reader_stratified.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from cptac_uncertainty_eval import (
    MODELS, bayes_adjust, clopper_pearson, conformal_calibrate, conformal_predict_sets, ece, load_preds,
)

RNG_SEED = 0
N_BOOT = 2000
ALPHA = 0.10
PI_TRAIN = 0.5
PI_TEST = 94 / 106

PIPELINES = {
    # name: (TCGA OOF dir, TCGA suffix, CPTAC dir)
    "original": ("../results_expanded/predictions", "_expanded", "../results_cptac/predictions_n106"),
    "diversity": ("../results_diversity/predictions", "_diversity", "../results_diversity/cptac_predictions"),
}


def load_reader(path: Path) -> dict[str, str]:
    with open(path) as f:
        return {r["patient_id"]: r["original_reader"] for r in csv.DictReader(f)}


def boot_auroc_ci(y, p, rng):
    vals = []
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def subset_metrics(y, p, ilc_in, idc_in, rng):
    out = {"n": int(len(y)), "n_ilc": int((y == 0).sum()), "n_idc": int((y == 1).sum())}
    two_class = out["n_ilc"] > 0 and out["n_idc"] > 0
    out["auroc"] = float(roc_auc_score(y, p)) if two_class else float("nan")
    out["auroc_lo"], out["auroc_hi"] = boot_auroc_ci(y, p, rng) if two_class else (float("nan"),) * 2
    out["brier_raw"] = float(brier_score_loss(y, p))
    out["brier_prior_odds"] = float(brier_score_loss(y, bayes_adjust(p, PI_TRAIN, PI_TEST)))
    out["ece_raw"] = float(ece(y, p))
    idc, ilc = y == 1, y == 0
    out["brier_raw_idc_only"] = float(np.mean((1 - p[idc]) ** 2)) if idc.any() else float("nan")
    out["brier_raw_ilc_only"] = float(np.mean(p[ilc] ** 2)) if ilc.any() else float("nan")
    out["mean_p_idc_among_idc"] = float(p[idc].mean()) if idc.any() else float("nan")
    k = int(idc_in[idc].sum())
    out["idc_coverage"] = k / idc.sum() if idc.any() else float("nan")
    out["idc_coverage_lo"], out["idc_coverage_hi"] = clopper_pearson(k, int(idc.sum()))
    k = int(ilc_in[ilc].sum())
    out["ilc_coverage"] = k / ilc.sum() if ilc.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader-csv", default="../cohort/cptac_reader.csv")
    ap.add_argument("--out-csv", default="../results_cptac/uncertainty/reader_stratified.csv")
    args = ap.parse_args()

    reader = load_reader(Path(args.reader_csv))
    rows = []
    for pipe, (tcga_dir, suffix, cptac_dir) in PIPELINES.items():
        for key, label in MODELS:
            _, y_t, p_t = load_preds(Path(tcga_dir) / f"{key}{suffix}.csv")
            ids, y, p = load_preds(Path(cptac_dir) / f"{key}_cptac_external.csv")
            q = conformal_calibrate(y_t, p_t, ALPHA)
            ilc_in, idc_in = conformal_predict_sets(p, q)
            r = np.array([reader[i] for i in ids])
            for subset in ("all", "openslide", "custom"):
                m = np.ones(len(y), bool) if subset == "all" else (r == subset)
                rng = np.random.default_rng(RNG_SEED)
                met = subset_metrics(y[m], p[m], ilc_in[m], idc_in[m], rng)
                rows.append({"pipeline": pipe, "model": label, "reader_subset": subset, **met})

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"wrote {out} ({len(rows)} rows)")

    fmt = "{:9s} {:22s} {:9s} n={:3d} ILC={:2d}  AUROC={:6.3f}  Brier={:.3f}  Brier|IDC={:.3f}  meanP|IDC={:.3f}  IDCcov={:.3f}"
    for row in rows:
        print(fmt.format(row["pipeline"], row["model"], row["reader_subset"], row["n"], row["n_ilc"], row["auroc"],
                         row["brier_raw"], row["brier_raw_idc_only"], row["mean_p_idc_among_idc"], row["idc_coverage"]))


if __name__ == "__main__":
    main()
