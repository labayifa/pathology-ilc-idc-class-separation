"""Closes the three items Section~\\ref{sec:limitations} of paper.tex lists as
"what remains unaddressed" for CPTAC-BRCA calibration under shift: a
*validated* (non-closed-form) prevalence-aware recalibration, class-
conditional (Mondrian) conformal coverage, and selective prediction. Also
reports Expected Calibration Error (ECE), which the paper measures via Brier
score alone today.

Operates entirely on already-saved per-patient prediction CSVs --
results_expanded/predictions/*.csv for the TCGA-internal out-of-fold
predictions (n=348, balanced 174 ILC / 174 IDC, pi_train=0.50) and
results_cptac/predictions_n106/*.csv for the CPTAC zero-shot predictions
(n=106, 94 IDC / 12 ILC, pi_test=0.887). No GPU, no checkpoints, no
re-running any trained model -- this is pure post-hoc analysis of frozen
predictions, which is only possible because the probing paradigm this paper
uses already decouples "make predictions" from "evaluate predictions"
(Section 8 of notes/lit_review/).

Four analyses, one per model-head pair in the matched comparison
(uni2h_attention, uni2h_gat_mil, virchow2_attention, virchow2_gat_mil,
baseline_cnn_gat_svm -- the same five rows as paper.tex Table~tab:cptac):

1. ECE (equal-width, 10 bins, confidence = max(p, 1-p)) on TCGA-internal
   (in-distribution) and on CPTAC raw / closed-form-Bayes-adjusted /
   validated-Platt-adjusted (see #2).

2. Validated prevalence-aware recalibration: fits a 2-parameter Platt
   rescaling of logit(p) (slope + intercept, strictly more flexible than
   the paper's existing 1-parameter closed-form shift) on a *synthetic*
   TCGA population resampled (with replacement) to CPTAC's own observed
   IDC prevalence (0.887) -- i.e. it uses no CPTAC labels beyond the class
   counts already used by the closed-form correction, but *validates* the
   fit via 5-fold CV on that synthetic population before ever touching
   real CPTAC predictions, which the closed-form formula cannot do (it has
   no free parameters to overfit or validate). This is the "prior-aware
   affine recalibration using estimated deployment prevalence" design
   Godau et al. (MICCAI 2023) describe, applied here for the first time
   (per our lit review, notes/lit_review/07/08) to a pathology subtyping
   task.

3. Class-conditional (Mondrian) split-conformal prediction: calibrates
   per-class nonconformity-score quantiles on the TCGA out-of-fold set
   (n_ILC=n_IDC=174, well above the <9-per-class pitfall flagged in
   ILC IDC uncertainty prior work-3.md) at alpha in {0.10, 0.05}, then
   reports empirical coverage (with exact Clopper-Pearson CIs, given
   CPTAC's n_ILC=12) and set-size statistics on CPTAC -- i.e. it tests
   whether TCGA-calibrated conformal guarantees transport to CPTAC under
   the combined site+prevalence shift, following the Olsson et al. /
   TRUECAM precedent of calibrating on a source cohort and testing
   coverage on an independent target cohort.

4. Selective prediction: (a) a full risk-coverage curve computed on CPTAC
   itself (how AUROC/balanced accuracy/Brier change as the least-confident
   predictions are rejected), and (b) one specific train-only operating
   point -- the confidence threshold is the 20th percentile of TCGA's own
   confidence distribution (never touches CPTAC labels to pick the
   threshold, matching Dolezal et al. 2022's training-only threshold
   selection before testing on an external cohort), applied as a fixed
   value to CPTAC.

Usage:
    python cptac_uncertainty_eval.py
        [--tcga-dir ../results_expanded/predictions]
        [--cptac-dir ../results_cptac/predictions_n106]
        [--out-dir ../results_cptac/uncertainty]
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [
    ("uni2h_attention", "UNI2-h attention"),
    ("uni2h_gat_mil", "UNI2-h gat_mil"),
    ("virchow2_attention", "Virchow2 attention"),
    ("virchow2_gat_mil", "Virchow2 gat_mil"),
    ("baseline_cnn_gat_svm", "baseline_cnn gat_svm"),
]
EPS = 1e-6
RNG_SEED = 0


def load_preds(path: Path):
    """Returns (y, p): y=1 for IDC, 0 for ILC; p = P(IDC)."""
    ids, y, p = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            ids.append(row["patient_id"])
            y.append(1 if row["dx_class"] == "IDC" else 0)
            p.append(float(row["pred_prob_idc"]))
    return np.array(ids), np.array(y, dtype=int), np.clip(np.array(p, dtype=float), EPS, 1 - EPS)


def logit(p):
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ece(y, p, n_bins=10):
    """Standard binary ECE: confidence = max(p, 1-p), correctness vs. the
    argmax-0.5 decision. Equal-width bins over [0,1] confidence."""
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)  # confidence is always >= 0.5
    total = len(y)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi) if hi < 1.0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = conf[mask].mean()
        bin_acc = correct[mask].mean()
        err += (mask.sum() / total) * abs(bin_acc - bin_conf)
    return err


def bayes_adjust(p, pi_train, pi_test):
    offset = math.log(pi_test / (1 - pi_test)) - math.log(pi_train / (1 - pi_train))
    return sigmoid(logit(p) + offset)


def _resample_to_prevalence(patient_idx, y_tcga, pi_test, n_synth, rng):
    """Bootstrap-resample (with replacement) only from the given unique
    TCGA patient indices, to the target IDC prevalence."""
    idx_idc = patient_idx[y_tcga[patient_idx] == 1]
    idx_ilc = patient_idx[y_tcga[patient_idx] == 0]
    n_idc = int(round(n_synth * pi_test))
    n_ilc = n_synth - n_idc
    draw_idc = rng.choice(idx_idc, size=n_idc, replace=True)
    draw_ilc = rng.choice(idx_ilc, size=n_ilc, replace=True)
    idx = np.concatenate([draw_idc, draw_ilc])
    rng.shuffle(idx)
    return idx


def fit_validated_recalibration(y_tcga, p_tcga, pi_test, rng):
    """Resample TCGA (balanced) to pi_test prevalence with replacement, fit
    a 2-parameter Platt rescaling of logit(p) on the full resampled
    population, and separately validate it with 5-fold CV at the level of
    *unique TCGA patients* -- the outer fold split happens before any
    bootstrap resampling, so a given patient's (possibly many) resampled
    draws are confined to one side of each fold, never split between that
    fold's train and validation sets. (An earlier version resampled first
    and split the resulting indices into folds afterward; since each of
    the 348 unique patients is resampled with replacement into a ~2000-row
    synthetic set, that let ~75% of patients leak across multiple folds --
    caught during an abstract review pass, verified empirically, and fixed
    here rather than left in the released code.) Returns the fitted
    (slope, intercept) from the full resample, plus the group-aware
    CV-validated Brier/ECE, so the paper can report that this was actually
    validated without leakage, not just computed in closed form."""
    n_synth = 2000
    n_patients = len(y_tcga)
    patient_folds = np.array_split(rng.permutation(n_patients), 5)

    cv_brier, cv_ece = [], []
    for k in range(5):
        val_patients = patient_folds[k]
        train_patients = np.concatenate([patient_folds[j] for j in range(5) if j != k])
        train_idx = _resample_to_prevalence(train_patients, y_tcga, pi_test, n_synth, rng)
        val_idx = _resample_to_prevalence(val_patients, y_tcga, pi_test, max(200, n_synth // 5), rng)
        z_train = logit(p_tcga[train_idx]).reshape(-1, 1)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(z_train, y_tcga[train_idx])
        z_val = logit(p_tcga[val_idx]).reshape(-1, 1)
        p_val = clf.predict_proba(z_val)[:, 1]
        p_val = np.clip(p_val, EPS, 1 - EPS)
        cv_brier.append(brier_score_loss(y_tcga[val_idx], p_val))
        cv_ece.append(ece(y_tcga[val_idx], p_val))

    full_idx = _resample_to_prevalence(np.arange(n_patients), y_tcga, pi_test, n_synth, rng)
    z_full = logit(p_tcga[full_idx]).reshape(-1, 1)
    clf_final = LogisticRegression(max_iter=1000)
    clf_final.fit(z_full, y_tcga[full_idx])
    slope = float(clf_final.coef_[0, 0])
    intercept = float(clf_final.intercept_[0])
    return slope, intercept, float(np.mean(cv_brier)), float(np.mean(cv_ece))


def apply_recalibration(p, slope, intercept):
    return sigmoid(slope * logit(p) + intercept)


def clopper_pearson(x, n, alpha=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = stats.beta.ppf(alpha / 2, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, x + 1, n - x) if x < n else 1.0
    return (lo, hi)


def conformal_calibrate(y_tcga, p_tcga, alpha):
    """Mondrian split-conformal: nonconformity score for class c is
    1 - P(c | x). Returns (q_ilc, q_idc), the per-class calibration
    quantiles of the nonconformity score for the *true* class, computed
    separately on the TCGA ILC-only and IDC-only out-of-fold subsets."""
    q = {}
    for c in (0, 1):
        mask = y_tcga == c
        n_c = mask.sum()
        p_true_class = np.where(c == 1, p_tcga, 1 - p_tcga)[mask]
        scores = 1 - p_true_class
        scores_sorted = np.sort(scores)
        rank = min(n_c, int(math.ceil((n_c + 1) * (1 - alpha))))
        q[c] = scores_sorted[rank - 1] if rank >= 1 else 0.0
    return q


def conformal_predict_sets(p, q):
    """For each test patient, returns the prediction set as a 2-tuple of
    bools (ilc_in_set, idc_in_set), using nonconformity score 1-p(c)."""
    noncon_ilc = p            # 1 - P(ILC) = 1 - (1-p) = p
    noncon_idc = 1 - p        # 1 - P(IDC) = 1 - p
    ilc_in = noncon_ilc <= q[0]
    idc_in = noncon_idc <= q[1]
    return ilc_in, idc_in


def risk_coverage_curve(y, p):
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf)  # most confident first
    n = len(y)
    coverages = np.arange(0.5, 1.0001, 0.05)
    rows = []
    for cov in coverages:
        k = max(2, int(round(cov * n)))
        keep = order[:k]
        y_k, p_k = y[keep], p[keep]
        brier = brier_score_loss(y_k, p_k)
        if len(set(y_k.tolist())) == 2:
            auroc = roc_auc_score(y_k, p_k)
        else:
            auroc = float("nan")
        bal_acc = 0.5 * (
            ((p_k[y_k == 1] >= 0.5).mean() if (y_k == 1).any() else float("nan"))
            + ((p_k[y_k == 0] < 0.5).mean() if (y_k == 0).any() else float("nan"))
        )
        rows.append((round(float(cov), 2), k, auroc, bal_acc, brier))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tcga-dir", default="../results_expanded/predictions")
    ap.add_argument("--cptac-dir", default="../results_cptac/predictions_n106")
    ap.add_argument("--out-dir", default="../results_cptac/uncertainty")
    ap.add_argument("--run-name-suffix", default="_expanded",
                     help="suffix train_evaluate.py appended to each config's run_name when it wrote "
                          "--tcga-dir -- must match whatever --run-name-suffix that sweep used.")
    args = ap.parse_args()

    tcga_dir, cptac_dir, out_dir = Path(args.tcga_dir), Path(args.cptac_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    ece_rows, recal_rows, conformal_rows, selective_rows = [], [], [], []
    fig_reliab, axes_reliab = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    fig_risk, ax_risk = plt.subplots(1, 1, figsize=(6, 4.5))

    for i, (key, label) in enumerate(MODELS):
        _, y_tcga, p_tcga = load_preds(tcga_dir / f"{key}{args.run_name_suffix}.csv")
        _, y_cptac, p_cptac = load_preds(cptac_dir / f"{key}_cptac_external.csv")
        pi_test = y_cptac.mean()  # observed IDC share in CPTAC

        # --- 1. ECE ---
        ece_tcga = ece(y_tcga, p_tcga)
        ece_cptac_raw = ece(y_cptac, p_cptac)
        p_cptac_bayes = bayes_adjust(p_cptac, 0.5, pi_test)
        ece_cptac_bayes = ece(y_cptac, p_cptac_bayes)
        brier_cptac_raw = brier_score_loss(y_cptac, p_cptac)
        brier_cptac_bayes = brier_score_loss(y_cptac, p_cptac_bayes)

        # --- 2. validated recalibration ---
        slope, intercept, cv_brier, cv_ece = fit_validated_recalibration(y_tcga, p_tcga, pi_test, rng)
        p_cptac_validated = apply_recalibration(p_cptac, slope, intercept)
        ece_cptac_validated = ece(y_cptac, p_cptac_validated)
        brier_cptac_validated = brier_score_loss(y_cptac, p_cptac_validated)

        ece_rows.append(dict(model=label, ece_tcga_internal=ece_tcga,
                              ece_cptac_raw=ece_cptac_raw, ece_cptac_bayes=ece_cptac_bayes,
                              ece_cptac_validated=ece_cptac_validated))
        recal_rows.append(dict(model=label, slope=slope, intercept=intercept,
                                cv_synthetic_brier=cv_brier, cv_synthetic_ece=cv_ece,
                                brier_raw=brier_cptac_raw, brier_bayes=brier_cptac_bayes,
                                brier_validated=brier_cptac_validated))

        # reliability diagram (raw vs. bayes vs. validated)
        ax = axes_reliab[i]
        for arr, style, lbl in [(p_cptac, "o-", "raw"), (p_cptac_bayes, "s-", "prior-odds"),
                                 (p_cptac_validated, "^-", "prevalence-aware Platt")]:
            bins = np.linspace(0, 1, 11)
            bin_acc, bin_conf = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (arr >= lo) & (arr < hi) if hi < 1 else (arr >= lo) & (arr <= hi)
                if mask.sum() == 0:
                    continue
                bin_acc.append(y_cptac[mask].mean())
                bin_conf.append(arr[mask].mean())
            ax.plot(bin_conf, bin_acc, style, label=lbl, markersize=4)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("mean predicted P(IDC)")
        if i == 0:
            ax.set_ylabel("observed IDC fraction")
            ax.legend(fontsize=7)

        # --- 3. class-conditional conformal ---
        for alpha in (0.10, 0.05):
            q = conformal_calibrate(y_tcga, p_tcga, alpha)
            ilc_in, idc_in = conformal_predict_sets(p_cptac, q)
            set_size = ilc_in.astype(int) + idc_in.astype(int)
            is_ilc, is_idc = y_cptac == 0, y_cptac == 1
            ilc_cov = ilc_in[is_ilc].mean() if is_ilc.any() else float("nan")
            idc_cov = idc_in[is_idc].mean() if is_idc.any() else float("nan")
            marg_cov = (ilc_in[is_ilc].sum() + idc_in[is_idc].sum()) / len(y_cptac)
            ilc_lo, ilc_hi = clopper_pearson(int(ilc_in[is_ilc].sum()), int(is_ilc.sum()))
            idc_lo, idc_hi = clopper_pearson(int(idc_in[is_idc].sum()), int(is_idc.sum()))
            conformal_rows.append(dict(
                model=label, alpha=alpha, target_coverage=1 - alpha,
                q_ilc=q[0], q_idc=q[1],
                ilc_coverage=ilc_cov, ilc_coverage_ci_lo=ilc_lo, ilc_coverage_ci_hi=ilc_hi,
                idc_coverage=idc_cov, idc_coverage_ci_lo=idc_lo, idc_coverage_ci_hi=idc_hi,
                marginal_coverage=marg_cov,
                mean_set_size=set_size.mean(),
                pct_empty=float((set_size == 0).mean()), pct_both=float((set_size == 2).mean()),
                pct_singleton_idc=float((idc_in & ~ilc_in).mean()),
                pct_singleton_ilc=float((ilc_in & ~idc_in).mean()),
            ))

        # --- 4. selective prediction ---
        curve = risk_coverage_curve(y_cptac, p_cptac)
        for cov, k, auroc, bal_acc, brier in curve:
            selective_rows.append(dict(model=label, coverage=cov, n_kept=k,
                                        auroc=auroc, balanced_accuracy=bal_acc, brier=brier))
        ax_risk.plot([c for c, _, _, _, _ in curve], [a for _, _, a, _, _ in curve], "o-", label=label, markersize=3)

        conf_tcga = np.maximum(p_tcga, 1 - p_tcga)
        train_only_threshold = float(np.quantile(conf_tcga, 0.20))  # retain top 80% by TCGA's own confidence distribution
        conf_cptac = np.maximum(p_cptac, 1 - p_cptac)
        keep = conf_cptac >= train_only_threshold
        y_k, p_k = y_cptac[keep], p_cptac[keep]
        auroc_k = roc_auc_score(y_k, p_k) if len(set(y_k.tolist())) == 2 else float("nan")
        brier_k = brier_score_loss(y_k, p_k)
        selective_rows.append(dict(model=label, coverage=f"train_only_t={train_only_threshold:.3f}",
                                    n_kept=int(keep.sum()), auroc=auroc_k,
                                    balanced_accuracy=float("nan"), brier=brier_k))

    ax_risk.set_xlabel("coverage (fraction of CPTAC retained)")
    ax_risk.set_ylabel("AUROC on retained subset")
    ax_risk.legend(fontsize=7)
    ax_risk.set_title("CPTAC-BRCA selective AUROC–coverage curve")
    fig_risk.tight_layout()
    fig_risk.savefig(out_dir / "risk_coverage_curve.pdf")

    fig_reliab.suptitle("CPTAC-BRCA reliability diagrams: raw vs. prior-odds vs. prevalence-aware Platt recalibration")
    fig_reliab.tight_layout()
    fig_reliab.savefig(out_dir / "reliability_diagrams.pdf")

    def write_csv(rows, name):
        if not rows:
            return
        with open(out_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out_dir / name} ({len(rows)} rows)")

    write_csv(ece_rows, "ece_summary.csv")
    write_csv(recal_rows, "recalibration_comparison.csv")
    write_csv(conformal_rows, "conformal_coverage.csv")
    write_csv(selective_rows, "selective_prediction.csv")

    print("\n=== ECE summary ===")
    for r in ece_rows:
        print(f"{r['model']:24s} TCGA-int {r['ece_tcga_internal']:.3f}  "
              f"CPTAC raw {r['ece_cptac_raw']:.3f}  bayes {r['ece_cptac_bayes']:.3f}  "
              f"validated {r['ece_cptac_validated']:.3f}")

    print("\n=== Recalibration comparison (Brier) ===")
    for r in recal_rows:
        print(f"{r['model']:24s} raw {r['brier_raw']:.3f}  bayes {r['brier_bayes']:.3f}  "
              f"validated {r['brier_validated']:.3f}  (slope={r['slope']:.2f}, "
              f"intercept={r['intercept']:.2f}, synth-CV brier={r['cv_synthetic_brier']:.3f})")

    print("\n=== Conformal coverage (alpha=0.10 rows) ===")
    for r in conformal_rows:
        if r["alpha"] == 0.10:
            print(f"{r['model']:24s} ILC cov {r['ilc_coverage']:.3f} "
                  f"[{r['ilc_coverage_ci_lo']:.3f},{r['ilc_coverage_ci_hi']:.3f}]  "
                  f"IDC cov {r['idc_coverage']:.3f} [{r['idc_coverage_ci_lo']:.3f},{r['idc_coverage_ci_hi']:.3f}]  "
                  f"mean set size {r['mean_set_size']:.2f}")


if __name__ == "__main__":
    main()
