"""WP3: zero-shot external validation of the already-trained UNI2-h
architecture variants (fit on the 348-patient TCGA-BRCA expanded cohort,
see run_architecture_sweep_expanded.sh) on the CPTAC-BRCA cohort (106
patients, 94 IDC / 12 ILC) -- no retraining of any already-trained model.

For every one of the 25 (seed x fold) repeats already trained on TCGA, the
frozen model predicts on the *entire* CPTAC cohort (CPTAC was never used for
training, so unlike the in-domain evaluation every repeat scores every
CPTAC patient, not just its own held-out fold); the 25 per-patient
predictions are averaged exactly like the in-domain evaluation in
train_evaluate.py, then one set of AUROC / balanced accuracy / Brier score
(+ patient-level bootstrap CI) is reported against CPTAC's true labels.

Three families of head, by what "no retraining" means for each:
  mlp, mil, attention, gat, gat_mlp, gat_mil
      -- fully persisted torch checkpoints; reloaded and run forward, no
         fitting of any kind happens here.
  gat_lr, gat_svm
      -- the GAT backbone checkpoint is fully persisted and reloaded as-is;
         only the sklearn LR/SVM head on top (never persisted by
         train_evaluate.py, since it's refit fresh every fold even for the
         in-domain run) is refit here on that fold's own TCGA train_ids --
         identical to what run_gat_sklearn_fold already did when it produced
         this checkpoint, just pointed at CPTAC instead of a TCGA val fold.
  lr, svm
      -- no torch backbone exists at all (mean-pooled features straight into
         sklearn); the classifier is refit on that fold's TCGA train_ids,
         same rationale as above.
llm_zeroshot is handled by cptac_llm_external_eval.py instead -- it has no
trained model to begin with (zero-shot by construction), so the per-seed/
fold repeat structure here doesn't apply to it.

Usage:
    python cptac_external_eval.py \
        --tcga-features-dir /home/ubuntu/pathology/features \
        --tcga-folds-csv ../cohort/folds_expanded.csv \
        --cptac-cohort ../cohort/cptac_cohort.csv \
        --cptac-features-dir /home/ubuntu/pathology/features_cptac \
        --checkpoint-root ../results_expanded/checkpoints \
        --results-csv ../results_cptac/results_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from models.attention_head import AttentionPooling
from models.gat_head import GATClassifier, GATThenMIL, GATThenMLP
from models.mil_head import GatedAttentionMIL
from train_evaluate import (
    LABEL_MAP, MLP, FeatureCache, append_csv_row_locked, compute_final_metrics, load_config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cptac_external_eval")

TORCH_HEADS = ["mlp", "mil", "attention", "gat", "gat_mlp", "gat_mil"]
GAT_SKLEARN_HEADS = ["gat_lr", "gat_svm"]
SKLEARN_HEADS = ["lr", "svm"]
ALL_HEADS = TORCH_HEADS + GAT_SKLEARN_HEADS + SKLEARN_HEADS


def build_torch_model(cfg: dict, device: str):
    tcfg = cfg["train"]
    head = cfg["classifier_head"]
    if head == "mlp":
        return MLP(cfg["feature_dim"], tcfg["hidden_dim"], tcfg["dropout"]).to(device)
    if head == "mil":
        return GatedAttentionMIL(cfg["feature_dim"], tcfg["hidden_dim"],
                                  cfg["mil"]["attention_dim"], dropout=tcfg["dropout"]).to(device)
    if head == "attention":
        return AttentionPooling(cfg["feature_dim"], tcfg["hidden_dim"],
                                 cfg["attention"]["attention_dim"], dropout=tcfg["dropout"]).to(device)
    if head == "gat":
        return GATClassifier(cfg["feature_dim"], tcfg["hidden_dim"], cfg["gat"]["n_heads"],
                              cfg["gat"]["n_layers"], cfg["gat"]["k_neighbors"], tcfg["dropout"]).to(device)
    if head == "gat_mlp":
        return GATThenMLP(cfg["feature_dim"], tcfg["hidden_dim"], cfg["gat"]["n_heads"], cfg["gat"]["n_layers"],
                           cfg["gat"]["k_neighbors"], tcfg["dropout"]).to(device)
    if head == "gat_mil":
        return GATThenMIL(cfg["feature_dim"], tcfg["hidden_dim"], cfg["gat"]["n_heads"], cfg["gat"]["n_layers"],
                           cfg["gat"]["k_neighbors"], tcfg["dropout"], cfg["mil"]["attention_dim"]).to(device)
    raise ValueError(f"not a torch head: {head}")


def forward_prob(model, head: str, feat_cache: FeatureCache, pid: str) -> float:
    entry = feat_cache.get(pid)
    if head == "mlp":
        logits = model(entry["features"].mean(dim=0).unsqueeze(0))
    elif head in ("mil", "attention"):
        logits, _ = model(entry["features"])
    elif head == "gat_mlp":
        logits = model(entry["features"], entry["tile_coords"])
    else:  # gat, gat_mil
        logits, _ = model(entry["features"], entry["tile_coords"])
    return F.softmax(logits, dim=-1)[0, 1].item()


def fit_sklearn_head(cfg: dict, x_train: np.ndarray, y_train: np.ndarray):
    head = cfg["classifier_head"]
    if head in ("lr", "gat_lr"):
        clf = make_pipeline(StandardScaler(), LogisticRegression(**cfg["lr_params"]))
    else:
        svm_params = {k: v for k, v in cfg["svm_params"].items() if k != "probability"}
        clf = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(**svm_params), ensemble=False))
    clf.fit(x_train, y_train)
    return clf


def eval_one_architecture(head: str, feature_set: str, device: str,
                           tcga_patients: list[dict], tcga_labels: dict[str, int],
                           feat_cache_tcga: FeatureCache, feat_cache_cptac: FeatureCache,
                           cptac_patient_ids: list[str], checkpoint_root: Path,
                           n_seeds: int, n_folds: int, run_name_suffix: str = "_expanded"
                           ) -> tuple[dict, dict[str, float]]:
    cfg = load_config(Path(__file__).parent / "configs" / f"{feature_set}_{head}.yaml")
    run_name = cfg["run_name"] + run_name_suffix
    ckpt_dir = checkpoint_root / run_name
    per_patient_preds: dict[str, list[float]] = {pid: [] for pid in cptac_patient_ids}
    n_missing_ckpts = 0

    for seed in range(n_seeds):
        fold_key = f"fold_seed{seed}"
        for fold in range(n_folds):
            if head in TORCH_HEADS:
                ckpt_path = ckpt_dir / f"seed{seed}_fold{fold}_best.pt"
                if not ckpt_path.exists():
                    n_missing_ckpts += 1
                    continue
                model = build_torch_model(cfg, device)
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state"])
                model.eval()
                with torch.no_grad():
                    for pid in cptac_patient_ids:
                        per_patient_preds[pid].append(forward_prob(model, head, feat_cache_cptac, pid))

            elif head in GAT_SKLEARN_HEADS:
                ckpt_path = ckpt_dir / f"seed{seed}_fold{fold}_best.pt"
                if not ckpt_path.exists():
                    n_missing_ckpts += 1
                    continue
                tcfg = cfg["train"]
                proxy = GATThenMLP(cfg["feature_dim"], tcfg["hidden_dim"], cfg["gat"]["n_heads"],
                                    cfg["gat"]["n_layers"], cfg["gat"]["k_neighbors"], tcfg["dropout"]).to(device)
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                proxy.load_state_dict(ckpt["model_state"])
                proxy.eval()
                train_ids = [p["patient_id"] for p in tcga_patients if int(p[fold_key]) != fold]
                with torch.no_grad():
                    def pooled(cache: FeatureCache, pid: str) -> np.ndarray:
                        entry = cache.get(pid)
                        return proxy.pooled_embedding(entry["features"], entry["tile_coords"]).cpu().numpy()

                    x_train = np.stack([pooled(feat_cache_tcga, pid) for pid in train_ids])
                    x_cptac = np.stack([pooled(feat_cache_cptac, pid) for pid in cptac_patient_ids])
                y_train = np.array([tcga_labels[pid] for pid in train_ids])
                clf = fit_sklearn_head(cfg, x_train, y_train)
                probs = clf.predict_proba(x_cptac)[:, 1]
                for pid, p in zip(cptac_patient_ids, probs):
                    per_patient_preds[pid].append(float(p))

            else:  # lr, svm -- pure sklearn, mean-pooled features, no checkpoint at all
                train_ids = [p["patient_id"] for p in tcga_patients if int(p[fold_key]) != fold]
                x_train = np.stack([feat_cache_tcga.get(pid)["features"].mean(dim=0).cpu().numpy()
                                     for pid in train_ids])
                x_cptac = np.stack([feat_cache_cptac.get(pid)["features"].mean(dim=0).cpu().numpy()
                                     for pid in cptac_patient_ids])
                y_train = np.array([tcga_labels[pid] for pid in train_ids])
                clf = fit_sklearn_head(cfg, x_train, y_train)
                probs = clf.predict_proba(x_cptac)[:, 1]
                for pid, p in zip(cptac_patient_ids, probs):
                    per_patient_preds[pid].append(float(p))

    if n_missing_ckpts:
        log.warning(f"{run_name}: {n_missing_ckpts}/{n_seeds * n_folds} checkpoints missing, skipped")
    avg_pred = {pid: float(np.mean(preds)) for pid, preds in per_patient_preds.items() if preds}
    return cfg, avg_pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tcga-features-dir", type=Path, required=True)
    parser.add_argument("--tcga-folds-csv", type=Path, required=True)
    parser.add_argument("--cptac-cohort", type=Path, required=True)
    parser.add_argument("--cptac-features-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, default=None,
                         help="if set, saves per-patient (patient_id, dx_class, pred_prob_idc) CSVs here, "
                              "one per run -- needed for any post-hoc analysis (e.g. prevalence-shift "
                              "Bayes recalibration) that the saved summary metrics alone can't support.")
    parser.add_argument("--feature-set", type=str, default="uni2h")
    parser.add_argument("--heads", type=str, default=None,
                         help="comma-separated subset of ALL_HEADS to run (default: all of them). "
                              "Use this to evaluate only a backbone's winning architecture instead of "
                              "re-running all 10 -- each head reloads 25 checkpoints and is not cheap.")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--run-name-suffix", type=str, default="_expanded",
                         help="suffix train_evaluate.py appended to each config's run_name when it wrote "
                              "checkpoint_root -- must match whatever --run-name-suffix that sweep used.")
    args = parser.parse_args()
    heads_to_run = args.heads.split(",") if args.heads else ALL_HEADS
    unknown = set(heads_to_run) - set(ALL_HEADS)
    if unknown:
        raise ValueError(f"--heads contains unknown head(s): {unknown}; valid heads are {ALL_HEADS}")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    log.info(f"Device: {device}  feature_set: {args.feature_set}")

    with open(args.tcga_folds_csv) as f:
        tcga_patients = list(csv.DictReader(f))
    tcga_labels = {p["patient_id"]: LABEL_MAP[p["dx_class"]] for p in tcga_patients}

    with open(args.cptac_cohort) as f:
        cptac_patients_full = list(csv.DictReader(f))
    # Not every cohort patient has a feature file -- some CPTAC slides fail
    # extraction (e.g. a JPEG2000/photometric-interpretation combination
    # OpenSlide's DICOM backend can't decode). Filter to what actually exists
    # rather than crash on the first missing one.
    cptac_patients = [p for p in cptac_patients_full
                       if (args.cptac_features_dir / f"{p['patient_id']}.pt").exists()]
    n_missing = len(cptac_patients_full) - len(cptac_patients)
    if n_missing:
        log.warning(f"{n_missing}/{len(cptac_patients_full)} CPTAC cohort patients have no feature "
                     f"file (extraction failure) and are excluded from this eval")
    cptac_patient_ids = [p["patient_id"] for p in cptac_patients]
    log.info(f"CPTAC cohort: {len(cptac_patients)} patients with features "
             f"({sum(1 for p in cptac_patients if p['dx_class'] == 'IDC')} IDC / "
             f"{sum(1 for p in cptac_patients if p['dx_class'] == 'ILC')} ILC)")

    feat_cache_tcga = FeatureCache(args.tcga_features_dir, args.feature_set, device)
    feat_cache_cptac = FeatureCache(args.cptac_features_dir, args.feature_set, device)

    header = ["run_name", "feature_set", "classifier_head", "n_patients",
              "auroc", "auroc_ci_lo", "auroc_ci_hi",
              "balanced_accuracy", "balanced_accuracy_ci_lo", "balanced_accuracy_ci_hi",
              "brier", "brier_ci_lo", "brier_ci_hi", "wandb_url"]

    for head in heads_to_run:
        log.info(f"=== {args.feature_set}_{head} (zero-shot on CPTAC) ===")
        cfg, avg_pred = eval_one_architecture(
            head, args.feature_set, device, tcga_patients, tcga_labels,
            feat_cache_tcga, feat_cache_cptac, cptac_patient_ids, args.checkpoint_root,
            args.n_seeds, args.n_folds, args.run_name_suffix,
        )
        metrics = compute_final_metrics(cptac_patients, avg_pred, cfg)
        a, b, c = metrics["auroc"], metrics["balanced_accuracy"], metrics["brier"]
        log.info(f"  AUROC={a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]  "
                 f"BalAcc={b[0]:.3f} [{b[1]:.3f},{b[2]:.3f}]  "
                 f"Brier={c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]")
        append_csv_row_locked(args.results_csv, header,
                               [f"{cfg['run_name']}_cptac_external", args.feature_set, head, len(cptac_patients),
                                a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], ""])

        if args.predictions_dir is not None:
            args.predictions_dir.mkdir(parents=True, exist_ok=True)
            out_path = args.predictions_dir / f"{cfg['run_name']}_cptac_external.csv"
            with open(out_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["patient_id", "dx_class", "pred_prob_idc"])
                for p in cptac_patients:
                    writer.writerow([p["patient_id"], p["dx_class"], avg_pred[p["patient_id"]]])
            log.info(f"  Saved per-patient predictions to {out_path}")

    log.info(f"Done. Results appended to {args.results_csv}")


if __name__ == "__main__":
    main()
