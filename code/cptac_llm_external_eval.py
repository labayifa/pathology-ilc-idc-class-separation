"""WP3 companion to cptac_external_eval.py, for the llm_zeroshot head only:
llm_classifier.py's method has no trained model to begin with (an LLM
reasons over per-patient z-scored signals computed from a TRAIN set's class
means, nothing is fit by gradient descent or stored in a checkpoint), so the
25-repeat-and-average structure in cptac_external_eval.py doesn't apply here.
Instead, the oriented-signal reference statistics (class means/std used to
pick and sign the top-k feature axes) are computed once from the full
348-patient TCGA-BRCA expanded cohort (all of it, since none of it needs to
be held out when the evaluation set is a different cohort entirely), and
each CPTAC patient is classified once -- same zero-shot method, same local
LLM, just pointed at CPTAC instead of a TCGA fold.

Usage:
    python cptac_llm_external_eval.py \
        --tcga-features-dir /home/ubuntu/pathology/features \
        --tcga-folds-csv ../cohort/folds_expanded.csv \
        --cptac-cohort ../cohort/cptac_cohort.csv \
        --cptac-features-dir /home/ubuntu/pathology/features_cptac \
        --config configs/uni2h_llm.yaml \
        --results-csv ../results_cptac/results_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_classifier import PROMPT_TEMPLATE, compute_oriented_signals, mean_pool, parse_response
from train_evaluate import LABEL_MAP, append_csv_row_locked, bootstrap_ci, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cptac_llm_external_eval")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tcga-features-dir", type=Path, required=True)
    parser.add_argument("--tcga-folds-csv", type=Path, required=True)
    parser.add_argument("--cptac-cohort", type=Path, required=True)
    parser.add_argument("--cptac-features-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/uni2h_llm.yaml"))
    parser.add_argument("--results-csv", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    llm_cfg = cfg["llm"]
    k = llm_cfg["k_signals"]
    feature_set = cfg["feature_set"]

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    log.info(f"Config: {cfg['run_name']} (CPTAC external)  device: {device}")

    with open(args.tcga_folds_csv) as f:
        tcga_patients = list(csv.DictReader(f))
    tcga_labels = {p["patient_id"]: LABEL_MAP[p["dx_class"]] for p in tcga_patients}

    with open(args.cptac_cohort) as f:
        cptac_patients_full = list(csv.DictReader(f))
    cptac_patients = [p for p in cptac_patients_full
                       if (args.cptac_features_dir / f"{p['patient_id']}.pt").exists()]
    n_missing = len(cptac_patients_full) - len(cptac_patients)
    if n_missing:
        log.warning(f"{n_missing}/{len(cptac_patients_full)} CPTAC cohort patients have no feature "
                     f"file (extraction failure) and are excluded from this eval")
    cptac_labels = {p["patient_id"]: LABEL_MAP[p["dx_class"]] for p in cptac_patients}

    log.info(f"Loading {llm_cfg['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_cfg["model_name"])
    model = AutoModelForCausalLM.from_pretrained(llm_cfg["model_name"]).to(device)
    model.eval()

    # Reference stats from the FULL TCGA cohort -- no fold held out, since
    # the evaluation set (CPTAC) is already disjoint from it.
    x_train = np.stack([mean_pool(args.tcga_features_dir, feature_set, p["patient_id"]) for p in tcga_patients])
    y_train = np.array([tcga_labels[p["patient_id"]] for p in tcga_patients])
    x_cptac = np.stack([mean_pool(args.cptac_features_dir, feature_set, p["patient_id"]) for p in cptac_patients])
    signals = compute_oriented_signals(x_train, y_train, x_cptac, k)

    llm_preds: dict[str, float] = {}
    baseline_preds: dict[str, float] = {}
    n_label_parsed = 0

    for p, sig_row in zip(cptac_patients, signals):
        pid = p["patient_id"]
        baseline_preds[pid] = float(np.mean(sig_row > 0) >= 0.5)

        signal_str = ", ".join(f"{v:+.2f}" for v in sig_row)
        prompt = PROMPT_TEMPLATE.format(k=k, signals=signal_str)
        messages = [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
        with torch.no_grad():
            out = model.generate(**encoded, max_new_tokens=30, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(out[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
        label, conf = parse_response(response)

        if label is not None:
            n_label_parsed += 1
            hard = 1.0 if label == "IDC" else 0.0
            p_idc = (conf / 100.0 if label == "IDC" else 1 - conf / 100.0) if conf is not None else hard
        else:
            log.warning(f"  {pid}: could not parse LLM response: {response!r}; defaulting to 0.5")
            p_idc = 0.5
        llm_preds[pid] = p_idc

    log.info(f"Parsed a label for {n_label_parsed}/{len(cptac_patients)}")

    def final_metrics(preds: dict[str, float]) -> dict:
        y_true = np.array([cptac_labels[p["patient_id"]] for p in cptac_patients])
        y_prob = np.array([preds[p["patient_id"]] for p in cptac_patients])
        bcfg = cfg["bootstrap"]
        return {
            "auroc": bootstrap_ci(y_true, y_prob, roc_auc_score, bcfg["n_resamples"], bcfg["ci"], bcfg["random_state"]),
            "balanced_accuracy": bootstrap_ci(y_true, y_prob,
                                               lambda yt, yp: balanced_accuracy_score(yt, (yp >= 0.5).astype(int)),
                                               bcfg["n_resamples"], bcfg["ci"], bcfg["random_state"]),
            "brier": bootstrap_ci(y_true, y_prob, brier_score_loss, bcfg["n_resamples"], bcfg["ci"], bcfg["random_state"]),
        }

    llm_metrics = final_metrics(llm_preds)
    baseline_metrics = final_metrics(baseline_preds)

    def fmt(m: dict) -> str:
        a, b, c = m["auroc"], m["balanced_accuracy"], m["brier"]
        return (f"AUROC={a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]  BalAcc={b[0]:.3f} [{b[1]:.3f},{b[2]:.3f}]  "
                f"Brier={c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]")

    log.info(f"FINAL (LLM, CPTAC)              {fmt(llm_metrics)}")
    log.info(f"FINAL (sign-vote control, CPTAC) {fmt(baseline_metrics)}")

    header = ["run_name", "feature_set", "classifier_head", "n_patients",
              "auroc", "auroc_ci_lo", "auroc_ci_hi",
              "balanced_accuracy", "balanced_accuracy_ci_lo", "balanced_accuracy_ci_hi",
              "brier", "brier_ci_lo", "brier_ci_hi", "wandb_url"]
    a, b, c = llm_metrics["auroc"], llm_metrics["balanced_accuracy"], llm_metrics["brier"]
    append_csv_row_locked(args.results_csv, header,
                           [f"{cfg['run_name']}_cptac_external", feature_set, "llm_zeroshot", len(cptac_patients),
                            a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], ""])
    a, b, c = baseline_metrics["auroc"], baseline_metrics["balanced_accuracy"], baseline_metrics["brier"]
    append_csv_row_locked(args.results_csv, header,
                           [f"{cfg['run_name']}_cptac_external_sign_vote_control", feature_set,
                            "sign_vote_control", len(cptac_patients),
                            a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], ""])
    log.info(f"Appended results to {args.results_csv}")


if __name__ == "__main__":
    main()
