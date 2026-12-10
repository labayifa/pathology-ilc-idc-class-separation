#!/bin/bash
# WP3: CPTAC-BRCA external validation, zero-shot, for UNI2-h and Virchow2
# only (Phikon-v2 is excluded: it was pretrained on both TCGA and CPTAC, so
# it cannot serve as a clean external check -- see
# Pathology_Paper_Expansion_Plan-3.md section 9/WP5).
#
# Extraction (baseline_cnn + UNI2-h via tile_and_extract.py, Phikon-v2 +
# Virchow2 via extract_additional_models.py -- Phikon-v2's output here is
# computed but never used downstream, there's no per-model flag to skip it)
# starts immediately: it is architecture-agnostic and doesn't need the
# backbone sweep to finish. Only the eval step waits for
# path_additional_backbones (Virchow2's architecture sweep), and then reads
# each backbone's ACTUAL best-performing head from results_expanded's own
# results, rather than a hardcoded guess -- UNI2-h's winner is pinned to
# `gat_mil` (the architecture-sweep's pre-specified comparison), not to the
# batch-size ablation grid's higher but non-comparable rerun of `mil`
# (same hyperparameters, different training run, higher only from GPU
# non-determinism under concurrent load -- picking it would be exactly the
# after-the-fact cherry-picking the project's methodology avoids elsewhere).
set -uo pipefail
cd "$(dirname "$0")"
source ~/pathology_venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com

CPTAC_SLIDE_DIR=/home/ubuntu/pathology/cptac_brca_slides
CPTAC_FEATURES_DIR=/home/ubuntu/pathology/features_cptac
RESULTS_CSV=../results_cptac/results_summary.csv

echo "=== [$(date +%H:%M:%S)] Extracting CPTAC features: baseline_cnn + UNI2-h ==="
python3 tile_and_extract.py \
    --cohort ../cohort/cptac_cohort.csv \
    --slide-dir "$CPTAC_SLIDE_DIR" \
    --out-dir "$CPTAC_FEATURES_DIR"

echo "=== [$(date +%H:%M:%S)] Extracting CPTAC features: Phikon-v2 + Virchow2 ==="
python3 extract_additional_models.py \
    --features-dir "$CPTAC_FEATURES_DIR" \
    --slide-dir "$CPTAC_SLIDE_DIR" \
    --cohort ../cohort/cptac_cohort.csv

echo "=== [$(date +%H:%M:%S)] Extraction done. Waiting for path_additional_backbones (Virchow2 sweep) before eval ==="
while tmux has-session -t path_additional_backbones 2>/dev/null; do
    sleep 30
done

ARCH_CSV=../results_expanded/results_summary.csv
VIRCHOW2_WINNER=$(awk -F, '$2=="virchow2" && $3!="llm_zeroshot" && $3!="sign_vote_control" {print $3,$5}' "$ARCH_CSV" \
    | sort -k2 -g -r | head -1 | awk '{print $1}')
echo "=== Virchow2's best architecture by AUROC on results_expanded: $VIRCHOW2_WINNER ==="

echo "=== [$(date +%H:%M:%S)] Zero-shot external eval: uni2h (winner: gat_mil) ==="
python3 cptac_external_eval.py \
    --tcga-features-dir /home/ubuntu/pathology/features \
    --tcga-folds-csv ../cohort/folds_expanded.csv \
    --cptac-cohort ../cohort/cptac_cohort.csv \
    --cptac-features-dir "$CPTAC_FEATURES_DIR" \
    --checkpoint-root ../results_expanded/checkpoints \
    --feature-set uni2h --heads gat_mil \
    --results-csv "$RESULTS_CSV"

echo "=== [$(date +%H:%M:%S)] Zero-shot external eval: virchow2 (winner: $VIRCHOW2_WINNER) ==="
python3 cptac_external_eval.py \
    --tcga-features-dir /home/ubuntu/pathology/features \
    --tcga-folds-csv ../cohort/folds_expanded.csv \
    --cptac-cohort ../cohort/cptac_cohort.csv \
    --cptac-features-dir "$CPTAC_FEATURES_DIR" \
    --checkpoint-root ../results_expanded/checkpoints \
    --feature-set virchow2 --heads "$VIRCHOW2_WINNER" \
    --results-csv "$RESULTS_CSV"

echo "=== [$(date +%H:%M:%S)] Zero-shot external eval: llm_zeroshot (uni2h + virchow2) ==="
python3 cptac_llm_external_eval.py \
    --tcga-features-dir /home/ubuntu/pathology/features \
    --tcga-folds-csv ../cohort/folds_expanded.csv \
    --cptac-cohort ../cohort/cptac_cohort.csv \
    --cptac-features-dir "$CPTAC_FEATURES_DIR" \
    --config configs/uni2h_llm.yaml \
    --results-csv "$RESULTS_CSV"
python3 cptac_llm_external_eval.py \
    --tcga-features-dir /home/ubuntu/pathology/features \
    --tcga-folds-csv ../cohort/folds_expanded.csv \
    --cptac-cohort ../cohort/cptac_cohort.csv \
    --cptac-features-dir "$CPTAC_FEATURES_DIR" \
    --config configs/virchow2_llm.yaml \
    --results-csv "$RESULTS_CSV"

echo "=== CPTAC PIPELINE DONE [$(date +%H:%M:%S)] ==="
