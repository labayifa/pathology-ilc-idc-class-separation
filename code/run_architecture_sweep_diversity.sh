#!/bin/bash
# Architecture sweep (44 configs: 11 heads x 4 backbones) on the full
# 348-patient TCGA cohort using Tier-2 diversity-selected tile features
# (features_dir set in configs/base.yaml -> features_diversity). Writes to
# results_diversity/ so nothing else is overwritten.
set -uo pipefail
cd "$(dirname "$0")"
source /opt/dlami/nvme/pathology/venv/bin/activate
source ~/.pathology_secrets.env

OVERRIDES=(
  --folds-csv ../cohort/folds_expanded.csv
  --results-csv ../results_diversity/results_summary.csv
  --db-path ../results_diversity/experiments.db
  --checkpoint-dir ../results_diversity/checkpoints
  --predictions-dir ../results_diversity/predictions
  --run-name-suffix _diversity
)

for cfg in configs/*.yaml; do
    base=$(basename "$cfg")
    case "$base" in
        base.yaml|ablation_svm_kernel.yaml|ablation_mlp_mil.yaml|ablation_batch_size.yaml) continue ;;
        *_llm.yaml)
            echo ">>> [$(date +%H:%M:%S)] $base (llm_classifier.py)"
            python3 llm_classifier.py --config "$cfg" "${OVERRIDES[@]}" || echo "!!! FAILED: $base"
            continue
            ;;
    esac
    echo ">>> [$(date +%H:%M:%S)] $base (train_evaluate.py)"
    python3 train_evaluate.py --config "$cfg" "${OVERRIDES[@]}" || echo "!!! FAILED: $base"
done

echo "=== ALL DONE [$(date +%H:%M:%S)] ==="
