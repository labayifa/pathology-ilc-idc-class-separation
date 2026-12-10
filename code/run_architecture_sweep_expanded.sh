#!/bin/bash
# Architecture sweep (25 configs, no ablation grid) on the expanded
# 348-patient (174 ILC / 174 IDC) cohort. Writes to results_expanded/ so
# the original 109-patient paper results (results/) are left untouched.
set -uo pipefail
cd "$(dirname "$0")"
source ~/pathology_venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com

OVERRIDES=(
  --folds-csv ../cohort/folds_expanded.csv
  --results-csv ../results_expanded/results_summary.csv
  --db-path ../results_expanded/experiments.db
  --checkpoint-dir ../results_expanded/checkpoints
  --predictions-dir ../results_expanded/predictions
  --run-name-suffix _expanded
)

for cfg in configs/*.yaml; do
    base=$(basename "$cfg")
    case "$base" in
        base.yaml|ablation_svm_kernel.yaml|ablation_mlp_mil.yaml) continue ;;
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
