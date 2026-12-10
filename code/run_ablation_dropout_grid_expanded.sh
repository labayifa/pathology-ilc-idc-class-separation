#!/bin/bash
# Lowest-priority leftover: the dropout x epochs x optimizer x scheduler
# grid (144 configs) from ablation_generated_expanded/, deferred out of
# run_ablation_priority.sh. Waits for path_cptac (the new-backbone sweep,
# then the CPTAC-BRCA external-validation pipeline) to finish first, so
# this multi-day grid never blocks higher-priority work queued ahead of it.
set -uo pipefail
cd "$(dirname "$0")"
source ~/pathology_venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com

while tmux has-session -t path_cptac 2>/dev/null; do
    sleep 30
done

OUT_DIR=configs/ablation_generated_expanded
OVERRIDES=(
  --folds-csv ../cohort/folds_expanded.csv
  --results-csv ../results_expanded/results_summary.csv
  --db-path ../results_expanded/experiments.db
  --checkpoint-dir ../results_expanded/checkpoints
  --predictions-dir ../results_expanded/predictions
  --run-name-suffix _expanded
)

RESULTS_CSV=../results_expanded/results_summary.csv

configs=()
for cfg in "$OUT_DIR"/*.yaml; do
    base=$(basename "$cfg")
    case "$base" in
        *batch_size*|*kernel*) continue ;;
        *) configs+=("$cfg") ;;
    esac
done
echo "=== Dropout/optimizer/scheduler grid: ${#configs[@]} configs [$(date +%H:%M:%S)] ==="

for cfg in "${configs[@]}"; do
    base=$(basename "$cfg" .yaml)
    # See run_ablation_priority.sh -- a finished config can't resume (its
    # `latest` checkpoint is deleted), so skip anything already done instead
    # of silently retraining a duplicate.
    if grep -q "^${base}_expanded," "$RESULTS_CSV" 2>/dev/null; then
        echo "--- [$(date +%H:%M:%S)] skipping $base (already in $RESULTS_CSV)"
        continue
    fi
    echo ">>> [$(date +%H:%M:%S)] $(basename "$cfg")"
    python3 train_evaluate.py --config "$cfg" "${OVERRIDES[@]}" || echo "!!! FAILED: $(basename "$cfg")"
done

echo "=== ALL DONE [$(date +%H:%M:%S)] ==="
