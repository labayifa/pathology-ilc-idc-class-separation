#!/bin/bash
# Reordered ablation queue, expanded cohort: runs only the batch-size (48)
# and SVM-kernel (8) configs from the already-generated
# ablation_generated_expanded/ directory -- the dropout x epochs x optimizer
# x scheduler grid (144 configs, many days at the measured rate) is
# deliberately deferred to run_ablation_dropout_grid_expanded.sh, which runs
# last (lowest priority) so the new-backbone (Phikon-v2/Virchow2) sweep in
# run_additional_backbones_sweep.sh isn't stuck behind it. Reuses the
# tmux session name path_expanded_ablation on purpose: that script's own
# wait-loop already polls for this exact session name to end.
set -uo pipefail
cd "$(dirname "$0")"
source ~/pathology_venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com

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
        *batch_size*|*kernel*) configs+=("$cfg") ;;
    esac
done
echo "=== Priority ablation configs (batch-size + SVM-kernel): ${#configs[@]} [$(date +%H:%M:%S)] ==="

for cfg in "${configs[@]}"; do
    base=$(basename "$cfg" .yaml)
    # A finished fold deletes its `latest` checkpoint (train_evaluate.py's
    # finalize_checkpoints), so re-running an already-completed config can't
    # resume -- it silently retrains from scratch and appends a duplicate
    # row. Skip anything already in results_csv instead of wasting GPU time.
    if grep -q "^${base}_expanded," "$RESULTS_CSV" 2>/dev/null; then
        echo "--- [$(date +%H:%M:%S)] skipping $base (already in $RESULTS_CSV)"
        continue
    fi
    echo ">>> [$(date +%H:%M:%S)] $(basename "$cfg")"
    python3 train_evaluate.py --config "$cfg" "${OVERRIDES[@]}" || echo "!!! FAILED: $(basename "$cfg")"
done

echo "=== PRIORITY ABLATION DONE [$(date +%H:%M:%S)] ==="
