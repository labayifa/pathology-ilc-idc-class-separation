#!/bin/bash
# Ablation grids (dropout x epochs x optimizer x scheduler, SVM kernels, and
# the new batch_size grid) on the expanded 348-patient cohort. Waits for the
# architecture sweep (run_architecture_sweep_expanded.sh, tmux session
# path_expanded_sweep) to finish first -- one GPU, so the two phases run
# sequentially, not concurrently. Writes generated configs to
# ablation_generated_expanded/ and results to results_expanded/, leaving the
# original 109-patient sweep's ablation_generated/ and results/ untouched.
set -uo pipefail
cd "$(dirname "$0")"
source ~/pathology_venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com

while tmux has-session -t path_expanded_sweep 2>/dev/null; do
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

echo "=== Regenerating ablation configs (expanded cohort) [$(date +%H:%M:%S)] ==="
python3 run_ablation.py --grid configs/ablation_svm_kernel.yaml --out-dir "$OUT_DIR" --dry-run "${OVERRIDES[@]}"
python3 run_ablation.py --grid configs/ablation_mlp_mil.yaml --out-dir "$OUT_DIR" --dry-run "${OVERRIDES[@]}"
python3 run_ablation.py --grid configs/ablation_batch_size.yaml --out-dir "$OUT_DIR" --dry-run "${OVERRIDES[@]}"

echo "=== Running ablation grid (expanded cohort, $(ls "$OUT_DIR"/*.yaml | wc -l) configs) ==="
for cfg in "$OUT_DIR"/*.yaml; do
    echo ">>> [$(date +%H:%M:%S)] $(basename "$cfg")"
    python3 train_evaluate.py --config "$cfg" "${OVERRIDES[@]}" || echo "!!! FAILED: $(basename "$cfg")"
done

echo "=== ALL DONE [$(date +%H:%M:%S)] ==="
