#!/bin/bash
# Architecture sweep (22 configs: 11 heads x {phikon_v2, virchow2}) on the
# expanded 348-patient (174 ILC / 174 IDC) cohort -- mirrors
# run_architecture_sweep_expanded.sh's uni2h/baseline_cnn sweep, but scoped
# to just the two new backbones so the already-completed 22 configs don't
# rerun. Runs CONCURRENTLY with path_expanded_ablation (the batch-size/
# SVM-kernel grid): training here runs on already-extracted frozen
# features, so it's a lightweight classifier head on top of a cached
# tensor, not foundation-model inference -- measured GPU usage for one such
# job is ~80% compute but only ~3GB/23GB memory and 1/8 CPU cores, so there
# is real headroom for a second job. Shared state (results_csv via flock,
# experiments.db via SQLite WAL, per-run-name checkpoint dirs) already
# tolerates concurrent writers by design.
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

for cfg in configs/phikon_v2_*.yaml configs/virchow2_*.yaml; do
    base=$(basename "$cfg")
    case "$base" in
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
