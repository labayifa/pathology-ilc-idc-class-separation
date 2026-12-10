#!/bin/bash
# Parallel version of run_architecture_sweep_diversity.sh: several configs
# concurrently on one GPU (these are tiny heads over pre-extracted frozen
# features -- no backbone forward pass, GPU/CPU utilization per run is low).
# Idempotent: configs already present in results_diversity/results_summary.csv
# are skipped, so re-running after a partial/killed sweep only does the rest.
#
# Usage: ./run_architecture_sweep_diversity_parallel.sh [concurrency, default 8]
set -uo pipefail
cd "$(dirname "$0")"
source /opt/dlami/nvme/pathology/venv/bin/activate
source ~/.pathology_secrets.env

CONCURRENCY="${1:-8}"
RESULTS_CSV="../results_diversity/results_summary.csv"
mkdir -p ../logs_diversity ../results_diversity

# NOT a bash array -- xargs/bash -c spawns a genuinely new process per job,
# which does not inherit shell arrays (export can't carry them); a plain
# exported string that word-splits on the spaces below works everywhere.
export OVERRIDES_STR="--folds-csv ../cohort/folds_expanded.csv --results-csv ${RESULTS_CSV} --db-path ../results_diversity/experiments.db --checkpoint-dir ../results_diversity/checkpoints --predictions-dir ../results_diversity/predictions --run-name-suffix _diversity"

run_name_of() {
    grep -m1 '^run_name:' "$1" | sed 's/run_name: *"\?\([^"]*\)"\?/\1/'
}

JOBLIST=$(mktemp)
for cfg in $(ls configs/*.yaml | shuf); do
    base=$(basename "$cfg")
    case "$base" in
        base.yaml|ablation_svm_kernel.yaml|ablation_mlp_mil.yaml|ablation_batch_size.yaml) continue ;;
        *_llm.yaml) entry="llm_classifier.py" ;;
        *) entry="train_evaluate.py" ;;
    esac
    run_name="$(run_name_of "$cfg")_diversity"
    if [ -f "$RESULTS_CSV" ] && grep -q "^${run_name}," "$RESULTS_CSV"; then
        echo "skip (already done): $run_name"
        continue
    fi
    echo "${entry}::${cfg}" >> "$JOBLIST"
done

n_jobs=$(wc -l < "$JOBLIST")
echo "=== $n_jobs job(s) queued, concurrency=$CONCURRENCY ==="

run_one() {
    pair="$1"
    entry="${pair%%::*}"
    cfg="${pair##*::}"
    run_name="$(grep -m1 '^run_name:' "$cfg" | sed 's/run_name: *"\?\([^"]*\)"\?/\1/')_diversity"
    echo "[$(date +%H:%M:%S)] START $run_name ($entry)"
    python3 "$entry" --config "$cfg" $OVERRIDES_STR > "../logs_diversity/${run_name}.log" 2>&1
    status=$?
    if [ $status -eq 0 ]; then
        echo "[$(date +%H:%M:%S)] DONE  $run_name"
    else
        echo "[$(date +%H:%M:%S)] FAILED $run_name (exit $status) -- see ../logs_diversity/${run_name}.log"
    fi
}
export -f run_one

cat "$JOBLIST" | xargs -P "$CONCURRENCY" -I{} bash -c 'run_one "$@"' _ {}
rm -f "$JOBLIST"
echo "=== ALL DONE [$(date +%H:%M:%S)] ==="
