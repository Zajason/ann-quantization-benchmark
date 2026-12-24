#!/usr/bin/env bash
# Final run: every method on every dataset, REPEATS times, then plots.
# Existing results/*.csv are first moved to results/old_<date and time>/.
# Usage: ./run_all.sh                            (full datasets, 5 repeats)
#        SUBSET=100000 REPEATS=1 ./run_all.sh    (quick check)
#        DATASETS="sift glove" ./run_all.sh      (only some datasets)
set -euo pipefail
cd "$(dirname "$0")"

DATASETS="${DATASETS:-sift glove agnews}"
SUBSET_ARG=${SUBSET:+--subset $SUBSET}
REPEATS="${REPEATS:-5}"
if ! [[ "$REPEATS" =~ ^[1-9][0-9]*$ ]]; then
  echo "REPEATS must be a positive integer, got '$REPEATS'" >&2
  exit 2
fi
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=results/run_all_$STAMP.log

now() { date '+%Y-%m-%d %H:%M:%S'; }

# The scripts append rows, so old rows must not stay in the CSVs of this run.
MOVED="no old CSVs to move"
shopt -s nullglob
old_csvs=(results/*.csv)
shopt -u nullglob
if (( ${#old_csvs[@]} )); then
  mkdir -p "results/old_$STAMP"
  mv -- "${old_csvs[@]}" "results/old_$STAMP/"
  MOVED="moved ${#old_csvs[@]} old CSVs to results/old_$STAMP/"
fi
echo "$MOVED"

./download_data.sh

{
  echo "== environment =="
  date; uname -a
  python -c "import faiss, numpy, platform; print('python', platform.python_version(), 'faiss', faiss.__version__, 'numpy', numpy.__version__)"
  echo "datasets: $DATASETS | subset: ${SUBSET:-none} | repeats: $REPEATS | $MOVED"

  failed=()
  for (( rep = 1; rep <= REPEATS; rep++ )); do
    for ds in $DATASETS; do
      for script in run_graph.py run_sqpq.py run_rabitq_binary.py; do
        label="repeat $rep/$REPEATS: $script $ds"
        echo "== $label | start $(now) =="
        if python "$script" --dataset "$ds" $SUBSET_ARG --threads 1; then
          echo "== $label | end $(now) =="
        else
          echo "!! $label | FAILED, end $(now)"
          failed+=("$label")
        fi
      done
    done
  done

  echo "== plots.py | start $(now) =="
  if python plots.py; then
    echo "== plots.py | end $(now) =="
  else
    echo "!! plots.py | FAILED, end $(now)"
    failed+=("plots.py")
  fi

  if (( ${#failed[@]} )); then
    echo "== ${#failed[@]} failed =="
    printf '  %s\n' "${failed[@]}"
    exit 1
  fi
  echo "== all scripts finished without errors =="
} 2>&1 | tee "$LOG"
