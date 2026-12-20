#!/usr/bin/env bash
# Final overnight run: every method on every dataset, then plots.
# Usage: ./run_all.sh            (full datasets)
#        SUBSET=100000 ./run_all.sh   (quick check)
set -euo pipefail
cd "$(dirname "$0")"

DATASETS="${DATASETS:-sift glove agnews}"
SUBSET_ARG=${SUBSET:+--subset $SUBSET}
LOG=results/run_all_$(date +%Y%m%d_%H%M%S).log

./download_data.sh

{
  echo "== environment =="
  date; uname -a
  python -c "import faiss, numpy, platform; print('python', platform.python_version(), 'faiss', faiss.__version__, 'numpy', numpy.__version__)"
  for ds in $DATASETS; do
    for script in run_graph.py run_sqpq.py run_rabitq_binary.py; do
      echo "== $script $ds =="
      python "$script" --dataset "$ds" $SUBSET_ARG --threads 1 || echo "!! $script $ds failed"
    done
  done
  python plots.py
} 2>&1 | tee "$LOG"
