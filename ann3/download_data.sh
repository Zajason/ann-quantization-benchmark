#!/usr/bin/env bash
# Downloads the benchmark datasets into $ANN3_DATA_DIR (default: ./data).
# SIFT and GloVe come from ann-benchmarks (HDF5 with train/test/neighbors).
# agnews: VIBE yahoo-minilm-384-normalized (Yahoo Answers, MiniLM, 384-d, IP), saved
# as agnews.hdf5. Override with AGNEWS_URL=... to use another file (same layout).
set -euo pipefail

DATA_DIR="${ANN3_DATA_DIR:-$(dirname "$0")/data}"
mkdir -p "$DATA_DIR"

fetch() {
  local url="$1" out="$2"
  if [[ -s "$DATA_DIR/$out" ]]; then
    echo "[skip] $out already present"
  else
    echo "[get ] $url"
    curl -fL --retry 3 -o "$DATA_DIR/$out.part" "$url"
    mv "$DATA_DIR/$out.part" "$DATA_DIR/$out"
  fi
}

fetch "http://ann-benchmarks.com/sift-128-euclidean.hdf5" sift.hdf5
fetch "http://ann-benchmarks.com/glove-100-angular.hdf5"  glove.hdf5

AGNEWS_URL="${AGNEWS_URL:-https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/yahoo-minilm-384-normalized.hdf5}"
fetch "$AGNEWS_URL" agnews.hdf5

echo "Checksums:"
( cd "$DATA_DIR" && shasum -a 256 *.hdf5 2>/dev/null || sha256sum *.hdf5 )
