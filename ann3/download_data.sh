#!/usr/bin/env bash
# Downloads the benchmark datasets into $ANN3_DATA_DIR (default: ./data).
# SIFT and GloVe come from ann-benchmarks (HDF5 with train/test/neighbors).
# AG News: set AGNEWS_URL to the agreed HDF5 file (same layout) before running.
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

if [[ -n "${AGNEWS_URL:-}" ]]; then
  fetch "$AGNEWS_URL" agnews.hdf5
else
  echo "[todo] AGNEWS_URL not set; skipping agnews (see README, 'Datasets')."
fi

echo "Checksums:"
( cd "$DATA_DIR" && shasum -a 256 *.hdf5 2>/dev/null || sha256sum *.hdf5 )
