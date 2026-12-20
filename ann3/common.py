"""Shared contract for the ANN3 benchmark.

Every run_*.py script uses only these helpers, so all results are measured
the same way and land in CSVs with identical columns (see COLUMNS).

Datasets are HDF5 files in $ANN3_DATA_DIR (default ./data) with the
ann-benchmarks layout: 'train' (base), 'test' (queries), 'neighbors' (gt).
Use name='random' to develop without any downloaded data.
"""

from __future__ import annotations

import csv
import os
import threading
import time
from pathlib import Path

import faiss
import numpy as np
import psutil

DATA_DIR = Path(os.environ.get("ANN3_DATA_DIR", Path(__file__).parent / "data"))
RESULTS_DIR = Path(__file__).parent / "results"

DATASETS = {
    # name: (file, metric, normalize)
    "sift": ("sift.hdf5", "l2", False),
    "glove": ("glove.hdf5", "ip", True),
    "agnews": ("agnews.hdf5", "ip", True),
}

COLUMNS = [
    "dataset", "method", "factory", "build_params", "search_params",
    "rerank_k", "threads", "recall10", "qps", "p50_ms", "p95_ms", "p99_ms",
    "bytes_per_vector", "index_mb", "build_s", "peak_rss_mb",
]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype="float32")
    faiss.normalize_L2(x)
    return x


def exact_ground_truth(base, queries, metric, k=100):
    """Brute-force top-k neighbours (used for subsets and random data)."""
    d = base.shape[1]
    index = faiss.IndexFlatL2(d) if metric == "l2" else faiss.IndexFlatIP(d)
    index.add(base)
    _, I = index.search(queries, k)
    return I


def load_dataset(name, subset=None):
    """Return (base, queries, gt, metric).

    name   : 'sift', 'glove', 'agnews' or 'random' (synthetic, for development)
    subset : if given, keep the first `subset` base vectors and recompute the
             ground truth exactly (cached next to the data file).
    glove and agnews are L2-normalised, so their metric is 'ip'.
    gt has shape (nq, >=10) with int64 ids into `base`.
    """
    if name == "random":
        rng = np.random.default_rng(0)
        n = subset or 100_000
        base = rng.standard_normal((n, 128), dtype="float32")
        queries = rng.standard_normal((1_000, 128), dtype="float32")
        return base, queries, exact_ground_truth(base, queries, "l2"), "l2"

    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)} or 'random'")

    import h5py

    fname, metric, normalize = DATASETS[name]
    path = DATA_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run ./download_data.sh")

    with h5py.File(path, "r") as f:
        base = np.asarray(f["train"][: subset or None], dtype="float32")
        queries = np.asarray(f["test"][:], dtype="float32")
        gt = None if subset else np.asarray(f["neighbors"][:], dtype="int64")

    if normalize:
        base, queries = _normalize(base), _normalize(queries)
    base, queries = np.ascontiguousarray(base), np.ascontiguousarray(queries)

    if subset:
        cache = DATA_DIR / f"{name}_gt_{subset}.npy"
        if cache.exists():
            gt = np.load(cache)
        else:
            gt = exact_ground_truth(base, queries, metric)
            np.save(cache, gt)

    return base, queries, gt, metric


def faiss_metric(metric):
    return faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def recall_at_k(I, gt, k=10):
    """Fraction of the true top-k found in the returned top-k (10-recall@10)."""
    I, gt = np.asarray(I)[:, :k], np.asarray(gt)[:, :k]
    hits = sum(len(np.intersect1d(a, b, assume_unique=False)) for a, b in zip(I, gt))
    return hits / (k * len(gt))


class _PeakRSS:
    """Samples this process's RSS in a background thread; reports the peak."""

    def __init__(self, interval=0.01):
        self.proc = psutil.Process()
        self.interval = interval
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def measure_build(build_fn, threads=None):
    """Run build_fn() -> index; return (index, build_seconds, peak_rss_mb).

    threads: OpenMP threads for the build (default: all cores). Builds use
    the same thread count for every method so build_s is comparable.

    peak_rss_mb is the peak resident memory of the whole process during the
    build (it includes the loaded dataset, which is the same for every method).
    """
    faiss.omp_set_num_threads(threads or os.cpu_count())
    with _PeakRSS() as mem:
        t0 = time.perf_counter()
        index = build_fn()
        build_s = time.perf_counter() - t0
    return index, build_s, mem.peak / 2**20


def index_size_mb(index):
    """Serialized size of a FAISS index in MiB (float or binary index)."""
    if isinstance(index, faiss.IndexBinary):
        buf = faiss.serialize_index_binary(index)
    else:
        buf = faiss.serialize_index(index)
    return buf.nbytes / 2**20


def measure_search(index, queries, k=10, threads=1, n_latency=None, warmup=50):
    """Return (I, qps, p50_ms, p95_ms, p99_ms).

    index     : anything with .search(x, k) -> (D, I): a FAISS index, or a
                wrapper such as a re-ranking searcher. Set search parameters
                (nprobe, efSearch, ...) on it before calling.
    qps       : throughput of one batched search over all queries.
    p50/95/99 : latency of a one-query-at-a-time loop over the first
                `n_latency` queries (default: all).
    """
    faiss.omp_set_num_threads(threads)
    queries = np.ascontiguousarray(queries)

    for q in queries[:warmup]:
        index.search(q[None, :], k)

    t0 = time.perf_counter()
    _, I = index.search(queries, k)
    qps = len(queries) / (time.perf_counter() - t0)

    lat = []
    for q in queries[: n_latency or len(queries)]:
        q = q[None, :]
        t0 = time.perf_counter()
        index.search(q, k)
        lat.append((time.perf_counter() - t0) * 1e3)
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    return I, qps, float(p50), float(p95), float(p99)


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

def save_row(csv_path, **fields):
    """Append one row with exactly COLUMNS to csv_path (header written once)."""
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown result columns: {sorted(unknown)}")
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    row = {c: fields.get(c, "") for c in COLUMNS}
    for c, v in row.items():
        if isinstance(v, float):
            row[c] = round(v, 4)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def fmt_params(**kw):
    """{'nlist': 1024, 'm': 32} -> 'nlist=1024;m=32' (for build/search_params)."""
    return ";".join(f"{k}={v}" for k, v in kw.items())


def common_args(description):
    """Shared CLI for all run_*.py scripts: --dataset, --subset, --threads, --out."""
    import argparse

    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", default="random", choices=[*DATASETS, "random"])
    p.add_argument("--subset", type=int, default=None, help="e.g. 100000 for quick tests")
    p.add_argument("--threads", type=int, default=1, help="search threads")
    p.add_argument("--build-threads", type=int, default=None, help="default: all cores")
    p.add_argument("--n-latency", type=int, default=None,
                   help="queries in the one-at-a-time latency loop (default: all)")
    p.add_argument("--out", default=None, help="CSV path (default: results/<script>.csv)")
    return p


def sweep(args, out, queries, gt, n, *, method, factory, build_params, build_fn,
          search_cfgs, rerank_k=0, wrap=None):
    """Build one index, then measure and save one row per search config.

    search_cfgs : list of (search_params_str, apply_fn) where apply_fn(index)
                  sets nprobe / efSearch / ... on the built index.
    wrap        : optional fn(index) -> searcher (e.g. a re-ranker) used for
                  searching; size and build time are still the index's own.
    """
    index, build_s, rss = measure_build(build_fn, args.build_threads)
    size = index_size_mb(index)
    searcher = wrap(index) if wrap else index
    for search_params, apply in search_cfgs:
        apply(index)
        I, qps, p50, p95, p99 = measure_search(searcher, queries, 10, args.threads,
                                               args.n_latency)
        r = recall_at_k(I, gt)
        print(f"{args.dataset:7s} {factory:18s} {search_params:16s} rerank={rerank_k:<4} "
              f"recall={r:.3f} qps={qps:8.0f} p99={p99:.2f}ms")
        save_row(out, dataset=args.dataset, method=method, factory=factory,
                 build_params=build_params, search_params=search_params, rerank_k=rerank_k,
                 threads=args.threads, recall10=r, qps=qps, p50_ms=p50, p95_ms=p95,
                 p99_ms=p99, bytes_per_vector=size * 2**20 / n, index_mb=size,
                 build_s=build_s, peak_rss_mb=rss)
    return index
