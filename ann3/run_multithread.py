"""Multi-threaded QPS at one recall level (owner: A in the plan; written by C).

For each dataset and method, reads the single-thread results in results/
(graph.csv, sqpq.csv, rabitq_binary.csv) and picks the cheapest configuration
that reaches recall@10 >= --recall (default 0.95): the one with the highest
single-thread QPS. It rebuilds that index exactly as the original script did
and measures it twice in the same process: with 1 thread and with --threads
(default: the number of physical cores). Both rows go to results/multithread.csv,
so the speedup is measured on identical code.

Re-ranking: rerank.Reranker re-scores the candidates in a Python loop, one query
at a time, so it cannot use more than one core. This script uses
ParallelReranker, which gives the same results (checked on every config, see
the "check" line) but re-scores a batch of queries at once with numpy, split
over a thread pool. In the 1-thread rows it runs with one worker.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import psutil

from common import (RESULTS_DIR, faiss_metric, index_size_mb, load_dataset, measure_build,
                    measure_search, recall_at_k, save_row)
from rerank import Reranker
from run_rabitq_binary import EncodedSearcher, SignBinarizer, inner_index

SOURCES = ["graph.csv", "sqpq.csv", "rabitq_binary.csv"]
TRAIN_MAX = 200_000   # same training sample as run_sqpq.py and run_rabitq_binary.py
K = 10


def parse_params(s):
    """'nlist=1024;m=16' -> {'nlist': '1024', 'm': '16'}."""
    if not isinstance(s, str) or not s:
        return {}
    return dict(kv.split("=", 1) for kv in s.split(";"))


# --------------------------------------------------------------------------
# Re-ranking that uses several cores
# --------------------------------------------------------------------------

class ParallelReranker:
    """Same results as rerank.Reranker, but re-scores many queries at once."""

    def __init__(self, index, base, metric, rerank_k, threads, encode=None, chunk=64):
        self.index, self.base, self.metric = index, base, metric
        self.rerank_k, self.encode, self.chunk = rerank_k, encode, chunk
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None

    def _rescore(self, x, cand, k, I, D, lo, hi):
        c = cand[lo:hi]
        valid = c >= 0
        cc = np.where(valid, c, 0)
        v = self.base[cc]                                   # (b, rerank_k, d)
        q = x[lo:hi, None, :]
        if self.metric == "l2":
            s = ((v - q) ** 2).sum(-1)
        else:
            s = -(v * q).sum(-1)                            # sort ascending
        s[~valid] = np.inf
        kk = min(k, s.shape[1])
        part = np.argpartition(s, kk - 1, axis=1)[:, :kk]
        ps = np.take_along_axis(s, part, 1)
        order = np.take_along_axis(part, np.argsort(ps, axis=1), 1)
        ids = np.take_along_axis(cc, order, 1)
        sc = np.take_along_axis(s, order, 1)
        ids[~np.isfinite(sc)] = -1
        I[lo:hi, :kk] = ids
        D[lo:hi, :kk] = sc if self.metric == "l2" else -sc

    def search(self, x, k):
        q = self.encode(x) if self.encode else x
        _, cand = self.index.search(q, self.rerank_k)
        nq = len(x)
        I = np.full((nq, k), -1, dtype="int64")
        D = np.full((nq, k), np.inf if self.metric == "l2" else -np.inf, dtype="float32")
        spans = [(lo, min(lo + self.chunk, nq)) for lo in range(0, nq, self.chunk)]
        if self.pool is None or len(spans) == 1:
            for lo, hi in spans:
                self._rescore(x, cand, k, I, D, lo, hi)
        else:
            list(self.pool.map(lambda s: self._rescore(x, cand, k, I, D, *s), spans))
        return D, I


# --------------------------------------------------------------------------
# Rebuilding an index from its results row
# --------------------------------------------------------------------------

def make_index(row, base, train, metric):
    """Return (build_fn, apply_search_params, encode) for one results row."""
    d = base.shape[1]
    method, factory = row["method"], row["factory"]
    bp, sp = parse_params(row["build_params"]), parse_params(row["search_params"])
    fm = faiss_metric(metric)
    encode = None

    if method.startswith("Binary"):
        center = base.mean(axis=0) if bp.get("center") == "mean" else None
        encode = SignBinarizer(d, center)

        def build():
            idx = faiss.IndexBinaryFlat(encode.nbits)
            idx.add(encode(base))
            return idx
    elif method in ("Flat", "HNSW"):          # as in run_graph.py: no training
        def build():
            idx = faiss.index_factory(d, factory, fm)
            if "efConstruction" in bp:
                idx.hnsw.efConstruction = int(bp["efConstruction"])
            idx.add(base)
            return idx
    else:                                     # SQ, PQ, IVF-PQ, RaBitQ, IVF-RaBitQ
        def build():
            idx = faiss.index_factory(d, factory, fm)
            idx.train(train)
            idx.add(base)
            return idx

    def apply(idx):
        if "efSearch" in sp:
            idx.hnsw.efSearch = int(sp["efSearch"])
        if "nprobe" in sp:
            inner_index(idx).nprobe = int(sp["nprobe"])
        if "qb" in sp:
            inner_index(idx).qb = int(sp["qb"])

    return build, apply, encode


def pick_configs(results_dir, dataset, target):
    """Highest single-thread QPS row per method with recall10 >= target."""
    frames = [pd.read_csv(results_dir / f, keep_default_na=False) for f in SOURCES
              if (results_dir / f).exists()]
    df = pd.concat(frames, ignore_index=True)
    df = df[(df.dataset == dataset) & (df.threads.astype(int) == 1)]
    df = df.assign(recall10=df.recall10.astype(float), qps=df.qps.astype(float),
                   rerank_k=df.rerank_k.astype(int))
    picks, missed = [], []
    for method, g in df.groupby("method", sort=False):
        ok = g[g.recall10 >= target]
        if ok.empty:
            missed.append((method, g.recall10.max()))
        else:
            picks.append(ok.loc[ok.qps.idxmax()])
    return picks, missed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["sift", "glove", "agnews"])
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--recall", type=float, default=0.95, help="recall@10 target")
    p.add_argument("--threads", type=int, default=psutil.cpu_count(logical=False),
                   help="search threads (default: physical cores)")
    p.add_argument("--n-queries", type=int, default=1000)
    p.add_argument("--n-latency", type=int, default=None)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="where the single-thread CSVs are")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or RESULTS_DIR / "multithread.csv"
    print(f"faiss {faiss.__version__} | physical cores {psutil.cpu_count(logical=False)}, "
          f"logical {os.cpu_count()} | measuring threads=1 and threads={args.threads}")

    for dataset in args.datasets:
        picks, missed = pick_configs(args.results_dir, dataset, args.recall)
        for method, best in missed:
            print(f"{dataset:7s} {method:11s} never reaches recall {args.recall} "
                  f"(best {best:.3f}); skipped")
        if not picks:
            continue
        base, queries, gt, metric = load_dataset(dataset, args.subset)
        if args.n_queries:
            queries, gt = queries[: args.n_queries], gt[: args.n_queries]
        n = len(base)
        rng = np.random.default_rng(0)
        train = base if n <= TRAIN_MAX else base[np.sort(rng.choice(n, TRAIN_MAX, replace=False))]

        for row in picks:
            rk = int(row["rerank_k"])
            build, apply, encode = make_index(row, base, train, metric)
            index, build_s, rss = measure_build(build)
            apply(index)
            size_mb = index_size_mb(index)

            if rk:  # check that ParallelReranker matches rerank.Reranker
                faiss.omp_set_num_threads(1)
                _, I_ref = Reranker(index, base, metric, rk, encode=encode).search(queries, K)
                _, I_par = ParallelReranker(index, base, metric, rk, 1, encode).search(queries, K)
                r_ref, r_par = recall_at_k(I_ref, gt, K), recall_at_k(I_par, gt, K)
                same = float(np.mean(I_ref == I_par))
                print(f"  check: Reranker recall {r_ref:.4f}, ParallelReranker {r_par:.4f}, "
                      f"identical ids {same:.4f}", flush=True)
                if abs(r_ref - r_par) > 0.002:
                    raise SystemExit("ParallelReranker disagrees with rerank.Reranker")

            for threads in (1, args.threads):
                if rk:
                    searcher = ParallelReranker(index, base, metric, rk, threads, encode)
                elif encode is not None:
                    searcher = EncodedSearcher(index, encode)
                else:
                    searcher = index
                I, qps, p50, p95, p99 = measure_search(searcher, queries, K, threads,
                                                       args.n_latency)
                r = recall_at_k(I, gt, K)
                print(f"{dataset:7s} {row['method']:11s} {row['factory']:16s} "
                      f"{row['search_params']:18s} rerank={rk:<4} threads={threads:<3} "
                      f"recall={r:.3f} qps={qps:9.0f} (single-thread CSV: "
                      f"{float(row['qps']):.0f})", flush=True)
                save_row(out, dataset=dataset, method=row["method"], factory=row["factory"],
                         build_params=row["build_params"], search_params=row["search_params"],
                         rerank_k=rk, threads=threads, recall10=r, qps=qps, p50_ms=p50,
                         p95_ms=p95, p99_ms=p99, bytes_per_vector=row["bytes_per_vector"],
                         index_mb=size_mb, build_s=build_s, peak_rss_mb=rss)
            del index


if __name__ == "__main__":
    main()
