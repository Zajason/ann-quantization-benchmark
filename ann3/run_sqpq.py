"""Owner: B. Scalar quantization, PQ and IVF-PQ, with and without re-ranking.

Grid (d = dimension):
  SQ      : 'SQfp16', 'SQ8', 'SQ4'
  PQ      : 'PQ{m}', m in {d/8, d/4}, 8 bits per code
  IVF-PQ  : 'IVF{nlist},PQ{m}', nlist in {1024, 4096}, m = d/8,
            nprobe in {1, 4, 16, 64, 256}
m is rounded to the nearest divisor of d (glove, d=100: d/8 = 12.5 -> 10).
Every config runs without re-ranking (rerank_k=0) and with rerank_k in {20, 40, 80, 160},
PQ and IVF-PQ also with 320 (as in run_rabitq_binary.py). SQ stops at 160 because it
already reaches recall 0.999 there and is slow.

Each index is built once and reused for every nprobe and re-rank depth.
bytes_per_vector is the code size only: it excludes IVF ids, centroids and the
float vectors used for re-ranking. index_mb is the full serialized index.
"""

import faiss
import numpy as np

from common import (DATASETS, RESULTS_DIR, common_args, faiss_metric, fmt_params,
                    index_size_mb, load_dataset, measure_build, measure_search,
                    recall_at_k, save_row)
from rerank import Reranker

SQ_TYPES = ["SQfp16", "SQ8", "SQ4"]
PQ_DIVISORS = [8, 4]                   # m = d/8, d/4
NLIST = [1024, 4096]
NPROBE = [1, 4, 16, 64, 256]
RERANK_K = [0, 20, 40, 80, 160, 320]   # PQ and IVF-PQ; 0 = no re-ranking
RERANK_K_SQ = [0, 20, 40, 80, 160]     # SQ reaches recall 0.999 at 160 and is slow
TRAIN_MAX = 200_000                    # same training-set cap as run_rabitq_binary.py
K = 10


def nearest_divisor(d, target):
    """Divisor of d closest to target (the smaller one on a tie)."""
    return min((m for m in range(1, d + 1) if d % m == 0), key=lambda m: abs(m - target))


def configs(d):
    """Yield (method, factory, build_params, nprobes) for every index in the grid."""
    for sq in SQ_TYPES:
        yield "SQ", sq, fmt_params(qtype=sq[2:]), [None]
    for div in PQ_DIVISORS:
        m = nearest_divisor(d, d / div)
        yield "PQ", f"PQ{m}", fmt_params(m=m, nbits=8), [None]
    m = nearest_divisor(d, d / 8)
    for nlist in NLIST:
        yield ("IVF-PQ", f"IVF{nlist},PQ{m}", fmt_params(nlist=nlist, m=m, nbits=8), NPROBE)


def run_dataset(args, dataset, out):
    base, queries, gt, metric = load_dataset(dataset, args.subset)
    if args.n_queries:
        queries, gt = queries[: args.n_queries], gt[: args.n_queries]
    n, d = base.shape
    rng = np.random.default_rng(0)
    train = base if n <= TRAIN_MAX else base[np.sort(rng.choice(n, TRAIN_MAX, replace=False))]
    print(f"{dataset}: n={n} d={d} queries={len(queries)} metric={metric} "
          f"train={len(train)}", flush=True)

    for method, factory, build_params, nprobes in configs(d):
        def build():
            idx = faiss.index_factory(d, factory, faiss_metric(metric))
            idx.train(train)
            idx.add(base)
            return idx

        index, build_s, rss = measure_build(build, args.build_threads)
        size_mb = index_size_mb(index)
        for nprobe in nprobes:
            if nprobe is not None:
                index.nprobe = nprobe
            search_params = "" if nprobe is None else fmt_params(nprobe=nprobe)
            for rk in RERANK_K_SQ if method == "SQ" else RERANK_K:
                searcher = Reranker(index, base, metric, rk) if rk else index
                I, qps, p50, p95, p99 = measure_search(searcher, queries, K, args.threads,
                                                       args.n_latency)
                r = recall_at_k(I, gt, K)
                print(f"{dataset:7s} {factory:14s} {search_params:11s} rerank={rk:<4} "
                      f"recall={r:.3f} qps={qps:9.0f} p99={p99:.2f}ms", flush=True)
                save_row(out, dataset=dataset, method=method, factory=factory,
                         build_params=build_params, search_params=search_params, rerank_k=rk,
                         threads=args.threads, recall10=r, qps=qps, p50_ms=p50, p95_ms=p95,
                         p99_ms=p99, bytes_per_vector=index.code_size, index_mb=size_mb,
                         build_s=build_s, peak_rss_mb=rss)
        del index, searcher    # free them before the next build, or peak_rss_mb is too high


def main():
    p = common_args(__doc__)
    p.add_argument("--datasets", nargs="+", choices=[*DATASETS, "random"], default=None,
                   help="run several datasets in turn (default: the one in --dataset)")
    p.add_argument("--n-queries", type=int, default=1000,
                   help="use the first N test queries (plan: 1000); 0 = all")
    args = p.parse_args()
    out = args.out or RESULTS_DIR / "sqpq.csv"
    for dataset in args.datasets or [args.dataset]:
        run_dataset(args, dataset, out)


if __name__ == "__main__":
    main()
