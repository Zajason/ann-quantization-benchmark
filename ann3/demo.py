"""Live demo: builds a few indexes on part of a dataset and compares them in one table.

  python demo.py                                  SIFT, first 100,000 vectors
  python demo.py --nprobe 4 --rerank 0            change the search settings and compare
  python demo.py --methods Flat,IVF-PQ --ef 256   only some methods
  python demo.py --dataset random                 without any download

The indexes are built once and kept in $ANN3_DATA_DIR/demo_<dataset>_<subset>/, so the first
run takes the longest. Delete that folder to build them again in front of the audience.
Nothing is written to results/. The numbers are for a live comparison on this machine;
the numbers in the report come from the full datasets on the final machine.
"""

import argparse
import os
import time

import faiss

from common import (DATA_DIR, DATASETS, faiss_metric, index_size_mb,
                    load_dataset, measure_build, measure_search, recall_at_k)
from rerank import Reranker
from run_rabitq_binary import EncodedSearcher, SignBinarizer, inner_index
from run_sqpq import nearest_divisor

K = 10


def factories(d):
    """method -> (factory string, does it use --rerank?)"""
    m = nearest_divisor(d, d / 8)
    return {
        "Flat": ("Flat", False),
        "HNSW": ("HNSW32,Flat", False),
        "SQ8": ("SQ8", False),
        "PQ": (f"PQ{m}", True),
        "IVF-PQ": (f"IVF1024,PQ{m}", True),
        "IVF-RaBitQ": (f"RR{d},IVF1024,RaBitQ", True),
        "Binary": ("binary", True),
    }


def get_index(path, factory, base, metric, encode):
    """Load the index from path, or build and save it. Returns (index, build seconds or None)."""
    binary = factory == "binary"
    if path.exists():
        return (faiss.read_index_binary if binary else faiss.read_index)(str(path)), None

    def build():
        if binary:
            idx = faiss.IndexBinaryFlat(encode.nbits)
            idx.add(encode(base))
            return idx
        idx = faiss.index_factory(base.shape[1], factory, faiss_metric(metric))
        if factory.startswith("HNSW"):
            idx.hnsw.efConstruction = 200
        idx.train(base)
        idx.add(base)
        return idx

    index, seconds, _ = measure_build(build)
    path.parent.mkdir(parents=True, exist_ok=True)
    (faiss.write_index_binary if binary else faiss.write_index)(index, str(path))
    return index, seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sift", choices=[*DATASETS, "random"])
    ap.add_argument("--subset", type=int, default=100_000, help="base vectors to use")
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--methods", default="all", help="comma list, e.g. Flat,HNSW,IVF-PQ")
    ap.add_argument("--ef", type=int, default=64, help="efSearch of HNSW")
    ap.add_argument("--nprobe", type=int, default=64, help="lists visited by the IVF indexes")
    ap.add_argument("--rerank", type=int, default=80, help="candidates to re-rank, 0 = off")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if 0 < args.rerank < K:
        ap.error(f"--rerank must be 0 or at least {K}")

    t0 = time.perf_counter()
    faiss.omp_set_num_threads(os.cpu_count())
    base, queries, gt, metric = load_dataset(args.dataset, args.subset)
    queries, gt = queries[: args.n_queries], gt[: args.n_queries]
    n, d = base.shape
    table = factories(d)
    chosen = list(table) if args.methods == "all" else args.methods.split(",")
    unknown = [m for m in chosen if m not in table]
    if unknown:
        ap.error(f"unknown methods {unknown}; choose from {list(table)}")

    print(f"\n{args.dataset}: {n:,} vectors, {d} dimensions, metric {metric}, "
          f"{base.nbytes / 2**20:.0f} MiB as floats (loaded in {time.perf_counter() - t0:.1f} s)")
    print(f"{len(queries)} queries, {args.threads} thread(s) | efSearch={args.ef} "
          f"nprobe={args.nprobe} re-rank={args.rerank or 'off'}\n")
    print(f"{'method':<11} {'index':<22} {'build s':>8} {'MiB':>7} {'recall@10':>10} "
          f"{'QPS':>8} {'p50 ms':>7} {'p99 ms':>7}")
    print("-" * 87)

    encode = SignBinarizer(d, base.mean(axis=0))
    folder = DATA_DIR / f"demo_{args.dataset}_{n}"
    for method in chosen:
        factory, uses_rerank = table[method]
        file = folder / (factory.replace(",", "_") + ".index")
        index, build_s = get_index(file, factory, base, metric, encode)
        enc = encode if method == "Binary" else None
        if method == "HNSW":
            index.hnsw.efSearch = args.ef
        elif method.startswith("IVF"):
            inner_index(index).nprobe = args.nprobe
        searcher = index
        if uses_rerank and args.rerank:
            searcher = Reranker(index, base, metric, args.rerank, encode=enc)
        elif enc:
            searcher = EncodedSearcher(index, enc)
        I, qps, p50, _, p99 = measure_search(searcher, queries, K, args.threads)
        built = f"{build_s:.1f}" if build_s is not None else "saved"
        name = f"BFlat{encode.nbits}" if method == "Binary" else factory
        print(f"{method:<11} {name:<22} {built:>8} {index_size_mb(index):>7.1f} "
              f"{recall_at_k(I, gt, K):>10.3f} {qps:>8,.0f} {p50:>7.2f} {p99:>7.2f}", flush=True)
        del index, searcher
    print("\nMiB is the index only. Re-ranking also needs the original vectors.")


if __name__ == "__main__":
    main()
