"""Owner: C. RaBitQ (flat and IVF) and binary (sign-bit) quantization, with and without re-ranking.

Grid (from the team plan):
  RaBitQ      : factory 'RR{d},RaBitQ' (1 bit/dim), query bits qb in {4, 8}
  IVF-RaBitQ  : factory 'RR{d},IVF{nlist},RaBitQ', nlist in {1024, 4096},
                nprobe in {1, 4, 16, 64, 256}, qb in {4, 8}
  Binary      : sign(x - mean(base)) packed into bits, Hamming search with IndexBinaryFlat
  Binary-raw  : the same without subtracting the mean, to show why centering matters
Every config runs without re-ranking (rerank_k=0) and with rerank_k in {20, 40, 80, 160, 320},
using rerank.Reranker to re-score the candidates exactly on the float vectors.

FAISS's RaBitQ does not rotate the vectors itself (see faiss/impl/RaBitQuantizer.h),
so the factories start with RR{d}, a random rotation. They return an IndexPreTransform;
inner_index() gives access to the RaBitQ index inside it.

Each index is built once and reused for every search setting and re-rank depth.
bytes_per_vector is the code size only (RaBitQ: d/8 bytes of bits + 8 bytes of
correction factors; binary: d_pad/8). index_mb is the full serialized index.
"""

import faiss
import numpy as np

from common import (RESULTS_DIR, common_args, faiss_metric, fmt_params, index_size_mb,
                    load_dataset, measure_build, measure_search, recall_at_k, save_row)
from rerank import Reranker

NLIST = [1024, 4096]
NPROBE = [1, 4, 16, 64, 256]
QB = [4, 8]
RERANK_K = [0, 20, 40, 80, 160, 320]   # 0 = no re-ranking
TRAIN_MAX = 200_000                    # same training-set cap as run_sqpq.py
K = 10


def inner_index(idx):
    """Return the index inside an IndexPreTransform, or idx itself if it is not one.

    nprobe, qb and code_size live on the inner index. Train, add and search must go
    through the outer index, which applies the rotation.
    """
    idx = faiss.downcast_index(idx)
    if isinstance(idx, faiss.IndexPreTransform):
        return faiss.downcast_index(idx.index)
    return idx


# --------------------------------------------------------------------------
# Binary quantization
# --------------------------------------------------------------------------

class SignBinarizer:
    """x -> sign bits of (x - center), zero-padded to a multiple of 8 and packed.

    center=None gives the raw sign of each coordinate (no centering).
    """

    def __init__(self, d, center=None):
        self.d, self.nbits = d, ((d + 7) // 8) * 8
        self.center = None if center is None else center.astype("float32")

    def __call__(self, x):
        if self.center is not None:
            x = x - self.center
        bits = np.zeros((len(x), self.nbits), dtype=bool)
        bits[:, : self.d] = x > 0
        return np.packbits(bits, axis=1)


class EncodedSearcher:
    """Encodes the float queries, then searches the binary index (no re-ranking)."""

    def __init__(self, index, encode):
        self.index, self.encode = index, encode

    def search(self, x, k):
        return self.index.search(self.encode(x), k)


# --------------------------------------------------------------------------
# Measurement loop
# --------------------------------------------------------------------------

def run_config(args, out, base, queries, gt, metric, *, method, factory, build_params,
               build_fn, code_bytes, search_cfgs, encode=None):
    """Build once; for each search setting and re-rank depth, measure and save one row."""
    index, build_s, rss = measure_build(build_fn, args.build_threads)
    size_mb = index_size_mb(index)
    nbytes = code_bytes(index)
    for search_params, apply in search_cfgs:
        apply(index)
        for rk in args.rerank_k:
            if rk:
                searcher = Reranker(index, base, metric, rk, encode=encode)
            elif encode is not None:
                searcher = EncodedSearcher(index, encode)
            else:
                searcher = index
            I, qps, p50, p95, p99 = measure_search(searcher, queries, K, args.threads,
                                                   args.n_latency)
            r = recall_at_k(I, gt, K)
            print(f"{args.dataset:7s} {method:10s} {factory:16s} {search_params:18s} rerank={rk:<4} "
                  f"recall={r:.3f} qps={qps:9.0f} p99={p99:.2f}ms", flush=True)
            save_row(out, dataset=args.dataset, method=method, factory=factory,
                     build_params=build_params, search_params=search_params, rerank_k=rk,
                     threads=args.threads, recall10=r, qps=qps, p50_ms=p50, p95_ms=p95,
                     p99_ms=p99, bytes_per_vector=nbytes, index_mb=size_mb,
                     build_s=build_s, peak_rss_mb=rss)
    del index


def main():
    p = common_args(__doc__)
    p.add_argument("--n-queries", type=int, default=1000,
                   help="use the first N test queries (plan: 1000); 0 = all")
    p.add_argument("--methods", default="rabitq,ivf,binary",
                   help="comma list from {rabitq, ivf, binary}")
    p.add_argument("--rerank-k", default=",".join(map(str, RERANK_K)),
                   help="comma list of re-rank depths; 0 = no re-ranking")
    args = p.parse_args()
    args.rerank_k = [int(v) for v in args.rerank_k.split(",")]
    methods = set(args.methods.split(","))
    out = args.out or RESULTS_DIR / "rabitq_binary.csv"

    print(f"faiss {faiss.__version__} | compile options: {faiss.get_compile_options()}")
    print("RaBitQ search parameters:",
          [a for a in dir(faiss.IVFRaBitQSearchParameters) if not a.startswith("_")
           and a not in ("this", "thisown")])

    base, queries, gt, metric = load_dataset(args.dataset, args.subset)
    if args.n_queries:
        queries, gt = queries[: args.n_queries], gt[: args.n_queries]
    n, d = base.shape
    fm = faiss_metric(metric)
    rng = np.random.default_rng(0)
    train = base if n <= TRAIN_MAX else base[np.sort(rng.choice(n, TRAIN_MAX, replace=False))]
    print(f"{args.dataset}: n={n} d={d} queries={len(queries)} metric={metric} "
          f"train={len(train)}", flush=True)

    def build_factory(factory):
        def fn():
            idx = faiss.index_factory(d, factory, fm)
            idx.train(train)
            idx.add(base)
            return idx
        return fn

    def rabitq_code_bytes(idx):
        return inner_index(idx).code_size   # excludes IVF ids and centroids

    def set_qb(qb):
        return lambda idx: setattr(inner_index(idx), "qb", qb)

    def set_nprobe_qb(nprobe, qb):
        def apply(idx):
            inner = inner_index(idx)
            inner.nprobe, inner.qb = nprobe, qb
        return apply

    # ---- RaBitQ (flat) -------------------------------------------------
    if "rabitq" in methods:
        factory = f"RR{d},RaBitQ"
        run_config(args, out, base, queries, gt, metric,
                   method="RaBitQ", factory=factory, build_params=fmt_params(nbits=1),
                   build_fn=build_factory(factory), code_bytes=rabitq_code_bytes,
                   search_cfgs=[(fmt_params(qb=qb), set_qb(qb)) for qb in QB])

    # ---- IVF-RaBitQ ----------------------------------------------------
    if "ivf" in methods:
        for nlist in NLIST:
            factory = f"RR{d},IVF{nlist},RaBitQ"
            run_config(args, out, base, queries, gt, metric,
                       method="IVF-RaBitQ", factory=factory,
                       build_params=fmt_params(nlist=nlist, nbits=1),
                       build_fn=build_factory(factory), code_bytes=rabitq_code_bytes,
                       search_cfgs=[(fmt_params(nprobe=p_, qb=qb), set_nprobe_qb(p_, qb))
                                    for p_ in NPROBE for qb in QB])

    # ---- Binary (Hamming), with and without centering ------------------
    if "binary" in methods:
        mean = base.mean(axis=0)
        for method, center, label in [("Binary", mean, "mean"), ("Binary-raw", None, "none")]:
            enc = SignBinarizer(d, center)

            def build_binary(enc=enc):
                idx = faiss.IndexBinaryFlat(enc.nbits)
                idx.add(enc(base))
                return idx

            run_config(args, out, base, queries, gt, metric,
                       method=method, factory=f"BFlat{enc.nbits}",
                       build_params=fmt_params(center=label),
                       build_fn=build_binary, code_bytes=lambda idx: idx.code_size,
                       search_cfgs=[("", lambda idx: None)], encode=enc)


if __name__ == "__main__":
    main()
