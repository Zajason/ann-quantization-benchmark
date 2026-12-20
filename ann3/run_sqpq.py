"""Owner: B. Scalar quantization, PQ and IVF-PQ, with and without re-ranking.

Skeleton: one working example of each family; B extends the parameter grids.
"""

import faiss

from common import RESULTS_DIR, common_args, faiss_metric, fmt_params, load_dataset, sweep
from rerank import Reranker

NPROBE = [1, 4, 16, 64, 256]
RERANK_K = [0, 40, 100]   # 0 = no re-ranking


def main():
    args = common_args(__doc__).parse_args()
    out = args.out or RESULTS_DIR / "sqpq.csv"
    base, queries, gt, metric = load_dataset(args.dataset, args.subset)
    n, d = base.shape

    def build(factory):
        def fn():
            idx = faiss.index_factory(d, factory, faiss_metric(metric))
            idx.train(base)
            idx.add(base)
            return idx
        return fn

    none = [("", lambda idx: None)]

    # TODO(B): grids for SQ4/SQ8/SQfp16, PQ m in {16,32} (sift) / {10,20} (glove), nbits.
    for method, factory, bp, cfgs in [
        ("SQ", "SQ8", fmt_params(qtype="QT_8bit"), none),
        ("PQ", f"PQ{d // 4}", fmt_params(m=d // 4, nbits=8), none),
        ("IVF-PQ", f"IVF1024,PQ{d // 4}", fmt_params(nlist=1024, m=d // 4),
         [(fmt_params(nprobe=p), lambda idx, p=p: setattr(idx, "nprobe", p)) for p in NPROBE]),
    ]:
        for rk in RERANK_K:
            wrap = (lambda idx, rk=rk: Reranker(idx, base, metric, rk)) if rk else None
            sweep(args, out, queries, gt, n, method=method, factory=factory, build_params=bp,
                  build_fn=build(factory), search_cfgs=cfgs, rerank_k=rk, wrap=wrap)
            # TODO(B): build once and reuse across rerank_k instead of rebuilding


if __name__ == "__main__":
    main()
