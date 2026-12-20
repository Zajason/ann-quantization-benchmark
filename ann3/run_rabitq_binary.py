"""Owner: C. FAISS RaBitQ (flat and IVF) and binary quantization + re-ranking.

Skeleton: one working example of each; C extends grids and documents the
float-to-binary transform (sign of a seeded random rotation).
"""

import faiss
import numpy as np

from common import RESULTS_DIR, common_args, faiss_metric, fmt_params, load_dataset, sweep
from rerank import Reranker

NPROBE = [1, 4, 16, 64, 256]
RERANK_K = [0, 40, 100, 400]


class SignBinarizer:
    """x -> sign(R x) packed into bits, with a fixed seeded rotation R."""

    def __init__(self, d, seed=1234):
        self.R = faiss.RandomRotationMatrix(d, d)
        self.R.init(seed)

    def __call__(self, x):
        return np.packbits(self.R.apply(np.ascontiguousarray(x)) > 0, axis=1)


def main():
    args = common_args(__doc__).parse_args()
    out = args.out or RESULTS_DIR / "rabitq_binary.csv"
    base, queries, gt, metric = load_dataset(args.dataset, args.subset)
    n, d = base.shape
    none = [("", lambda idx: None)]

    # ---- RaBitQ --------------------------------------------------------
    def build_rabitq(factory):
        def fn():
            idx = faiss.index_factory(d, factory, faiss_metric(metric))
            idx.train(base)
            idx.add(base)
            return idx
        return fn

    # TODO(C): check RaBitQ factory strings / qb parameter in the pinned FAISS.
    for method, factory, bp, cfgs in [
        ("RaBitQ", "RaBitQ", "", none),
        ("IVF-RaBitQ", "IVF1024,RaBitQ", fmt_params(nlist=1024),
         [(fmt_params(nprobe=p), lambda idx, p=p: setattr(idx, "nprobe", p)) for p in NPROBE]),
    ]:
        for rk in RERANK_K:
            wrap = (lambda idx, rk=rk: Reranker(idx, base, metric, rk)) if rk else None
            sweep(args, out, queries, gt, n, method=method, factory=factory, build_params=bp,
                  build_fn=build_rabitq(factory), search_cfgs=cfgs, rerank_k=rk, wrap=wrap)

    # ---- Binary (Hamming) + re-ranking --------------------------------
    binarize = SignBinarizer(d)
    nbits = ((d + 7) // 8) * 8

    def build_binary():
        idx = faiss.IndexBinaryFlat(nbits)
        idx.add(binarize(base))
        return idx

    for rk in RERANK_K[1:]:   # binary without re-ranking is not meaningful for recall
        sweep(args, out, queries, gt, n, method="Binary", factory=f"BFlat{nbits}",
              build_params=fmt_params(rotation="random", seed=1234), build_fn=build_binary,
              search_cfgs=none, rerank_k=rk,
              wrap=lambda idx, rk=rk: Reranker(idx, base, metric, rk, encode=binarize))


if __name__ == "__main__":
    main()
