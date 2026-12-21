"""Owner: A. Baselines: exact Flat and HNSW (full-precision vectors)."""

import faiss

from common import RESULTS_DIR, common_args, faiss_metric, fmt_params, load_dataset, sweep

HNSW_M = [16, 32]
EF_CONSTRUCTION = [100, 200]
EF_SEARCH = [16, 32, 64, 128, 256, 512]


def main():
    args = common_args(__doc__).parse_args()
    out = args.out or RESULTS_DIR / "graph.csv"
    base, queries, gt, metric = load_dataset(args.dataset, args.subset)
    n, d = base.shape

    def build(factory, efc=None):
        def fn():
            idx = faiss.index_factory(d, factory, faiss_metric(metric))
            if efc:
                idx.hnsw.efConstruction = efc
            idx.add(base)
            return idx
        return fn

    sweep(args, out, queries, gt, n, method="Flat", factory="Flat", build_params="",
          build_fn=build("Flat"), search_cfgs=[("", lambda idx: None)])

    cfgs = [(fmt_params(efSearch=ef), lambda idx, ef=ef: setattr(idx.hnsw, "efSearch", ef))
            for ef in EF_SEARCH]
    for M in HNSW_M:
        factory = f"HNSW{M},Flat"
        for efc in EF_CONSTRUCTION:
            sweep(args, out, queries, gt, n, method="HNSW", factory=factory,
                  build_params=fmt_params(M=M, efConstruction=efc),
                  build_fn=build(factory, efc), search_cfgs=cfgs)


if __name__ == "__main__":
    main()
