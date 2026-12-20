"""Owner: B. Re-ranking helper shared by run_sqpq.py and run_rabitq_binary.py.

A Reranker fetches `rerank_k` candidates from a compressed index, then
re-scores them exactly against the full-precision base vectors and keeps the
top k. It has the same .search(x, k) -> (D, I) interface as a FAISS index, so
common.measure_search times the full two-stage search.
"""

import numpy as np


class Reranker:
    def __init__(self, index, base, metric, rerank_k, encode=None):
        """encode: optional fn(queries) -> what `index` expects (e.g. binary codes)."""
        self.index, self.base, self.metric = index, base, metric
        self.rerank_k, self.encode = rerank_k, encode

    def search(self, x, k):
        q = self.encode(x) if self.encode else x
        _, cand = self.index.search(q, self.rerank_k)          # (nq, rerank_k)
        D = np.empty((len(x), k), dtype="float32")
        I = np.empty((len(x), k), dtype="int64")
        for i, (qi, ci) in enumerate(zip(x, cand)):
            ci = ci[ci >= 0]
            v = self.base[ci]
            if self.metric == "l2":
                s = ((v - qi) ** 2).sum(1)
                order = np.argsort(s)[:k]
            else:
                s = v @ qi
                order = np.argsort(-s)[:k]
            # TODO(B): pad if fewer than k candidates survive
            D[i, : len(order)], I[i, : len(order)] = s[order], ci[order]
        return D, I
