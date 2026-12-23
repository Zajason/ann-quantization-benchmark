"""Owner: B. Re-ranking helper shared by run_sqpq.py and run_rabitq_binary.py.

A Reranker fetches `rerank_k` candidates from a compressed index, then
re-scores them exactly against the full-precision base vectors and keeps the
top k. It has the same .search(x, k) -> (D, I) interface as a FAISS index, so
common.measure_search times the full two-stage search.
"""

import numpy as np

from common import measure_search


class Reranker:
    def __init__(self, index, base, metric, rerank_k, encode=None):
        """encode: optional fn(queries) -> what `index` expects (e.g. binary codes)."""
        self.index, self.base, self.metric = index, base, metric
        self.rerank_k, self.encode = rerank_k, encode

    def search(self, x, k):
        q = self.encode(x) if self.encode else x
        _, cand = self.index.search(q, self.rerank_k)          # (nq, rerank_k)
        # Like FAISS, pad with id -1 if fewer than k candidates are found.
        D = np.full((len(x), k), np.inf if self.metric == "l2" else -np.inf, dtype="float32")
        I = np.full((len(x), k), -1, dtype="int64")
        for i, (qi, ci) in enumerate(zip(x, cand)):
            ci = ci[ci >= 0]
            v = self.base[ci]
            if self.metric == "l2":
                s = ((v - qi) ** 2).sum(1)
                order = np.argsort(s)[:k]
            else:
                s = v @ qi
                order = np.argsort(-s)[:k]
            D[i, : len(order)], I[i, : len(order)] = s[order], ci[order]
        return D, I


def search_with_rerank(index, base, queries, k=10, k_prime=40, metric="l2", threads=1):
    """Return (I, qps, p50_ms, p95_ms, p99_ms) for a search with exact re-ranking.

    Fetches k_prime candidates from `index`, re-scores them against the float
    `base` vectors (metric 'l2' or 'ip') and keeps the top k. The timings come
    from common.measure_search and cover both stages.
    k_prime == k skips re-ranking and measures the plain index search.
    """
    if metric not in ("l2", "ip"):
        raise ValueError(f"unknown metric {metric!r}; choose 'l2' or 'ip'")
    if k_prime < k:
        raise ValueError(f"k_prime ({k_prime}) must be >= k ({k})")
    searcher = index if k_prime == k else Reranker(index, base, metric, k_prime)
    return measure_search(searcher, queries, k, threads)
