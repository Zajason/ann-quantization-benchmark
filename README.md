# Vector quantization vs. graph indexes for nearest neighbor search

Term project ANN3, Information Management Systems, NTUA, group 19.

We compare the main index types of [FAISS](https://github.com/facebookresearch/faiss) on one CPU: exact Flat search, HNSW, SQ, PQ, IVF-PQ, RaBitQ, IVF-RaBitQ and binary quantization, with and without exact re-ranking. We measure recall@10, queries per second (QPS), tail latency, memory and build time on SIFT1M, GloVe-100 and Yahoo Answers MiniLM-384.

## Where to start

- [`ann3/README.md`](ann3/README.md): full instructions, including how to reproduce every result
- [`ann3/results/`](ann3/results): final measurements, figures and tables
- [`ann3/ai_log/`](ann3/ai_log): how we used AI tools

## Quick demo

Needs only Docker. The download is about 2 GB.

```bash
cd ann3
docker build -t ann3 .
mkdir -p data
docker run --rm --user $(id -u):$(id -g) -v "$PWD/data:/data" ann3 ./download_data.sh
docker run --rm --user $(id -u):$(id -g) -v "$PWD/data:/data" ann3 python demo.py
```

## Main result

QPS on one thread at recall@10 = 0.95, with the index size in parentheses. The IVF indexes use exact re-ranking, which also needs the original vectors.

| Index | SIFT1M | GloVe-100 | Yahoo MiniLM-384 |
|---|---|---|---|
| Flat (exact) | 460 (488 MiB) | 47 (451 MiB) | 274 (992 MiB) |
| HNSW | 11,379 (626 MiB) | 1,303 (759 MiB) | 7,029 (1,085 MiB) |
| IVF-PQ | 5,428 (25 MiB) | not reached | 5,340 (43 MiB) |
| IVF-RaBitQ | 5,155 (33 MiB) | not reached | 4,553 (48 MiB) |

![Recall@10 versus QPS on SIFT1M](ann3/results/plots/recall_qps_sift.png)
