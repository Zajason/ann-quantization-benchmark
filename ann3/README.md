# ANN3: vector quantization vs. graph indexes (FAISS)

This project benchmarks exact Flat search, HNSW, SQ, PQ, IVF-PQ, RaBitQ, and binary quantization with re-ranking. It runs on SIFT1M, GloVe-100, and Yahoo Answers MiniLM-384 (VIBE), stored under the key `agnews`, and reports recall, QPS, tail latency, memory, and build cost.

## Quick start

```bash
pip install -r requirements.txt          # faiss-cpu 1.16.1 (includes RaBitQ)
python run_graph.py --dataset random     # works without any download
./download_data.sh                       # SIFT + GloVe + Yahoo Answers MiniLM-384 (VIBE, key agnews)
python run_sqpq.py --dataset sift --subset 100000
./run_all.sh                             # final overnight run, then plots
```

`run_all.sh` repeats everything `REPEATS` times (default 5) and first moves any existing `results/*.csv` into `results/old_<date and time>/`.

Docker (the final run uses this):

```bash
docker build -t ann3 .
docker run --rm -v "$PWD/data:/data" -v "$PWD/results:/app/results" ann3
```

Every script takes `--dataset {sift,glove,agnews,random}`, `--subset N`, `--threads` (search, default 1), `--build-threads` (default all cores), `--n-latency N` and `--out`.

## Layout and owners

| File | Owner | Purpose |
|---|---|---|
| `common.py` | A | Shared contract (see below) |
| `Dockerfile`, `requirements.txt`, `download_data.sh` | A | Environment and data |
| `run_graph.py` | A | Flat and HNSW |
| `run_sqpq.py` | B | SQ, PQ and IVF-PQ |
| `rerank.py` | B | Two-stage search: fetch `rerank_k` candidates, then re-score them exactly |
| `run_rabitq_binary.py` | C | RaBitQ, IVF-RaBitQ, and binary (Hamming) search with re-ranking |
| `run_all.sh`, `plots.py` | A | Overnight run and figures |
| `run_multithread.py` | A (written by C) | Multi-threaded QPS at recall 0.95 |
| `results/` | — | One CSV per script, plus `plots/` |

## The shared contract (`common.py`)

```python
load_dataset(name, subset=None) -> (base, queries, gt, metric)
recall_at_k(I, gt, k=10) -> float
measure_build(build_fn) -> (index, build_seconds, peak_rss_mb)
index_size_mb(index) -> float                    # via faiss.serialize_index
measure_search(index, queries, k=10, threads=1) -> (I, qps, p50_ms, p95_ms, p99_ms)
save_row(csv_path, **fields)                     # appends one row
```

- glove and agnews are L2-normalized and use inner product (`metric='ip'`). sift uses `'l2'`.
- `subset=N` keeps the first N base vectors and recomputes exact ground truth, which is cached in `data/`.
- `name='random'` returns synthetic data, so the code can be developed without any downloads.
- `qps` comes from one batched search. The latency percentiles come from a loop that searches one query at a time.
- `peak_rss_mb` is the peak memory of the whole process during the build, and it includes the loaded dataset.
- `measure_search` accepts anything that has `.search(x, k)`, so `rerank.Reranker` is timed end to end.
- Extra helpers (not part of the contract): `sweep()` builds one index and saves one row per search setting; `fmt_params()` and `common_args()`.

### Results columns (every CSV)

`dataset, method, factory, build_params, search_params, rerank_k, threads, recall10, qps, p50_ms, p95_ms, p99_ms, bytes_per_vector, index_mb, build_s, peak_rss_mb`

`save_row` rejects unknown columns, so every CSV keeps the same format.

## Datasets

| Name | Source | Dim | Metric |
|---|---|---|---|
| sift | ann-benchmarks `sift-128-euclidean.hdf5` | 128 | L2 |
| glove | ann-benchmarks `glove-100-angular.hdf5` | 100 | IP (normalized) |
| agnews | Yahoo Answers MiniLM-384: VIBE `yahoo-minilm-384-normalized.hdf5`, stored as `agnews.hdf5`. Base vectors: 677,305, queries: 1,000 | 384 | IP (normalized) |

## Decisions

- FAISS version: `faiss-cpu==1.16.1` (pip). It includes `IndexRaBitQ` and `IndexIVFRaBitQ`.
- Final overnight machine: **C's PC**. Intel Core i9-12900K (8 performance cores with hyper-threading plus 8 efficiency cores, 24 threads, 30 MB L3, AVX2 without AVX-512), 31 GB RAM, Ubuntu 26.04, Docker 29.1.3, Python 3.11.18 in the container, faiss 1.16.1 (`OPTIMIZE DD AVX2`). Full details are in `results/machine/`.
  - Search runs on 1 thread (`--threads 1`). The process is not pinned: on an otherwise idle machine, Linux schedules a single busy thread on a performance core (CPUs 0–15). Builds use all 24 threads.
- Nikolas's laptop results from before the final run are kept in `results/laptop_nikolas/`. `plots.py` reads only the top-level `results/*.csv`, so they are not mixed in with the final numbers.

## Section A: environment, Flat, HNSW

Needs Docker on Ubuntu (`sudo apt install docker.io`, then `sudo usermod -aG docker $USER` and log in again). From `ann3/`:

```bash
docker build -t ann3 .
docker run --rm -it --user $(id -u):$(id -g) \
  -v "$PWD:/app" -v "$PWD/data:/data" ann3 bash
```

`--user` makes files in `data/` and `results/` belong to you, not root. `-v "$PWD:/app"` mounts your working copy, so edits apply without a rebuild. Inside the container (`ANN3_DATA_DIR=/data`):

```bash
./download_data.sh                                     # sift, glove, agnews into /data; skips files already present
python run_graph.py --dataset random                   # no data needed
python run_graph.py --dataset sift --subset 100000     # first 100k vectors; ground truth cached in /data
```

`run_graph.py` runs Flat, then HNSW for M in {16, 32} × efConstruction in {100, 200}, sweeping efSearch 16–512. It appends rows to `results/graph.csv`, so delete that file before a clean run.

## Section B: SQ, PQ, IVF-PQ, re-ranking

```bash
python run_sqpq.py --datasets sift glove --subset 100000   # quick test
python run_sqpq.py --datasets sift glove agnews            # full datasets
```

Grid: `SQfp16`, `SQ8`, `SQ4`; `PQ{m}` with m ∈ {d/8, d/4}; `IVF{1024,4096},PQ{d/8}` (nprobe ∈ {1, 4, 16, 64, 256}). m is rounded to the nearest divisor of d, so glove (d=100) uses m = 10 and 25. PQ and IVF-PQ run with `rerank_k` ∈ {0, 20, 40, 80, 160, 320}, the same depths as in Section C, and SQ with {0, 20, 40, 80, 160}, because it already reaches recall 0.999 at 160 and is slow; 0 means no re-ranking. Each index is built once and reused for all search settings. Rows are appended to `results/sqpq.csv`, so delete that file before a clean run.

- `bytes_per_vector` is the **code size** only. It excludes IVF ids, centroids and the float vectors used for re-ranking. `index_mb` is the full serialized index.
- `build_s` is train + add time. Training uses a random sample of at most 200,000 base vectors (seed 0).
- `--n-queries` (default 1000) uses the first N test queries, as in the other scripts.

## Section C: RaBitQ and binary quantization

```bash
python run_rabitq_binary.py --dataset sift --subset 100000          # full grid, ~1 min
python run_rabitq_binary.py --dataset sift --methods binary --rerank-k 0,40   # quick partial run
```

Grid: `RR{d},RaBitQ` (qb ∈ {4, 8}); `RR{d},IVF{1024,4096},RaBitQ` (nprobe ∈ {1, 4, 16, 64, 256}, qb ∈ {4, 8}); binary sign codes with mean-centering (`Binary`) and without (`Binary-raw`). Every config runs with `rerank_k` ∈ {0, 20, 40, 80, 160, 320}, where 0 means no re-ranking. Each index is built once and reused for all search settings, so the script uses its own loop instead of `common.sweep`. Output goes to `results/rabitq_binary.csv`.

- `bytes_per_vector` is the **code size** only: 24 B for RaBitQ at d=128 (16 B of bits plus 8 B of factors) and d/8 for binary. `index_mb` is the full serialized index.
- `--n-queries` (default 1000) uses the first N test queries, as the plan specifies.
- IVF training uses a random sample of at most 200,000 base vectors (seed 0), the same cap as `run_sqpq.py`.
- **Rotation:** FAISS's RaBitQ does not rotate the vectors itself; `faiss/impl/RaBitQuantizer.h` says the random rotation must be done externally. The `RR{d}` prefix adds it, for the base vectors and the queries. The factory then returns an `IndexPreTransform`, so `nprobe`, `qb` and `code_size` are on the index inside it, which `inner_index(idx)` in `run_rabitq_binary.py` returns.

SIFT 100k sanity check (`results/test/rabitq_binary_sift_100k.csv`, best recall over search settings).

**The RaBitQ rows were measured without rotation** (factories `RaBitQ` and `IVF{nlist},RaBitQ`, before `RR{d}` was added) and need to be re-measured. The binary rows are not affected.

| Method | B/vec | rerank 0 | 40 | 160 | 320 |
|---|---|---|---|---|---|
| RaBitQ (no rotation) | 24 | 0.265 | 0.526 | 0.819 | 0.921 |
| IVF1024,RaBitQ (no rotation) | 24 | 0.471 | 0.806 | 0.970 | 0.991 |
| IVF4096,RaBitQ (no rotation) | 24 | 0.501 | 0.831 | 0.978 | 0.994 |
| Binary (centered) | 16 | 0.189 | 0.368 | 0.602 | 0.713 |
| Binary-raw (not centered) | 16 | 0.041 | 0.076 | 0.139 | 0.191 |

Without centering, SIFT's coordinates are all non-negative, so almost every sign bit is 1 and the codes carry almost no information. That is why centering matters.

### RaBitQ API in faiss-cpu 1.16.1 (checked 2026-12-23)

Factory strings that work (shown for d=128; without the `RR128` prefix they also build, but the vectors are not rotated):

| Factory | Class | Code size at d=128 | Notes |
|---|---|---|---|
| `RR128,RaBitQ` (= `RR128,RaBitQ1`) | `IndexRaBitQ` | 24 B (16 B of bits + 8 B of factors) | default qb=4 |
| `RR128,RaBitQ2`, `RR128,RaBitQ4`, `RR128,RaBitQ8` | `IndexRaBitQ` | 52 / 84 / 148 B | multi-bit (cut list) |
| `RR128,IVF{nlist},RaBitQ` | `IndexIVFRaBitQ` | 24 B + 8 B id | encodes residuals to the IVF centroid |
| `RR128,RaBitQfs`, `RR128,IVF{nlist},RaBitQfs` | `...RaBitQFastScan` | 24 B | FastScan (cut list), default qb=8 |
| `RR128,RaBitQ,Refine(Flat)` | `IndexRefine` | 24 B + 512 B floats | FAISS's built-in re-rank |

The Class column gives the RaBitQ index class; with `RR128`, it is wrapped in an `IndexPreTransform`. `RRot,RaBitQ` fails because `RRot` is not a valid FAISS factory string; the random rotation is `RR{d}`. `RR128,HNSW32,RaBitQ` builds, but it is on the cut list.

`qb` = bits used to quantize the **query**. `qb=0` keeps the query in float. Set it with `inner_index(idx).qb = 4` (works through `common.measure_search`), or per search with `faiss.RaBitQSearchParameters(qb=...)` / `faiss.IVFRaBitQSearchParameters(nprobe=..., qb=...)`, wrapped in `faiss.SearchParametersPreTransform(index_params=...)`. Both give identical results. `centered` in the search parameters had no effect in our tests.

SIFT 100k, 1 thread, recall@10. **Measured without rotation** (no `RR128` prefix), so these numbers need to be re-measured:

| Config | qb=0 (float) | qb=1 | qb=4 | qb=8 |
|---|---|---|---|---|
| `RaBitQ`, no re-rank | 0.235 / 1,056 QPS | 0.002 | 0.232 / 1,458 QPS | 0.235 / 971 QPS |
| `RaBitQ`, re-rank 160 | 0.818 | 0.031 | 0.813 | 0.818 |
| `IVF1024,RaBitQ` nprobe 64, no re-rank | 0.446 / 12,929 QPS | 0.080 | 0.437 / 16,157 QPS | 0.446 / 11,846 QPS |
| `IVF1024,RaBitQ` nprobe 64, re-rank 160 | 0.964 | 0.533 | 0.961 / 9,576 QPS | 0.964 / 7,946 QPS |
| `RaBitQ4` (4-bit), no re-rank | 0.825 | 0.825 | 0.824 | 0.825 |

Takeaways (from the measurements without rotation above):
- Testing qb in {4, 8} is right. qb=8 matches the float query. qb=4 loses at most 0.01 recall and is 20–50% faster. qb=1 is unusable.
- 1-bit RaBitQ needs re-ranking: recall without it is 0.24 (flat) and 0.45 (IVF). Flat RaBitQ reaches only 0.82 at depth 160, so the depth grid should go up to 320.
- IVF-RaBitQ beats flat RaBitQ at the same 1 bit/dim because it encodes residuals to the nearest centroid, not to the global mean.
- For `bytes_per_vector`, use the index's `code_size`, not the serialized size. The serialized size includes 8-byte ids and the centroids (37 B/vec for IVF1024 at 100k).

## Multi-threaded run (`run_multithread.py`)

Run it after the single-thread results exist in `results/`:

```bash
python run_multithread.py                       # all datasets, target recall 0.95
python run_multithread.py --datasets sift --subset 100000 --results-dir <dir with subset CSVs>
```

- For each dataset and method, the script reads `graph.csv`, `sqpq.csv` and `rabitq_binary.csv`, takes the median recall@10 and median QPS of each configuration over its repeated runs, and picks the configuration with the highest median QPS whose median recall@10 is ≥ 0.95. Methods that never reach 0.95 are skipped, and the script prints their best recall.
- It rebuilds that index the same way as the original script (same factory, parameters and training sample), then measures it in one process with 1 thread and with `--threads` (default: the number of physical cores, 16 on the final machine). Speedup = median QPS(16) / median QPS(1).
- **Repeats:** each index is built once and its timing is repeated `--repeats` times (default 5), alternating the thread counts (1, N, 1, N, ...) so that a slow change in the machine's speed affects both equally. Every repeat appends one row per thread count to `results/multithread.csv`. `build_s` and `peak_rss_mb` come from that one build, so they are the same in every repeat.
- **Existing CSV:** the script appends rows, so it stops at the start if the output CSV already exists. Move the file first, or choose another `--out`.
- **Re-ranking:** `rerank.Reranker` re-scores the candidates in a Python loop, one query at a time, so it cannot use more than one core. `run_multithread.py` uses `ParallelReranker` instead: it re-scores a batch of queries at once with numpy, split over a thread pool. For every re-ranked config, the script first checks that it returns the same ids as `Reranker`, and it stops if the recall differs by more than 0.002.

**Caveat: GloVe Flat on 1 thread.** In faiss 1.16.1 on the final machine, exact Flat search on one thread runs at about 11 GFLOP/s for every dimension below 128 (tested d = 96–120, random data). At d=128 and d=384 it runs at 120–138 GFLOP/s. With 16 threads, every dimension reaches 710–940 GFLOP/s. GloVe (d=100) is affected: its 1-thread Flat baseline (47 QPS in `graph.csv`) is about 10× slower than at d=128, and its 16-thread Flat speedup (53 → 3,463 QPS, about 65×) is inflated for the same reason. Any "N× faster than Flat" claim on GloVe should mention this. SIFT and Yahoo are not affected.

Results at recall ≥ 0.95 (`results/multithread.csv`; the RaBitQ rows were measured without rotation): the speedup from 1 to 16 threads ranges from 2× (IVF index on Yahoo) to 10× (SQ8 on GloVe). The low end is the cheapest searches (IVF, HNSW), where 1,000 queries take only milliseconds, so thread start-up costs dominate. Methods that never reach 0.95 are skipped: on GloVe that is every 1-bit method and IVF-PQ; on SIFT it is flat RaBitQ and binary.
