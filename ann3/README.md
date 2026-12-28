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

## Reproduce the results

Run all commands from `ann3/`. They need only Docker. `--user` makes the new files belong to you, not root.

**a) Build the image, download the datasets and check them.** The download is about 2 GB, and files that are already in `data/` are skipped.

```bash
docker build -t ann3 .
mkdir -p data
docker run --rm --user $(id -u):$(id -g) -v "$PWD/data:/data" ann3 ./download_data.sh
(cd data && sha256sum -c ../checksums.txt)      # must print OK for all three files
```

**b) Figures and tables from the CSVs in the repo.** This needs no datasets and no new measurements. `$PWD` is mounted on `/app` because the image does not contain the CSVs. Run `plots.py` first, because `make_tables.py` reads the CSVs it writes. Matplotlib may print a warning about its cache directory, which is harmless.

```bash
docker run --rm --user $(id -u):$(id -g) -v "$PWD:/app" ann3 python plots.py
docker run --rm --user $(id -u):$(id -g) -v "$PWD:/app" ann3 python make_tables.py
```

**c) Short check of the benchmark.** This runs every method once on the first 100,000 SIFT vectors. The results go to a new empty folder, `repro/`, so the final CSVs in `results/` stay untouched.

```bash
mkdir repro
docker run --rm --user $(id -u):$(id -g) \
  -e DATASETS=sift -e SUBSET=100000 -e REPEATS=1 \
  -v "$PWD/data:/data" -v "$PWD/repro:/app/results" ann3
wc -l repro/graph.csv repro/sqpq.csv repro/rabitq_binary.csv
```

Expected line counts, including the header: `graph.csv` 26, `sqpq.csv` 88, `rabitq_binary.csv` 145. Do not run `make_tables.py` on this folder: it needs all three datasets.

**d) Full run.** `run_all.sh`, the default command of the image, measures everything 5 times and takes about 11 hours on the final machine.

> **Warning:** `run_all.sh` first moves all existing `results/*.csv` to `results/old_<date and time>/`.

```bash
docker run --rm --user $(id -u):$(id -g) \
  -v "$PWD/data:/data" -v "$PWD/results:/app/results" ann3
docker run --rm --user $(id -u):$(id -g) \
  -v "$PWD/data:/data" -v "$PWD/results:/app/results" ann3 python run_multithread.py
docker run --rm --user $(id -u):$(id -g) -v "$PWD:/app" ann3 python plots.py
docker run --rm --user $(id -u):$(id -g) -v "$PWD:/app" ann3 python make_tables.py
```

`run_all.sh` already runs `plots.py` once, but `speedup_table.csv` needs `multithread.csv`, so run `plots.py` again after `run_multithread.py`.

**e) Demo.** `demo.py` builds seven indexes on the first 100,000 SIFT vectors and compares them in one table. It saves the indexes in `data/demo_sift_100000/`, so later runs start faster. It writes nothing to `results/`.

```bash
docker run --rm --user $(id -u):$(id -g) -v "$PWD/data:/data" ann3 python demo.py
docker run --rm --user $(id -u):$(id -g) -v "$PWD/data:/data" ann3 \
  python demo.py --nprobe 4 --rerank 0          # fewer IVF lists, no re-ranking
```

### Which script makes which output

All paths are in `results/`. "Single-thread CSVs" means `graph.csv`, `sqpq.csv` and `rabitq_binary.csv`.

| Output | Shows | Script | Reads |
|---|---|---|---|
| `plots/recall_qps_<dataset>.png` | Recall vs. QPS | `plots.py` | Single-thread CSVs |
| `plots/recall_p99_<dataset>.png` | Recall vs. p99 latency | `plots.py` | Single-thread CSVs |
| `plots/rerank_depth_<dataset>.png` | Recall vs. re-ranking depth | `plots.py` | Single-thread CSVs |
| `plots/memory_recall_<dataset>.png` | Index size vs. best recall | `plots.py` | Single-thread CSVs |
| `equal_recall.csv` | QPS at recall 0.90 and 0.95 | `plots.py` | Single-thread CSVs |
| `build_table.csv` | Build time, index size and peak memory | `plots.py` | Single-thread CSVs |
| `speedup_table.csv` | QPS with 1 and 16 threads, and the speedup | `plots.py` | `multithread.csv` |
| `tables/*.tex` | LaTeX tables for the report | `make_tables.py` | `equal_recall.csv`, `build_table.csv`, `speedup_table.csv` and the single-thread CSVs |

## Random seeds

- **NumPy:** `default_rng(0)` draws the training sample (at most 200,000 base vectors) and generates the `random` dataset.
- **FAISS:** we keep the default seeds: 1234 for k-means (IVF and PQ training), 12345 for the HNSW levels and 12345 for the RaBitQ rotation (`RR{d}`).

## Layout and owners

| File | Owner | Purpose |
|---|---|---|
| `common.py` | Nikolas | Shared contract (see below) |
| `Dockerfile`, `requirements.txt`, `download_data.sh` | Nikolas | Environment and data |
| `checksums.txt` | Nikolas | SHA-256 checksums of the three dataset files |
| `run_graph.py` | Nikolas | Flat and HNSW |
| `run_sqpq.py` | Konstantinos | SQ, PQ and IVF-PQ |
| `rerank.py` | Konstantinos | Two-stage search: fetch `rerank_k` candidates, then re-score them exactly |
| `run_rabitq_binary.py` | Iasonas | RaBitQ, IVF-RaBitQ, and binary (Hamming) search with re-ranking |
| `run_all.sh`, `plots.py` | Nikolas | Overnight run and figures |
| `make_tables.py` | Nikolas | LaTeX tables for the report, from the final CSVs |
| `demo.py` | Nikolas | Live demo: builds a few indexes on part of a dataset and compares them |
| `run_multithread.py` | Nikolas (written by Iasonas) | Multi-threaded QPS at recall 0.95 |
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
- Final overnight machine: **Iasonas's PC**. Intel Core i9-12900K (8 performance cores with hyper-threading plus 8 efficiency cores, 24 threads, 30 MB L3, AVX2 without AVX-512), 31 GB RAM, NVMe SSD, Ubuntu 26.04, Docker 29.1.3, Python 3.11.18 in the container, faiss 1.16.1 (`OPTIMIZE DD AVX2`). Full details are in `results/machine/`.
  - Search runs on 1 thread (`--threads 1`). The process is not pinned: on an otherwise idle machine, Linux schedules a single busy thread on a performance core (CPUs 0–15). Builds use all 24 threads.
- Nikolas's laptop results from before the final run are kept in `results/laptop_nikolas/`. `plots.py` reads only the top-level `results/*.csv`, so they are not mixed in with the final numbers.

## Environment, Flat, HNSW (Nikolas)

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

## SQ, PQ, IVF-PQ, re-ranking (Konstantinos)

```bash
python run_sqpq.py --datasets sift glove --subset 100000   # quick test
python run_sqpq.py --datasets sift glove agnews            # full datasets
```

Grid: `SQfp16`, `SQ8`, `SQ4`; `PQ{m}` with m ∈ {d/8, d/4}; `IVF{1024,4096},PQ{d/8}` (nprobe ∈ {1, 4, 16, 64, 256}). m is rounded to the nearest divisor of d, so glove (d=100) uses m = 10 and 25. PQ and IVF-PQ run with `rerank_k` ∈ {0, 20, 40, 80, 160, 320}, the same depths as for RaBitQ and binary quantization, and SQ with {0, 20, 40, 80, 160}, because it already reaches recall 0.999 at 160 and is slow; 0 means no re-ranking. Each index is built once and reused for all search settings. Rows are appended to `results/sqpq.csv`, so delete that file before a clean run.

- `bytes_per_vector` is the **code size** only. It excludes IVF ids, centroids and the float vectors used for re-ranking. `index_mb` is the full serialized index.
- `build_s` is train + add time. Training uses a random sample of at most 200,000 base vectors (seed 0).
- `--n-queries` (default 1000) uses the first N test queries, as in the other scripts.

## RaBitQ and binary quantization (Iasonas)

```bash
python run_rabitq_binary.py --dataset sift --subset 100000          # full grid, ~1 min
python run_rabitq_binary.py --dataset sift --methods binary --rerank-k 0,40   # quick partial run
```

Grid: `RR{d},RaBitQ` (qb ∈ {4, 8}); `RR{d},IVF{1024,4096},RaBitQ` (nprobe ∈ {1, 4, 16, 64, 256}, qb ∈ {4, 8}); binary sign codes with mean-centering (`Binary`) and without (`Binary-raw`). Every config runs with `rerank_k` ∈ {0, 20, 40, 80, 160, 320}, where 0 means no re-ranking. Each index is built once and reused for all search settings, so the script uses its own loop instead of `common.sweep`. Output goes to `results/rabitq_binary.csv`.

- `bytes_per_vector` is the **code size** only: 24 B for RaBitQ at d=128 (16 B of bits plus 8 B of factors) and d/8 for binary. `index_mb` is the full serialized index.
- `--n-queries` (default 1000) uses the first N test queries.
- IVF training uses a random sample of at most 200,000 base vectors (seed 0), the same cap as `run_sqpq.py`.
- **Rotation:** FAISS's RaBitQ does not rotate the vectors itself; `faiss/impl/RaBitQuantizer.h` says the random rotation must be done externally. The `RR{d}` prefix adds it, for the base vectors and the queries. The factory then returns an `IndexPreTransform`, so `nprobe`, `qb` and `code_size` are on the index inside it, which `inner_index(idx)` in `run_rabitq_binary.py` returns.

Effect of the rotation on the full SIFT1M: best recall@10 over the search settings, at each `rerank_k`. The rows with rotation come from `results/rabitq_binary.csv` (median of 5 runs), the rows without rotation from `results/no_rotation/rabitq_binary.csv` (1 run on the same PC). The binary methods do not use the rotation, and their recall is the same in both files.

| Method | Rotation | B/vec | rerank 0 | 40 | 160 | 320 |
|---|---|---|---|---|---|---|
| RaBitQ | no | 24 | 0.166 | 0.354 | 0.616 | 0.751 |
| RaBitQ | yes | 24 | 0.255 | 0.509 | 0.786 | 0.889 |
| IVF1024,RaBitQ | no | 24 | 0.356 | 0.671 | 0.900 | 0.957 |
| IVF1024,RaBitQ | yes | 24 | 0.514 | 0.857 | 0.983 | 0.996 |
| IVF4096,RaBitQ | no | 24 | 0.386 | 0.695 | 0.915 | 0.965 |
| IVF4096,RaBitQ | yes | 24 | 0.538 | 0.875 | 0.988 | 0.996 |
| Binary (centered) | – | 16 | 0.118 | 0.239 | 0.424 | 0.525 |
| Binary-raw (not centered) | – | 16 | 0.023 | 0.038 | 0.067 | 0.090 |

On GloVe and Yahoo, the rotation changes recall by about 0.01 or less.

Without centering, SIFT's coordinates are all non-negative, so almost every sign bit is 1 and the codes carry almost no information. That is why centering matters.

### RaBitQ API in faiss-cpu 1.16.1 (checked 2026-12-23)

Factory strings that work (shown for d=128; without the `RR128` prefix they also build, but the vectors are not rotated):

| Factory | Class | Code size at d=128 | Notes |
|---|---|---|---|
| `RR128,RaBitQ` (= `RR128,RaBitQ1`) | `IndexRaBitQ` | 24 B (16 B of bits + 8 B of factors) | default qb=4 |
| `RR128,RaBitQ2`, `RR128,RaBitQ4`, `RR128,RaBitQ8` | `IndexRaBitQ` | 52 / 84 / 148 B | multi-bit (not used in the benchmark) |
| `RR128,IVF{nlist},RaBitQ` | `IndexIVFRaBitQ` | 24 B + 8 B id | encodes residuals to the IVF centroid |
| `RR128,RaBitQfs`, `RR128,IVF{nlist},RaBitQfs` | `...RaBitQFastScan` | 24 B | FastScan (not used in the benchmark), default qb=8 |
| `RR128,RaBitQ,Refine(Flat)` | `IndexRefine` | 24 B + 512 B floats | FAISS's built-in re-rank |

The Class column gives the RaBitQ index class; with `RR128`, it is wrapped in an `IndexPreTransform`. `RRot,RaBitQ` fails because `RRot` is not a valid FAISS factory string; the random rotation is `RR{d}`. `RR128,HNSW32,RaBitQ` builds, but it is not used in the benchmark.

`qb` = bits used to quantize the **query**. `qb=0` keeps the query in float. Set it with `inner_index(idx).qb = 4` (works through `common.measure_search`), or per search with `faiss.RaBitQSearchParameters(qb=...)` / `faiss.IVFRaBitQSearchParameters(nprobe=..., qb=...)`, wrapped in `faiss.SearchParametersPreTransform(index_params=...)`. Both give identical results. `centered` in the search parameters had no effect in our tests.

Full SIFT1M, 1 thread, with rotation: recall@10 / median QPS over 5 runs (`results/rabitq_binary.csv`):

| Config | qb=4 | qb=8 |
|---|---|---|
| `RR128,RaBitQ`, no re-rank | 0.247 / 149 QPS | 0.255 / 100 QPS |
| `RR128,RaBitQ`, re-rank 160 | 0.775 / 151 QPS | 0.786 / 101 QPS |
| `RR128,IVF1024,RaBitQ` nprobe 64, no re-rank | 0.506 / 2,257 QPS | 0.514 / 1,499 QPS |
| `RR128,IVF1024,RaBitQ` nprobe 64, re-rank 160 | 0.980 / 1,991 QPS | 0.981 / 1,370 QPS |

Takeaways (full SIFT1M, from the two tables above):
- The rotation matters on SIFT: it raises the best recall of the RaBitQ methods by 0.03 to 0.19, depending on the method and `rerank_k`.
- qb=4 is the better trade-off: it loses about 0.01 recall or less compared with qb=8 and is 45–51% faster.
- 1-bit RaBitQ needs re-ranking: the best recall without it is 0.25 (flat) and 0.51 (IVF1024). Flat RaBitQ reaches only 0.79 at depth 160 and 0.89 at depth 320, while IVF1024 reaches 0.98 and 0.996.
- IVF-RaBitQ beats flat RaBitQ at the same 1 bit/dim because it encodes residuals to the nearest centroid, not to the global mean.
- For `bytes_per_vector`, use the index's `code_size`, not the serialized size. The serialized size includes 8-byte ids and the centroids (32.6 B/vec for IVF1024, compared with a code size of 24 B).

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

**Caveat: GloVe Flat on 1 thread.** In faiss 1.16.1 on the final machine, exact Flat search on one thread runs at about 11 GFLOP/s for every dimension below 128 (tested d = 96–120, random data). At d=128 and d=384 it runs at 120–138 GFLOP/s. With 16 threads, every dimension reaches 710–940 GFLOP/s. GloVe (d=100) is affected: its 1-thread Flat baseline (47 QPS in `graph.csv`) is about 10× slower than at d=128, and its 16-thread Flat speedup (55 → 3,560 QPS in `multithread.csv`, about 65×) is inflated for the same reason. Any "N× faster than Flat" claim on GloVe should mention this. SIFT and Yahoo are not affected.

Results at recall ≥ 0.95 (`results/multithread.csv`): the speedup from 1 to 16 threads ranges from 2× (IVF index on Yahoo) to 10× (SQ8 on GloVe), excluding GloVe Flat (see the caveat above). The low end is the cheapest searches (IVF, HNSW), where 1,000 queries take only milliseconds, so thread start-up costs dominate. Methods that never reach 0.95 are skipped: on GloVe that is every 1-bit method and IVF-PQ; on SIFT it is flat RaBitQ and binary. `plots.py` summarizes `multithread.csv` in `results/speedup_table.csv`, with one row per configuration: the median QPS and its standard deviation at 1 and 16 threads, and the speedup.
