# AI log: Iasonas (Person C: RaBitQ, binary quantization, final runs)

For each entry: date, tool and model, what I asked, and what I kept or changed.
I also note every bug the AI introduced that I caught, and how I checked its output.

---

## 2026-12-23: environment setup and RaBitQ API check

- **Tool / model:** Claude Code (desktop app), Claude Opus 5.5
- **Asked:** Create this log file. Set up Docker for the project, then check which RaBitQ
  factory strings and query-bits (`qb`) options the pinned FAISS (`faiss-cpu==1.16.1`) supports.
- **What it did:**
  - Docker was not installed on my PC (Ubuntu 26.04, i9-12900K, 24 threads, 31 GB RAM).
    The install needs my sudo password, so I ran the install command myself.
  - Made a temporary local venv (`ann3/.venv`, git-ignored, deleted once Docker worked) with the pinned `requirements.txt`
    to test the FAISS API while Docker was not ready. `faiss.get_compile_options()` = `OPTIMIZE DD AVX2`
    (no AVX-512 on this CPU).
  - Downloaded SIFT (`data/sift.hdf5`).
  - Listed the RaBitQ classes, tested which factory strings parse, and measured `qb` on SIFT 100k
    with `common.measure_search` and `rerank.Reranker` (results are in README, Section C).
- **What I kept / changed:** kept the findings; they decide the grid for `run_rabitq_binary.py`:
  `RaBitQ` and `IVF{nlist},RaBitQ`, qb in {4, 8} set with `idx.qb = ...`, and rerank depth up to 320.
- **How I checked it:** qb set as an attribute and qb passed through `RaBitQSearchParameters`
  gave identical recall; bytes per vector match the arithmetic (128 bits = 16 B + 8 B of factors = 24 B).
- **Docker:** installed with `sudo apt-get install docker.io docker-buildx` and added my user to the
  `docker` group (a new login, or `newgrp docker`, is needed before `docker` works without sudo).
  Built the `ann3` image. Ran `run_rabitq_binary.py --dataset sift --subset 100000` inside it, and it worked.
- **Bugs caught:** `.dockerignore` did not exclude `.venv/`, so `COPY . .` copied the local venv
  into the image (1.19 GB instead of 696 MB) and filled my disk. Added `.venv/` to `.dockerignore`.

## 2026-12-23: extend run_rabitq_binary.py to the plan

- **Tool / model:** Claude Code (desktop app), Claude Opus 5.5
- **Asked:** Extend `run_rabitq_binary.py` (A's skeleton) to the plan's grid.
- **What it did:** Rewrote the script:
  - RaBitQ with qb in {4, 8}; IVF-RaBitQ with nlist {1024, 4096}, nprobe {1, 4, 16, 64, 256} and qb {4, 8}.
  - Binary sign codes with and without mean-centering, replacing the skeleton's random rotation,
    because the plan asks for the centering comparison.
  - Re-ranking with k' in {0, 20, 40, 80, 160, 320}.
  - Builds each index once instead of once per re-rank depth (`common.sweep` rebuilds).
  - Reports `bytes_per_vector` as the code size, not the serialized size (the plan says code size only).
  - Added `--n-queries` (default 1000, as in the plan), `--methods` and `--rerank-k` for quick tests.
  - Did not change `common.py` or `rerank.py` (owned by A and B).
- **How I checked it:** ran it in Docker on random data and on SIFT 100k (144 rows, 68 s):
  - bytes/vector is 24 for RaBitQ (128/8 + 8) and 16 for binary (128/8);
  - recall rises with nprobe and with re-rank depth, and QPS falls;
  - centered binary reaches 0.713 against 0.191 without centering (the plan's sanity check).
- **Bugs caught:** the first version printed the same label for both binary variants
  (`BFlat128`), so I added the method name to the progress line.

## 2026-12-23: subset test on GloVe and Yahoo MiniLM

- **Tool / model:** Claude Code (desktop app), Claude Opus 5.5
- **Asked:** Commit and push the work so far in separate commits (no datasets), then test the
  script on the GloVe and Yahoo (`agnews`) 100k subsets.
- **What it did:** pushed 4 commits over SSH (the HTTPS remote had no saved login). Ran the full grid
  in Docker: GloVe took 122 s and Yahoo 113 s, 144 rows each, no errors.
- **How I checked it:**
  - bytes/vector match the arithmetic: GloVe d=100 pads to 104 bits = 13 B, RaBitQ 13 + 8 = 21 B;
    Yahoo d=384 gives 48 B binary and 56 B RaBitQ;
  - recall rises with re-rank depth for every config;
  - qb=4 vs qb=8 is again within 0.003 recall, and qb=4 is faster.
- **Results worth noting for the report:**
  - Centering barely matters on GloVe (0.597 vs 0.570 at re-rank 320) or Yahoo (0.991 vs 0.989),
    unlike SIFT (0.713 vs 0.191). The normalized embeddings are already close to zero-mean, but
    SIFT's coordinates are all non-negative.
  - GloVe is the hardest dataset: the best 1-bit result is 0.898 (IVF4096, re-rank 320).
  - Yahoo (384-d) is the easiest: flat RaBitQ reaches 0.990 at re-rank 80. More dimensions give
    1-bit codes more bits to work with.
  - The "need at least 159,744 training points" warning for nlist=4096 appears only on 100k subsets;
    the full runs train on 200k.

## 2026-12-24: overnight run, final results and run_multithread.py

- **Tool / model:** Claude Code (desktop app), Claude Opus 5.5
- **Overnight run:**
  - **Asked:** set up everything for the final run and start it.
  - **What it did:**
    - Moved Nikolas's laptop CSVs to `results/laptop_nikolas/`, so only this PC's numbers are plotted.
    - Saved the machine details to `results/machine/` and recorded this PC as the final machine in the README.
    - Started `run_all.sh` as a detached Docker container, with a `systemd-inhibit` lock against sleep.
    - It ran from 23:29 to 01:44 with exit 0.
  - **How I checked it:**
    - Row counts per method were as expected on all three datasets, with no empty cells.
    - Flat recall was 1.000 / 0.9999 / 0.9991. SIFT is below 1 because of distance ties in the shipped ground truth.
    - Recall rose with re-rank depth, efSearch and nprobe everywhere except IVF-RaBitQ on GloVe. There, recall dips by 0.02–0.03 at high nprobe for re-rank depths up to 160.
    - I checked that dip before trusting it: it appears for both nlist values and both qb values, and only on GloVe. It looks like a real effect of noisy 1-bit estimates, not a bug.
- **run_multithread.py:**
  - **Asked:** write the multi-thread script myself (A's file in the plan, still not pushed) and run it.
  - **What it did:**
    - Wrote it from the plan's prompt. For each dataset and method it picks the config with the highest 1-thread QPS at recall ≥ 0.95, rebuilds it, and measures it at 1 and 16 threads in the same process.
    - Found that B's `Reranker` is a per-query Python loop that cannot use more than one core.
    - Added a vectorized `ParallelReranker` in the script, rather than editing B's file.
  - **How I checked it:** on SIFT 100k, the rebuilt indexes gave exactly the recall from the CSVs they were picked from. `ParallelReranker` returned ids identical to `Reranker` (100%). 1-thread QPS was within 1–10% of the original runs.
- **Full multi-thread run:** 38 rows, exit 0. Every `ParallelReranker` check matched `Reranker` 100%.
  1-thread QPS was within 1–20% of the overnight CSV (the IVF configs on Yahoo were the furthest off).
- **Anomaly caught:** GloVe Flat showed a 65× speedup on 16 cores, which is impossible.
  - I tested it: it is not the data (random d=100 vectors are just as slow) and not the metric (L2 and IP are equal).
  - FAISS's 1-thread Flat search runs about 10× slower for every d < 128 (96–120) than at d = 128 or 384. Multi-thread is fine.
  - I noted it in the README as a caveat for any GloVe "faster than Flat" claim.

## 2026-12-24 to 26: repeated measurements (brief item 5) and the final run

- **Tool / model:** Claude Code (desktop app), Claude Opus 5.5
- **Asked:** whether we met the brief's "statistically valid measurements" item, then to start the repeats.
- **What it found:** p50/p95/p99, the discarded 50-query warm-up and the closed-loop single client were
  already there; repeated runs with a spread were missing (every timing was one run).
- **What it did:** wrote a repeat script and started it, but Nikolas pushed `REPEATS=5` in `run_all.sh`,
  random rotation for RaBitQ (`RR{d}`), PQ re-rank up to 320 and 5-repeat multi-thread timings. I had it
  stop, delete its own script, pull and restart from scratch with his version.
- **How I checked it:** before the long run, rotated RaBitQ on SIFT 100k gave higher recall than without
  rotation (flat, re-rank 160: 0.819 → 0.908). After the run: no failures, 5 runs for all 768 configs,
  recall identical across runs, median QPS std 0.7% (max 11%), and `ParallelReranker` matched `Reranker`
  on every multi-thread config.
