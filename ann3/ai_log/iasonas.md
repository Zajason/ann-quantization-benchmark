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
