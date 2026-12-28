"""Owner: A. Reads the single-thread results/*.csv, combines the repeated runs, draws the figures.

Figures per dataset, in <results-dir>/plots/:
  recall_qps_*    : recall vs QPS, best configurations (Pareto frontier) of every method
  recall_p99_*    : recall vs p99 latency, drawn the same way
  rerank_depth_*  : recall vs re-ranking depth
  memory_recall_* : index size vs best recall

Tables, in <results-dir>/:
  equal_recall.csv : QPS of each configuration at recall10 = 0.90 and 0.95, interpolated
                     along its recall/QPS Pareto frontier in every run
  build_table.csv  : build time, index size and peak memory of each index
  speedup_table.csv: multi-threaded speedup of each configuration in multithread.csv
                     (skipped if that file does not exist)

Values are medians over the runs. *_std is the sample standard deviation, which is
empty when there is only one run.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

RESULTS = Path(__file__).parent / "results"
# Not inputs: our own output tables, and the 1-vs-16-thread measurements.
SKIP = {"equal_recall.csv", "multithread.csv", "build_table.csv", "speedup_table.csv"}

INDEX = ["dataset", "method", "factory", "build_params"]    # one built index
# One configuration = one index and re-rank depth; its rows differ only in search_params.
CONFIG = INDEX + ["rerank_k"]
KEY = INDEX + ["search_params", "rerank_k"]                 # one measurement, repeated per run
TIMED = ["qps", "p50_ms", "p95_ms", "p99_ms", "build_s"]
TARGETS = {"qps_at_090": 0.90, "qps_at_095": 0.95}
DEPTHS = [0, 20, 40, 80, 160, 320]

TITLES = {"sift": "SIFT1M", "glove": "GloVe-100", "agnews": "Yahoo MiniLM-384"}
# method: (colour, marker), the same in every figure
STYLE = {
    "Flat": ("#191919", "*"),
    "HNSW": ("#257de0", "o"),
    "SQ": ("#f47230", "s"),
    "PQ": ("#00b894", "^"),
    "IVF-PQ": ("#f2a600", "v"),
    "RaBitQ": ("#ee7fac", "D"),
    "IVF-RaBitQ": ("#008a17", "P"),
    "Binary": ("#6a4ce2", "X"),
    "Binary-raw": ("#ec4647", "h"),
}
OTHER_STYLE = ("#666666", ".")


# --------------------------------------------------------------------------
# Loading and combining the runs
# --------------------------------------------------------------------------

def load(results_dir=RESULTS):
    """All single-thread rows, with a 'run' column (1, 2, ...) numbering the repeats."""
    text = {"build_params": str, "search_params": str}
    frames = [pd.read_csv(p, dtype=text) for p in sorted(Path(results_dir).glob("*.csv"))
              if p.name not in SKIP]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[df.threads == 1].copy()
    # groupby silently drops rows whose key is NaN (Flat, SQ, PQ, binary).
    df[list(text)] = df[list(text)].fillna("")
    df["run"] = df.groupby(KEY).cumcount() + 1
    return df


def combine(df):
    """One row per KEY: medians (same column names), <timing>_std and the number of runs."""
    g = df.groupby(KEY)
    out = g[["recall10", "index_mb", *TIMED]].median()
    out = out.join(g[TIMED].std().add_suffix("_std"))
    out["runs"] = g.size()
    return out.reset_index()


# --------------------------------------------------------------------------
# Pareto frontiers
# --------------------------------------------------------------------------

def pareto(g, y="qps", lower_is_better=False):
    """Rows of g that no other row beats on both recall10 and y.

    A row is dropped only if some row has strictly higher recall10 AND a strictly
    better y, so ties on either axis survive.
    """
    r, q = g.recall10.to_numpy(), g[y].to_numpy()
    if lower_is_better:
        q = -q
    dominated = ((r[None, :] > r[:, None]) & (q[None, :] > q[:, None])).any(axis=1)
    return g[~dominated]


def frontier(g, y, lower_is_better):
    """pareto() as a drawable line: sorted by recall10, best y where recall10 is tied."""
    front = pareto(g, y, lower_is_better).sort_values(y, ascending=lower_is_better)
    return front.drop_duplicates("recall10").sort_values("recall10")


def qps_at(front, target):
    """Linearly interpolated qps at recall10 == target; NaN if never reached."""
    # Rows tied on recall10 can all survive pareto(); keep the fastest so the
    # x values handed to np.interp are strictly increasing.
    pts = front.groupby("recall10").qps.max().sort_index()
    if pts.index[-1] < target:
        return np.nan
    # Below the lowest measured recall np.interp clamps to that point's qps, a
    # conservative estimate (lowering efSearch/nprobe further would only be faster).
    return float(np.interp(target, pts.index.to_numpy(), pts.to_numpy()))


# --------------------------------------------------------------------------
# Figures (all take the output of combine())
# --------------------------------------------------------------------------

def methods_in(g):
    """Methods present in g, in the fixed STYLE order; unknown ones last."""
    present = set(g.method)
    return [m for m in STYLE if m in present] + sorted(present - set(STYLE))


def new_figure():
    # Constrained layout reserves room for the legend below the axes.
    fig, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
    ax.grid(True, color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def finish(fig, path, **legend):
    fig.legend(loc="outside lower center", fontsize=8, frameon=False, **legend)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_frontiers(med, out_dir, *, y, ylabel, name, lower_is_better):
    """Per method, the frontier without (solid) and with (dashed, hollow) re-ranking."""
    for ds, d in med.groupby("dataset"):
        fig, ax = new_figure()
        for method in methods_in(d):
            color, marker = STYLE.get(method, OTHER_STYLE)
            g = d[d.method == method]
            for reranked in (False, True):
                part = g[(g.rerank_k > 0) == reranked]
                if part.empty:
                    continue
                f = frontier(part, y, lower_is_better)
                ls = "none" if method == "Flat" else "--" if reranked else "-"
                ax.errorbar(f.recall10, f[y], yerr=f[f"{y}_std"], color=color, ls=ls, lw=1.8,
                            marker=marker, ms=11 if method == "Flat" else 6,
                            mfc="white" if reranked else color, mec=color,
                            elinewidth=1, capsize=2.5,
                            label=method + (" + re-rank" if reranked else ""))
        ax.set(xlabel="recall@10", ylabel=ylabel, yscale="log", title=TITLES.get(ds, ds))
        finish(fig, out_dir / f"{name}_{ds}.png", ncols=4)


def recall_qps(med, out_dir):
    draw_frontiers(med, out_dir, y="qps", ylabel="QPS, 1 thread (log)", name="recall_qps",
                   lower_is_better=False)


def recall_p99(med, out_dir):
    draw_frontiers(med, out_dir, y="p99_ms", ylabel="p99 latency in ms, 1 thread (log)",
                   name="recall_p99", lower_is_better=True)


def rerank_depth(med, out_dir):
    """Recall vs re-ranking depth, for each method's best configuration at its largest depth.

    Methods that were never re-ranked (Flat, HNSW) are left out.
    """
    same = ["factory", "build_params", "search_params"]
    for ds, d in med[med.groupby(["dataset", "method"]).rerank_k.transform("max") > 0] \
            .groupby("dataset"):
        fig, ax = new_figure()
        depths = sorted(set(DEPTHS) | set(d.rerank_k))
        for method in methods_in(d):
            color, marker = STYLE.get(method, OTHER_STYLE)
            g = d[d.method == method]
            deepest = g[g.rerank_k == g.rerank_k.max()]
            best = deepest.sort_values(["recall10", "qps"]).iloc[-1]    # ties: the fastest
            line = g[(g[same] == best[same]).all(axis=1)].sort_values("rerank_k")
            config = ", ".join(s for s in (best.factory, best.search_params) if s)
            ax.plot([depths.index(k) for k in line.rerank_k], line.recall10, color=color,
                    lw=1.8, marker=marker, ms=6, label=f"{method} ({config})")
        ax.set_xticks(range(len(depths)), [str(k) for k in depths])
        ax.set(xlabel="re-ranking depth (candidates re-scored; 0 = no re-ranking)",
               ylabel="recall@10", title=TITLES.get(ds, ds))
        finish(fig, out_dir / f"rerank_depth_{ds}.png", ncols=2)


def memory_vs_recall(med, out_dir):
    best = med.loc[med.groupby(["dataset", "method", "factory", "rerank_k"]).recall10.idxmax()]
    for ds, d in best.groupby("dataset"):
        fig, ax = new_figure()
        handles = []
        for method in methods_in(d):
            color, marker = STYLE.get(method, OTHER_STYLE)
            size = 11 if method == "Flat" else 7
            g = d[d.method == method]
            for reranked in (True, False):      # filled markers on top
                part = g[(g.rerank_k > 0) == reranked]
                ax.plot(part.index_mb, part.recall10, ls="none", color=color, marker=marker,
                        ms=size, mfc="none" if reranked else color, mec=color)
            handles.append(Line2D([], [], ls="none", color=color, marker=marker, ms=size,
                                  label=method))
        ax.set(xlabel="index size in MiB (log)", ylabel="best recall@10", xscale="log",
               title=TITLES.get(ds, ds))
        # Label 1, 2 and 5 per decade; the default labels overlap below two decades.
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
        finish(fig, out_dir / f"memory_recall_{ds}.png", handles=handles, ncols=5,
               title="Filled: without re-ranking. Hollow: with re-ranking (one marker per depth),\n"
                     "which also needs the original vectors; they are not in the index size.",
               title_fontsize=8)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def equal_recall(df):
    """One row per configuration: median and std over the runs of qps at each target recall.

    Takes the output of load(), because the frontier is computed separately for each run.
    A target that any run does not reach is left empty.
    """
    rows = []
    for key, g in df.groupby(CONFIG):
        fronts = [pareto(run) for _, run in g.groupby("run")]
        row = dict(zip(CONFIG, key))
        for col, target in TARGETS.items():
            q = pd.Series([qps_at(front, target) for front in fronts], dtype=float)
            reached = q.notna().all()
            row[col] = q.median() if reached else np.nan
            row[f"{col}_std"] = q.std() if reached else np.nan
        row["runs"] = len(fronts)
        rows.append(row)
    return pd.DataFrame(rows)


def build_table(df):
    """One row per index: build time (median, std), index size and peak memory (medians)."""
    # Every search setting repeats its index's build numbers, so keep one row per run.
    g = df.drop_duplicates(INDEX + ["run"]).groupby(INDEX)
    return g.agg(build_s=("build_s", "median"), build_s_std=("build_s", "std"),
                 index_mb=("index_mb", "median"), peak_rss_mb=("peak_rss_mb", "median"),
                 runs=("run", "size")).reset_index()


def speedup_table(results_dir):
    """Write speedup_table.csv from multithread.csv: one row per KEY, QPS at both thread counts.

    The thread counts are the smallest and largest in the data; they name the columns
    (qps_1t and qps_16t on the final machine).
    """
    src, dst = Path(results_dir) / "multithread.csv", Path(results_dir) / "speedup_table.csv"
    if not src.exists():
        print(f"no {src}, skipping {dst.name}")
        return
    df = pd.read_csv(src, dtype={"build_params": str, "search_params": str})
    text = ["build_params", "search_params"]
    df[text] = df[text].fillna("")      # groupby drops rows whose key is NaN
    lo, hi = df.threads.min(), df.threads.max()
    # recall10 is not a key: for GloVe Flat it differs slightly between the thread counts.
    one, many = (df[df.threads == t].groupby(KEY) for t in (lo, hi))
    out = pd.DataFrame({
        "recall10": one.recall10.median(),
        f"qps_{lo}t": one.qps.median(), f"qps_{hi}t": many.qps.median(),
        f"qps_{lo}t_std": one.qps.std(), f"qps_{hi}t_std": many.qps.std(),
        "speedup": many.qps.median() / one.qps.median(),
        "runs": one.size(),
    })
    out.reset_index().to_csv(dst, index=False, float_format="%.4f")
    print(f"wrote {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=RESULTS,
                    help="folder of result CSVs to plot (default: results/)")
    args = ap.parse_args()

    df = load(args.results_dir)
    if df.empty:
        raise SystemExit(f"no single-thread rows in {args.results_dir}/*.csv yet")
    runs = df.groupby(KEY).size()
    print(f"{len(runs)} measurements, {runs.min()} to {runs.max()} runs each")

    for table, name in [(equal_recall(df), "equal_recall.csv"), (build_table(df), "build_table.csv")]:
        table.to_csv(args.results_dir / name, index=False, float_format="%.4f")
        print(f"wrote {args.results_dir / name}")
    speedup_table(args.results_dir)

    med = combine(df)
    out = args.results_dir / "plots"
    out.mkdir(exist_ok=True)
    recall_qps(med, out)
    recall_p99(med, out)
    rerank_depth(med, out)
    memory_vs_recall(med, out)
    print(f"wrote plots to {out}")


if __name__ == "__main__":
    main()
