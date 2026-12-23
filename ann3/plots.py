"""Owner: A. Reads every results/*.csv and draws recall-vs-QPS per dataset.

Also writes <results-dir>/equal_recall.csv: single-thread QPS of each configuration
at recall10 = 0.90 and 0.95, interpolated along its recall/QPS Pareto frontier.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"
# One configuration = one index; its rows differ only in search_params.
CONFIG = ["dataset", "method", "factory", "build_params", "rerank_k"]
TARGETS = {"qps_at_090": 0.90, "qps_at_095": 0.95}


def load(results_dir=RESULTS):
    frames = [pd.read_csv(p) for p in sorted(Path(results_dir).glob("*.csv"))
              if p.name != "equal_recall.csv"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def recall_qps(df, out_dir):
    for ds, g in df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for (factory, rk), s in g.groupby(["factory", "rerank_k"]):
            s = s.sort_values("recall10")
            label = factory + (f" +rr{rk}" if rk else "")
            ax.plot(s.recall10, s.qps, marker="o", ms=3, label=label)
        ax.set(xlabel="10-recall@10", ylabel="QPS (log)", yscale="log", title=ds)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / f"recall_qps_{ds}.png", dpi=150)
        plt.close(fig)


def memory_vs_recall(df, out_dir):
    best = df.loc[df.groupby(["dataset", "factory", "rerank_k"]).recall10.idxmax()]
    for ds, g in best.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(g.bytes_per_vector, g.recall10)
        for _, r in g.iterrows():
            ax.annotate(r.factory + (f"+rr{r.rerank_k}" if r.rerank_k else ""),
                        (r.bytes_per_vector, r.recall10), fontsize=6)
        ax.set(xlabel="bytes / vector (log)", ylabel="best 10-recall@10", xscale="log", title=ds)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"memory_recall_{ds}.png", dpi=150)
        plt.close(fig)


def pareto(g):
    """Rows of one configuration that no other row beats on both recall10 and qps.

    A row is dropped only if some row has strictly higher recall10 AND strictly
    higher qps, so ties on either axis survive. Expects g to hold a single
    configuration measured at threads == 1 (equal_recall does that filtering).
    """
    r, q = g.recall10.to_numpy(), g.qps.to_numpy()
    dominated = ((r[None, :] > r[:, None]) & (q[None, :] > q[:, None])).any(axis=1)
    return g[~dominated]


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


def equal_recall(df):
    """One row per single-thread configuration: qps at recall10 0.90 and 0.95."""
    rows = []
    single = df[df.threads == 1]
    for key, g in single.groupby(CONFIG, dropna=False, sort=True):
        front = pareto(g)
        rows.append(dict(zip(CONFIG, key),
                         **{col: qps_at(front, t) for col, t in TARGETS.items()}))
    return pd.DataFrame(rows, columns=CONFIG + list(TARGETS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=RESULTS,
                    help="folder of result CSVs to plot (default: results/)")
    args = ap.parse_args()

    df = load(args.results_dir)
    if df.empty:
        raise SystemExit(f"no {args.results_dir}/*.csv yet")
    out = args.results_dir / "plots"
    out.mkdir(exist_ok=True)
    recall_qps(df, out)
    memory_vs_recall(df, out)
    print(f"wrote plots to {out}")

    eq_path = args.results_dir / "equal_recall.csv"
    equal_recall(df).to_csv(eq_path, index=False, float_format="%.4f")
    print(f"wrote {eq_path}")
