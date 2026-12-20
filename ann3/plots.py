"""Owner: A. Reads every results/*.csv and draws recall-vs-QPS per dataset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results"


def load():
    frames = [pd.read_csv(p) for p in sorted(RESULTS.glob("*.csv"))]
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


if __name__ == "__main__":
    df = load()
    if df.empty:
        raise SystemExit("no results/*.csv yet")
    out = RESULTS / "plots"
    out.mkdir(exist_ok=True)
    recall_qps(df, out)
    memory_vs_recall(df, out)
    print(f"wrote plots to {out}")
