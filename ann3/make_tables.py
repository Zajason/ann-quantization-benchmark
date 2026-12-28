"""Turns the final CSVs into LaTeX tables for the report (results/tables/*.tex).

Every file holds one booktabs tabular; the caption stays in the report:
  \\begin{table}[t]\\centering\\caption{...}\\label{...}\\input{tables/build_sift}\\end{table}

  equal_recall.tex          best QPS of every method at recall@10 0.90 and 0.95
  equal_recall_config.tex   the configuration behind each QPS at 0.95, with its index size
  build_<dataset>.tex       build time, index size and peak memory of every index
  speedup.tex               QPS with 1 and 16 threads
  params_<method>_<dataset>.tex  effect of one parameter at a time, the others fixed at REF

Values are medians over the runs, +- is the sample standard deviation. The first line of
each params file is a comment with the largest QPS standard deviation in the table.
"""

import argparse
from pathlib import Path

import pandas as pd

from plots import RESULTS, STYLE, combine, load

DATASETS = {"sift": "SIFT1M", "glove": "GloVe-100", "agnews": "Yahoo MiniLM"}
METHODS = list(STYLE)
# Reference configuration of each method and the parameters to vary, one at a time.
# m is given as d/m, because m differs between the datasets.
REF = {
    "HNSW": (dict(M=32, efConstruction=200, efSearch=128, rerank_k=0),
             ["M", "efConstruction", "efSearch"]),
    "SQ": (dict(factory="SQ4", rerank_k=0), ["factory", "rerank_k"]),
    "PQ": (dict(m="d/8", rerank_k=80), ["m", "rerank_k"]),
    "IVF-PQ": (dict(nlist=4096, nprobe=64, rerank_k=80), ["nlist", "nprobe", "rerank_k"]),
    "RaBitQ": (dict(qb=4, rerank_k=80), ["qb", "rerank_k"]),
    "IVF-RaBitQ": (dict(nlist=4096, nprobe=64, qb=4, rerank_k=80),
                   ["nlist", "nprobe", "qb", "rerank_k"]),
    "Binary": (dict(center="mean", rerank_k=80), ["center", "rerank_k"]),
}
LABEL = {"rerank_k": "re-rank depth", "factory": "type", "center": "centering"}


def tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def num(x, digits=3):
    """Three significant digits, thousands separators, never scientific notation."""
    if pd.isna(x):
        return "--"
    if x >= 99.95:
        return f"{x:,.0f}"
    decimals = 0
    while decimals < digits and x * 10 ** decimals < 10 ** (digits - 1):
        decimals += 1
    return f"{x:.{decimals}f}"


def write(path, columns, header, rows, comment=None):
    """rows: lists of cells, or None for a \\midrule."""
    lines = [f"% {comment}"] if comment else []
    lines += [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *header, r"\midrule"]
    lines += [r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def split_params(med):
    """Add one column per build/search parameter (M, nlist, nprobe, ...)."""
    def parse(row):
        text = ";".join(s for s in (row.build_params, row.search_params) if s)
        return dict(kv.split("=") for kv in text.split(";") if kv)
    p = pd.DataFrame([parse(r) for r in med.itertuples()], index=med.index)
    for c in ("M", "efConstruction", "efSearch", "nlist", "nprobe", "qb"):
        p[c] = pd.to_numeric(p[c])
    # PQ was run with two values of m per dataset: the smaller one is d/8, the larger d/4.
    m = pd.to_numeric(p.m)
    small = m.groupby([med.dataset, med.method]).transform("min")
    p["m_value"] = m
    p["m"] = (m == small).map({True: "d/8", False: "d/4"}).where(m.notna())
    return med.join(p)


def equal_recall(results_dir, out):
    df = pd.read_csv(results_dir / "equal_recall.csv", keep_default_na=False,
                     na_values={c: "" for c in ("qps_at_090", "qps_at_090_std",
                                                "qps_at_095", "qps_at_095_std")})
    sizes = pd.read_csv(results_dir / "build_table.csv").groupby(["dataset", "factory"]).index_mb.first()
    rows, configs = [], []
    for method in METHODS:
        row, conf = [method], [method]
        for ds in DATASETS:
            g = df[(df.dataset == ds) & (df.method == method)]
            for col in ("qps_at_090", "qps_at_095"):
                if g[col].notna().any():
                    b = g.loc[g[col].idxmax()]
                    row.append(rf"{num(b[col])} $\pm$ {num(b[col + '_std'])}")
                else:
                    row.append("--")
            if g.qps_at_095.notna().any():
                b = g.loc[g.qps_at_095.idxmax()]
                name = b.factory.replace(",Flat", "")
                if method == "HNSW":
                    name += ", efC=" + b.build_params.split("=")[-1]
                depth = f", r={b.rerank_k}" if int(b.rerank_k) else ""
                conf.append(tex(f"{name}{depth} ({num(sizes[ds, b.factory])})"))
            else:
                conf.append("--")
        rows.append(row)
        configs.append(conf)
    names = " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for t in DATASETS.values())
    write(out / "equal_recall.tex", "l" + "rr" * len(DATASETS),
          [f" & {names}" + r" \\", "Method" + " & 0.90 & 0.95" * len(DATASETS) + r" \\"], rows)
    write(out / "equal_recall_config.tex", "l" + "l" * len(DATASETS),
          ["Method & " + " & ".join(DATASETS.values()) + r" \\"], configs)


def build(results_dir, out):
    df = pd.read_csv(results_dir / "build_table.csv", keep_default_na=False)
    for ds in DATASETS:
        rows = []
        for method in METHODS:
            for r in df[(df.dataset == ds) & (df.method == method)].itertuples():
                name = r.factory.replace(",Flat", "")
                if method == "HNSW":
                    name += ", efC=" + r.build_params.split("=")[-1]
                if method.startswith("Binary"):
                    name = method
                rows.append([tex(name), rf"{num(r.build_s)} $\pm$ {num(r.build_s_std)}",
                             num(r.index_mb), num(r.peak_rss_mb)])
        write(out / f"build_{ds}.tex", "lrrr",
              [r"Index & Build (s) & Size (MiB) & Peak (MiB) \\"], rows)


def speedup(results_dir, out):
    df = pd.read_csv(results_dir / "speedup_table.csv", keep_default_na=False)
    lo, hi = [c for c in df.columns if c.startswith("qps_") and not c.endswith("_std")]
    rows = []
    for ds, title in DATASETS.items():
        if rows:
            rows.append(None)
        for method in METHODS:
            for r in df[(df.dataset == ds) & (df.method == method)].to_dict("records"):
                rows.append([title, method, f"{r['recall10']:.3f}",
                             rf"{num(r[lo])} $\pm$ {num(r[lo + '_std'])}",
                             rf"{num(r[hi])} $\pm$ {num(r[hi + '_std'])}",
                             f"{r['speedup']:.1f}"])
                title = ""
    t_lo, t_hi = (c[4:-1] for c in (lo, hi))
    write(out / "speedup.tex", "llrrrr",
          [rf"Dataset & Method & Recall & QPS, {t_lo} thr. & QPS, {t_hi} thr. & Speedup \\"], rows)


def params(med, out):
    med = split_params(med)
    for method, (ref, vary) in REF.items():
        names = ["Binary", "Binary-raw"] if method == "Binary" else [method]
        for ds in DATASETS:
            g = med[(med.dataset == ds) & med.method.isin(names)]
            rows, used = [], []
            for p in vary:
                part = g
                for q, value in ref.items():
                    if q != p:
                        part = part[part[q] == value]
                part = part.sort_values({"factory": "index_mb", "m": "m_value"}.get(p, p))
                if part.empty:
                    raise SystemExit(f"no rows for {method} on {ds} when varying {p}")
                if rows:
                    rows.append(None)
                label = LABEL.get(p, p)
                for _, r in part.iterrows():
                    value = f"{r.m_value:.0f}" if p == "m" else f"{r[p]:.0f}" \
                        if isinstance(r[p], float) else str(r[p])
                    rows.append([tex(label), tex(value), f"{r.recall10:.3f}", num(r.qps),
                                 *(num(r[c]) for c in ("p50_ms", "p95_ms", "p99_ms")),
                                 num(r.build_s), num(r.index_mb)])
                    label = ""
                used.append(part)
            spread = pd.concat(used)
            worst = (spread.qps_std / spread.qps).max() * 100
            fixed = ", ".join(f"{LABEL.get(k, k)}={v}" for k, v in ref.items())
            write(out / f"params_{method.lower().replace('-', '_')}_{ds}.tex", "llrrrrrrr",
                  [r"Parameter & Value & Recall & QPS & p50 & p95 & p99 & Build (s) & MiB \\"],
                  rows, f"fixed: {fixed} | largest QPS std: {worst:.1f}% of the median")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    args = ap.parse_args()
    out = args.results_dir / "tables"
    out.mkdir(exist_ok=True)
    equal_recall(args.results_dir, out)
    build(args.results_dir, out)
    speedup(args.results_dir, out)
    params(combine(load(args.results_dir)), out)
    print(f"wrote {len(list(out.glob('*.tex')))} tables to {out}")


if __name__ == "__main__":
    main()
