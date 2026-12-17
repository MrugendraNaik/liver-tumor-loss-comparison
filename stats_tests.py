"""Statistics on the per-case results written by train.py.

Produces
  stats_summary.csv   per run / variant / class / metric:
                      fold mean +- SD (ddof=1)   -> reproduces the paper tables
                      case mean with 95% bootstrap CI
  stats_pairwise.csv  every pair of runs: paired mean difference over cases,
                      95% bootstrap CI, Wilcoxon signed-rank p, Holm-adjusted p
  tables.tex          LaTeX tables ready to paste into the Results section

Tumor metrics are reported twice: over all cases ("all") and over cases
that contain tumor only ("tumor_present"), because the empty-tumor
convention (DSC 0 or 1) dominates the average otherwise.

Usage:  python stats_tests.py --eval D:/LIVERLAST/results/eval
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["dsc", "iou", "precision", "recall", "hd95_mm", "assd_mm"]
ORDER = ["DiceCE", "Dice-Focal", "Focal Tversky", "CE baseline"]
B = 10000
RNG = np.random.default_rng(0)


def boot_ci(x, b=B):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    idx = RNG.integers(0, len(x), size=(b, len(x)))
    m = x[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full_like(p, np.nan)
    m = np.sum(~np.isnan(p))
    running = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def subsets(df):
    yield "all", df
    t = df[df["class"] == "tumor"]
    yield "tumor_present", t[t["gt_vox"] > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=r"D:/LIVERLAST/eval")
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(args.eval, "per_case_*.csv"))])
    present = set(df["run"])
    runs = [r for r in ORDER if r in present] + sorted(present - set(ORDER))
    print("runs:", runs, "| cases per run:", df.groupby("run")["case"].nunique().to_dict())

    summary, pairwise = [], []
    for subset, sdf in subsets(df):
        for (variant, cls), g in sdf.groupby(["variant", "class"]):
            for metric in METRICS:
                for run in runs:
                    x = g[g["run"] == run]
                    fold_means = x.groupby("fold")[metric].mean()
                    lo, hi = boot_ci(x[metric])
                    summary.append(dict(subset=subset, variant=variant, cls=cls, metric=metric, run=run,
                                        n_cases=int(x[metric].notna().sum()),
                                        fold_mean=fold_means.mean(), fold_sd=fold_means.std(ddof=1),
                                        case_mean=x[metric].mean(), ci_lo=lo, ci_hi=hi))
                rows = []
                for a, b in itertools.combinations(runs, 2):
                    xa = g[g["run"] == a].set_index("case")[metric]
                    xb = g[g["run"] == b].set_index("case")[metric]
                    d = (xa - xb).dropna()
                    if len(d) < 5:
                        continue
                    lo, hi = boot_ci(d)
                    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                    rows.append(dict(subset=subset, variant=variant, cls=cls, metric=metric, a=a, b=b,
                                     n=len(d), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                                     a_better=int((d > 0).sum()), b_better=int((d < 0).sum()), p=p))
                for r, padj in zip(rows, holm([r["p"] for r in rows])):
                    r["p_holm"] = padj
                pairwise += rows

    s = pd.DataFrame(summary)
    pw = pd.DataFrame(pairwise)
    if pw.empty:
        pw = pd.DataFrame(columns=["subset", "variant", "cls", "metric", "a", "b", "n", "mean_diff",
                                   "ci_lo", "ci_hi", "a_better", "b_better", "p", "p_holm"])
    s.to_csv(os.path.join(args.eval, "stats_summary.csv"), index=False)
    pw.to_csv(os.path.join(args.eval, "stats_pairwise.csv"), index=False)
    write_tex(s, pw, runs, os.path.join(args.eval, "tables.tex"))
    print("wrote stats_summary.csv, stats_pairwise.csv, tables.tex in", args.eval)


def fmt(v, nd=4):
    return "--" if pd.isna(v) else f"{v:.{nd}f}"


def write_tex(s, pw, runs, path):
    out = []

    # Table A: post-processing and LiTS-style liver, DSC and HD95
    out.append(r"\begin{table}[H]\centering\small")
    out.append(r"\caption{Per-case DSC and HD95 (mm), mean over all validation cases with 95\% bootstrap CI. "
               r"``raw'' is the argmax output; ``LCC'' keeps the largest connected liver+tumor component. "
               r"Liver$\cup$tumor is the usual LiTS liver definition.}")
    out.append(r"\label{tab:pp_hd}")
    out.append(r"\begin{tabular}{llcccc}\toprule")
    out.append(r"Loss & Variant & Liver DSC & Liver$\cup$tumor DSC & Tumor DSC & Tumor HD95 \\\midrule")
    for run in runs:
        for variant in ("raw", "lcc"):
            cells = []
            for cls, metric in (("liver", "dsc"), ("liver_union", "dsc"), ("tumor", "dsc"), ("tumor", "hd95_mm")):
                r = s[(s.subset == "all") & (s.variant == variant) & (s.cls == cls) & (s.metric == metric) & (s.run == run)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                nd = 1 if metric == "hd95_mm" else 3
                cells.append(f"{fmt(r.case_mean, nd)} [{fmt(r.ci_lo, nd)}, {fmt(r.ci_hi, nd)}]")
            out.append(f"{run if variant == 'raw' else ''} & {'LCC' if variant == 'lcc' else 'raw'} & " + " & ".join(cells) + r" \\")
    out.append(r"\bottomrule\end{tabular}\end{table}")

    # Table B: per-case paired tests, tumor and liver DSC, raw
    out.append(r"\begin{table}[H]\centering\small")
    out.append(r"\caption{Per-case paired comparison of DSC (raw output). Mean difference (first minus second loss) "
               r"with 95\% bootstrap CI, number of cases in which each loss scored higher, and Wilcoxon signed-rank "
               r"$p$-values with Holm correction over the six pairs.}")
    out.append(r"\label{tab:paired_cases}")
    out.append(r"\begin{tabular}{llccc}\toprule")
    out.append(r"Comparison & Class & Mean diff. [95\% CI] & Wins (first/second) & $p_{\mathrm{Holm}}$ \\\midrule")
    for subset, cls, label in (("all", "tumor", "Tumor"), ("tumor_present", "tumor", "Tumor (tumor cases)"),
                               ("all", "liver", "Liver")):
        g = pw[(pw.subset == subset) & (pw.variant == "raw") & (pw.cls == cls) & (pw.metric == "dsc")]
        for _, r in g.iterrows():
            out.append(f"{r.a} $-$ {r.b} & {label} & ${r.mean_diff:+.4f}$ [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] & "
                       f"{r.a_better}/{r.b_better} & {fmt(r.p_holm, 3)} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule\end{tabular}\end{table}"
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
