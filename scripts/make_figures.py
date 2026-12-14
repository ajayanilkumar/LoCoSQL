"""Paper figures -> results/figures/*.pdf (+ .png previews).

    python scripts/make_figures.py                 # everything whose inputs exist
    python scripts/make_figures.py --only distance

Figures:
  distance   A-Fig. 2  CCDF of dependency distance per dataset (share of dependencies reaching >= d turns back)
  curves     Fig. 2    EX vs. turn position and EX vs. dependency distance, one line per strategy
  scr        Fig. 3    EX rate by summary-constraint-recall bin, with SCR-vs-judge AUC in the legend

Palette: validated categorical order (dataviz reference palette, light mode); the oracle is drawn as a
neutral dashed reference line, not a categorical series. Text uses text inks, never series colors.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "figures"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
STRATEGY_ORDER = ["none", "window-2", "window-4", "full", "bm25-4", "rsum", "rewrite"]  # oracle = reference
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


# --------------------------------------------------------------------------------------
def fig_distance(datasets: list[str]) -> None:
    from locosql.datasets import load
    from locosql.db import Database
    from locosql.state import analyze

    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for i, name in enumerate(datasets):
        try:
            dl = load(name)
        except FileNotFoundError:
            continue
        dists, cache = [], {}
        for d in dl:
            if d.db_id not in cache:
                try:
                    cache[d.db_id] = Database(d.db_id).column_map()
                except FileNotFoundError:
                    cache[d.db_id] = None
            for st in analyze(d.utterances, d.sqls, cache[d.db_id]):
                dists += st.distances
        if not dists:
            continue
        dists = np.array(dists)
        xs = np.arange(1, max(dists.max(), 1) + 1)
        ccdf = np.array([(dists >= x).mean() * 100 for x in xs])
        keep = ccdf > 0
        ax.plot(xs[keep], ccdf[keep], color=SERIES[i], marker=MARKERS[i], markevery=max(1, keep.sum() // 8),
                label=f"{dl[0].source} (n={len(dists):,})", drawstyle="steps-post")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("dependency distance d (turns)")
    ax.set_ylabel("% of dependencies ≥ d")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "dependency_distance_ccdf")


# --------------------------------------------------------------------------------------
def _summary_rows() -> list[dict]:
    p = ROOT / "results" / "tables" / "eval_summary.json"
    return json.loads(p.read_text()) if p.exists() else []


def fig_curves(dataset_prefix: str = "locosql_v1") -> None:
    rows = [r for r in _summary_rows() if r["dataset"].startswith(dataset_prefix)]
    if not rows:
        print("curves: no eval_summary.json rows yet; run `python -m locosql.eval.cli report ...` first")
        return
    for model in sorted({r["model"] for r in rows}):
        mrows = {r["strategy"]: r for r in rows if r["model"] == model}
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
        for ax, key, xlabel in [(axes[0], "EX_by_position", "turn position"),
                                (axes[1], "EX_by_distance", "max dependency distance of the turn")]:
            for i, strat in enumerate(STRATEGY_ORDER):
                if strat not in mrows:
                    continue
                d = mrows[strat][key]
                xs, ys = list(d.keys()), [np.nan if v is None else v for v in d.values()]
                ax.plot(xs, ys, color=SERIES[i], marker=MARKERS[i], label=strat)
            if "oracle" in mrows:
                d = mrows["oracle"][key]
                ax.plot(list(d.keys()), [np.nan if v is None else v for v in d.values()], color=REF,
                        linestyle="--", marker="", label="oracle state")
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel("execution accuracy (%)")
        axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        save(fig, f"ex_curves__{model}")


def fig_scr(pattern: str = "results/raw/*__rsum__*.jsonl") -> None:
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        print("scr: no rsum runs yet")
        return
    from locosql.eval.metrics import correlation

    import pandas as pd
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    bins = [0, 0.25, 0.5, 0.75, 0.999, 1.0]
    labels = ["<25", "25-50", "50-75", "75-99", "100"]
    width = 0.8 / max(1, len(files))
    for i, f in enumerate(files):
        df = pd.DataFrame([json.loads(l) for l in open(f)])
        df = df[df.scr.notna() & df.ex.notna()]
        if df.empty:
            continue
        df["bin"] = pd.cut(df.scr, bins=bins, labels=labels, include_lowest=True)
        ex = df.groupby("bin", observed=False).ex.mean() * 100
        c_scr = correlation(df.scr, df.ex)
        lab = Path(f).stem.split("__")[1]
        if "judge" in df and df.judge.notna().any():
            j = df[df.judge.notna()]
            lab += f"  AUC: SCR {correlation(j.scr, j.ex)['auc']}, judge {correlation(j.judge, j.ex)['auc']}"
        else:
            lab += f"  AUC(SCR) {c_scr['auc']}"
        ax.bar(np.arange(len(labels)) + i * width, ex.values, width=width * 0.92, color=SERIES[i], label=lab)
    ax.set_xticks(np.arange(len(labels)) + width * (len(files) - 1) / 2, labels)
    ax.set_xlabel("summary constraint recall (%)")
    ax.set_ylabel("execution accuracy (%)")
    ax.legend(loc="upper left", fontsize=6)
    save(fig, "scr_vs_ex")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["distance", "curves", "scr"], default=None)
    ap.add_argument("--datasets", nargs="+",
                    default=["locosql_v1", "locosql_v0", "mmsql_test", "cosql_full", "cosql_dev", "sparc_dev"])
    a = ap.parse_args()
    if a.only in (None, "distance"):
        fig_distance(a.datasets)
    if a.only in (None, "curves"):
        fig_curves()
    if a.only in (None, "scr"):
        fig_scr()


if __name__ == "__main__":
    main()
