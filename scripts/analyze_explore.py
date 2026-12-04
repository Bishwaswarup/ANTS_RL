#!/usr/bin/env python
"""Summarise the `explore` experiment (visited channel / previous action / mixed
sizes): mean and 95% bootstrap CI over seeds of held-out success and SPL, on
11x11 and zero-shot on larger mazes, for both policy modes.

    python scripts/analyze_explore.py                 # -> results/explore/summary.csv + table
    python scripts/analyze_explore.py --runs runs/explore --mode deterministic
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["base", "visited", "prevact", "sizes", "all"]
ROOT = Path(__file__).resolve().parent.parent


def bootstrap_ci(x, n=5000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def collect(runs: Path) -> pd.DataFrame:
    rows = []
    for ev in sorted(runs.glob("*/seed*/eval.json")):
        d = json.loads(ev.read_text())
        tag, seed = ev.parent.parent.name, int(ev.parent.name.removeprefix("seed"))
        sets = {"11": d["heldout"], "train_dist": d["train_dist"], **d["transfer"]}
        for size, modes in sets.items():
            for mode, s in modes.items():
                rows.append(dict(tag=tag, seed=seed, set=size, mode=mode,
                                 success=s["success_rate"], spl=s["spl"],
                                 steps=s["mean_steps"], wall_hit=s["wall_hit_rate"]))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (tag, st, mode), g in df.groupby(["tag", "set", "mode"]):
        row = dict(tag=tag, set=st, mode=mode, n_seeds=len(g))
        for m in ("success", "spl", "steps", "wall_hit"):
            row[m], row[m + "_lo"], row[m + "_hi"] = bootstrap_ci(g[m])
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs" / "explore"))
    ap.add_argument("--out", default=str(ROOT / "results" / "explore"))
    ap.add_argument("--mode", default="stochastic", choices=["stochastic", "deterministic"])
    a = ap.parse_args()
    df = collect(Path(a.runs))
    if df.empty:
        raise SystemExit(f"no finished runs under {a.runs}")
    summ = summarise(df)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "summary.csv", index=False)
    df.to_csv(out / "runs.csv", index=False)

    sizes = [s for s in ("11", "15", "21", "31") if s in set(summ["set"])]
    tags = [t for t in ORDER if t in set(summ["tag"])]
    for metric, pct in (("success", True), ("spl", False)):
        print(f"\n{metric} ({a.mode} policy, held-out mazes; size x size, mean [95% CI] over seeds)")
        print(f"{'condition':10s} {'n':>2s}  " + "  ".join(f"{s + 'x' + s:>20s}" for s in sizes))
        for t in tags:
            cells = []
            for s in sizes:
                r = summ[(summ.tag == t) & (summ.set == s) & (summ["mode"] == a.mode)]
                if r.empty:
                    cells.append(f"{'-':>20s}")
                    continue
                r = r.iloc[0]
                f = (lambda v: f"{100 * v:.0f}") if pct else (lambda v: f"{v:.2f}")
                cells.append(f"{f(r[metric]) + ' [' + f(r[metric + '_lo']) + ',' + f(r[metric + '_hi']) + ']':>20s}")
            n = int(summ[(summ.tag == t) & (summ["mode"] == a.mode)]["n_seeds"].max())
            print(f"{t:10s} {n:>2d}  " + "  ".join(cells))
    print(f"\nwrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
