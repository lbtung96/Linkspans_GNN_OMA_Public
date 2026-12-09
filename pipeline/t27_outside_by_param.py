"""Main network on the outside-range set, by extrapolated parameter and side (paper Section 3.5).

    python tools/run_stage.py pipeline/t27_outside_by_param.py

Read only: data/T24_unseen_out/summary.csv (extrap_param, extrap_side) and the stored per-structure scores
results/T27_downstream_orient/score/T24_unseen_out/per_sample.csv.gz (t27_main_N2000, best_model). Each structure's
MAC and frequency MAE are averaged over the three seeds first. Bootstrap: 2000 structure resamples within each group,
seed 20261204. No network is loaded.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/T27_downstream_orient/outside_by_param")


def main() -> int:
    s = pd.read_csv("data/T24_unseen_out/summary.csv")[["sample", "Ng", "extrap_param", "extrap_side"]]
    p = pd.read_csv("results/T27_downstream_orient/score/T24_unseen_out/per_sample.csv.gz")
    p = p[(p.group == "t27_main_N2000") & (p.ckpt == "best_model")]
    m = p.groupby("sample")[["mac_mean", "freq_mae_hz"]].mean().reset_index()
    m["sample"] = m["sample"].astype(str)
    s["key"] = s["sample"].astype(str)
    d = m.merge(s, left_on="sample", right_on="key", how="inner")
    assert len(d) == 500, len(d)
    rng = np.random.default_rng(20261204)
    rows = []
    for (par, side), g in list(d.groupby(["extrap_param", "extrap_side"])) + [(("all", "all"), d)]:
        v = g[["mac_mean", "freq_mae_hz"]].to_numpy()
        bs = np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(param=par, side=side, n=len(g), mac=v[:, 0].mean(), mac_lo=lo[0], mac_hi=hi[0],
                         freq_mae=v[:, 1].mean(), f_lo=lo[1], f_hi=hi[1]))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "by_param.csv", index=False)
    lines = ["# Outside-range set by extrapolated parameter", "",
             "Main network (t27_main_N2000, best_model): each structure's MAC and frequency MAE averaged over the three "
             "seeds, grouped by the parameter set outside its training range and the side. 95 % percentile intervals: "
             "2000 structure resamples within each group, seed 20261204. Inputs (read only): "
             "data/T24_unseen_out/summary.csv, results/T27_downstream_orient/score/T24_unseen_out/per_sample.csv.gz.", "",
             "| param | side | n | MAC [95 %] | frequency MAE Hz [95 %] |", "|---|---|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['param']} | {r['side']} | {r['n']} | {r['mac']:.4f} [{r['mac_lo']:.4f}, {r['mac_hi']:.4f}] "
                     f"| {r['freq_mae']:.4f} [{r['f_lo']:.4f}, {r['f_hi']:.4f}] |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
