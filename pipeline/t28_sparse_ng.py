"""T28 stored sparse scores by girder count; no network is loaded."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import d_common as D

COLS = ("mac_mean", "freq_mae_hz") + tuple(f"mac_{m}" for m in D.MODES) + tuple(f"ferr_{m}" for m in D.MODES)
VARIANTS = [f"outer_n{k}" for k in range(1, 9)] + ["full", "zeros"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def kind(net):
    if net.startswith("t27_main_N2000_s") or net.startswith("t27m_main"):
        return "dense"
    if net.startswith("t28_mask_outer_N2000_s") or net.startswith("t28m_mask_outer"):
        return "mask"
    return None


def arrays(rows, group, ng, variant):
    take = [r for r in rows if kind(r["net"]) == group and r["variant"] == variant
            and (ng == "all" or int(r["Ng"]) == ng)]
    nets = sorted({r["net"] for r in take})
    samples = sorted({r["sample"] for r in take})
    tab = {(r["net"], r["sample"]): r for r in take}
    if not take or len(tab) != len(nets) * len(samples):
        return None
    x = {c: np.array([[float(tab[n, s][c]) for s in samples] for n in nets]) for c in COLS}
    ns = np.array([float(tab[nets[0], s]["n_sensors"]) for s in samples])
    strata = np.array([int(tab[nets[0], s]["Ng"]) for s in samples])
    return nets, samples, x, ns, strata


def boot_indices(strata):
    rng = np.random.default_rng(D.BOOT_SEED)
    out = np.empty((D.BOOT_N, len(strata)), dtype=int)
    for g in sorted(set(strata)):
        ix = np.flatnonzero(strata == g)
        out[:, ix] = rng.choice(ix, size=(D.BOOT_N, len(ix)), replace=True)
    return out


def ci(x, ix):
    return [float(v) for v in np.percentile(x[ix].mean(axis=1), [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    root = D.T28_RESULTS / ("_mock" if a.mock else "") / "sparse" / "paper_varexc"
    src = root / "per_sample.csv.gz"
    if not src.exists():
        raise SystemExit(f"missing {src}")
    rows = D.read_csv(src)
    summary, paired, seeds, layout, old = [], [], [], [], []
    for ng in (2, 3, 4, 5, "all"):
        for variant in VARIANTS:
            groups = {}
            for group in ("dense", "mask"):
                got = arrays(rows, group, ng, variant)
                if got is None:
                    continue
                nets, samples, x, ns, strata = got
                if not a.mock and len(nets) != 3:
                    raise RuntimeError(f"{group} {ng} {variant}: expected 3 seeds, got {len(nets)}")
                ix = boot_indices(strata)
                row = dict(group=group, Ng=ng, variant=variant, n_structures=len(samples), n_seeds=len(nets),
                           n_sensors_mean=float(ns.mean()), n_sensors_min=float(ns.min()), n_sensors_max=float(ns.max()))
                for c in COLS:
                    row[c] = float(x[c].mean(axis=1).mean())
                    if c in ("mac_mean", "freq_mae_hz"):
                        row[f"{c}_lo"], row[f"{c}_hi"] = ci(x[c].mean(axis=0), ix)
                        row[f"{c}_seed_sd"] = D.sd(x[c].mean(axis=1))
                summary.append(row)
                for i, net in enumerate(nets):
                    seeds.append(dict(net=net, group=group, Ng=ng, variant=variant, n_structures=len(samples),
                                      **{c: float(x[c][i].mean()) for c in COLS}))
                groups[group] = got
            if len(groups) == 2:
                dn, ds, dx, _, st = groups["dense"]
                mn, ms, mx, _, _ = groups["mask"]
                if ds != ms:
                    raise RuntimeError(f"unpaired structures: {ng} {variant}")
                ix = boot_indices(st)
                row = dict(Ng=ng, variant=variant, n_structures=len(ds))
                for c in ("mac_mean", "freq_mae_hz"):
                    delta = mx[c].mean(axis=0) - dx[c].mean(axis=0)
                    row[f"{c}_mask_minus_dense"] = float(delta.mean())
                    row[f"{c}_lo"], row[f"{c}_hi"] = ci(delta, ix)
                paired.append(row)
            if isinstance(ng, int) and variant.startswith("outer_n"):
                k = int(variant.split("n")[-1])
                rr = [r for r in rows if int(r["Ng"]) == ng and r["variant"] == variant]
                bad = sorted({r["sample"] for r in rr if int(r["n_sensors"]) != 2*k})
                layout.append(dict(Ng=ng, level=k, n_structures=len({r["sample"] for r in rr}),
                                   n_wrong=len(bad), samples=";".join(bad), reason="station node collapse or unavailable" if bad else ""))
    oldsrc = D.T27_RESULTS / "sparse" / "paper_varexc" / "per_sample.csv.gz"
    if oldsrc.exists():
        oldrows = D.read_csv(oldsrc)
        for ng in (2, 3, 4, 5, "all"):
            for v in [f"outer_n{k}" for k in (1,2,3,4,5,6,8)] + ["full", "zeros"]:
                new = arrays(rows, "mask", ng, v)
                ref = [r for r in oldrows if r["net"].startswith("t27_mask_N2000_s") and r["variant"] == v
                       and (ng == "all" or int(r["Ng"]) == ng)]
                if new and ref:
                    old.append(dict(Ng=ng, variant=v, n_structures=len(new[1]),
                                    old_mac_mean=float(np.mean([float(r["mac_mean"]) for r in ref])),
                                    new_mac_mean=float(new[2]["mac_mean"].mean()),
                                    old_freq_mae_hz=float(np.mean([float(r["freq_mae_hz"]) for r in ref])),
                                    new_freq_mae_hz=float(new[2]["freq_mae_hz"].mean())))
    for name, tab in (("ng_summary", summary), ("ng_paired", paired), ("ng_seed", seeds),
                      ("layout_check", layout), ("old_mask_compare", old)):
        D.write_csv(root / f"{name}.csv", tab or [{"note": "no matching rows"}])
    # own meta file: d_sparse's meta.json in the same folder is left as d_sparse wrote it
    D.write_json(root / "ng_meta.json", {"inputs": {str(p): digest(p) for p in (src, oldsrc) if p.exists()},
                                         "bootstrap": {"replicates": D.BOOT_N, "seed": D.BOOT_SEED,
                                                       "unit": "structure within Ng; same indices across seeds"},
                                         "mock": a.mock})
    print(f"wrote {root}: summary {len(summary)}, paired {len(paired)}, seed {len(seeds)}, layout {len(layout)}")


if __name__ == "__main__":
    main()
