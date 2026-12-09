"""T25 (WP-B part 1) - nested train/validation splits with fixed roles (reviewer comment EC-27).

    python tools/run_stage.py pipeline/d_splits.py

The archive's sweep (data/splits, fr_common.SWEEP_N) built every union U_N = train_N + val_N as the first
N/4 structures of each girder count Ng in pool order (pool.txt = first 1250 per Ng, ascending sample
index), so the unions are nested.  But the 85/15 train/validation split was redrawn at every N, so a
structure that validates at N = 2000 trains at N = 5000 (253 of the 300 N2000 validation structures).

Here every union is kept exactly as it was (the stored records stay usable) and each pool structure gets
ONE role for good, assigned along its Ng's pool order with a low-discrepancy rule: position i (0-based,
within its Ng) is validation iff

    floor(0.15 (i + 1) + 1/2) > floor(0.15 i + 1/2)          [integer form: (3 (i + 1) + 10) // 20 > (3 i + 10) // 20]

i.e. the running count of validation structures in the first m positions is round(0.15 m).  So in every
U_N (m = N/4 per Ng) the validation share per Ng is round(0.15 N / 4), which is exactly the old per-N
count (4, 8, 15, 23, 30, 38, 75, 188 for N = 100 .. 5000): the sizes do not move, the membership does.
train_N and val_N are both nested in N, no structure ever changes role, test.txt is copied untouched.

Writes data/splits_v2/ (the lists; data/ is gitignored), a copy of the lists, summary.csv and checks.json
in results/T25_downstream/splits/ (versioned).

    python tools/run_stage.py pipeline/d_splits.py --draws          # EC-27 option (b): split draws 1-7 (2026-11-27: 3-7 added)

Per-seed nested split DRAWS (added 2026-11-26; draws 3-7 for the extra sweep seeds 126-130 added 2026-11-27, same base and
construction, so draws 0-2 are byte-identical to before and are only rewritten if their bytes would change).  data/splits_v2
above is draw 0 (training seed 123) and is not touched.  Draws d = 1..7 (seed 123 + d) re-order each Ng's 1250 pool structures:

    rng   = default_rng(SeedSequence([20261321, d, Ng]))
    order = U2000_Ng[rng.permutation(500)] + rest_Ng[rng.permutation(750)]     (U2000_Ng in pool order)

U_N = the first N/4 of the order per Ng, the role of position i = is_val(i) (the same rounding rule).  So, within a
draw, U_N, train_N and val_N are nested in N and no structure is ever both validation and training; U_N for N < 2000
differs between draws (subset variability), U_2000 and U_5000 are the same SETS in every draw (their roles differ),
and the per-N sizes equal draw 0's.  Lists are written in draw 0's convention (Ng blocks, ascending sample index)
to data/splits_v2/draw<d>/ and copied to results/T25_downstream/splits/draw<d>/; checks (sizes, nesting,
disjointness, overlap with the other draws at every N) to results/T25_downstream/splits/draws_checks.json and
draws_summary.csv.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fr_common as C  # noqa: E402

REPO = C.REPO
OLD = C.SPLITS
NEW = C.DATA / "splits_v2"
OUT = REPO / "results" / "T25_downstream" / "splits"
T13_N2000 = C.DATA / "T13" / "trainval_N2000" / "samples"
VAL_SHARE_NUM, VAL_SHARE_DEN = 3, 20          # 0.15


def ng_of(name: str) -> int:
    return int(re.search(r"_Ng(\d)_", name).group(1))


def idx_of(name: str) -> int:
    return int(Path(name).stem.split("_")[1])


def read(p: Path) -> list[str]:
    return [s.strip() for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def is_val(pos: int) -> bool:
    """Validation role of the pos-th (0-based) pool structure of an Ng: floor(0.15 (pos + 1) + 1/2) steps up."""
    f = lambda m: (VAL_SHARE_NUM * m + VAL_SHARE_DEN // 2) // VAL_SHARE_DEN  # noqa: E731
    return f(pos + 1) > f(pos)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_list(p: Path, names: list[str]) -> None:
    # the old lists are CRLF; the same bytes keep pool.txt / test.txt identical to data/splits
    with Path(p).open("w", encoding="utf-8", newline="") as fh:
        fh.write("".join(n + "\r\n" for n in names))


def main() -> int:
    NEW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pool = read(OLD / "pool.txt")
    test = read(OLD / "test.txt")
    by_ng = {g: [n for n in pool if ng_of(n) == g] for g in C.NG_VALUES}
    for g, lst in by_ng.items():
        assert lst == sorted(lst, key=idx_of) and len(lst) == C.POOL_PER_NG, f"pool order of Ng {g}"
    role = {n: ("val" if is_val(i) else "train") for g in C.NG_VALUES for i, n in enumerate(by_ng[g])}

    rows, checks = [], {"N": {}}
    prev_u = prev_tr = prev_va = None
    old_rank = {}                                  # name -> role at the largest N of the old sweep it appears in
    for n in C.SWEEP_N:
        per = n // 4
        union = [nm for g in C.NG_VALUES for nm in by_ng[g][:per]]
        tr = [nm for nm in union if role[nm] == "train"]
        va = [nm for nm in union if role[nm] == "val"]
        # order within a list: the old lists' convention is ascending index (Ng blocks in order)
        write_list(NEW / f"N{n}_train.txt", tr)
        write_list(NEW / f"N{n}_val.txt", va)
        old_tr, old_va = read(OLD / f"N{n}_train.txt"), read(OLD / f"N{n}_val.txt")
        old_u = set(old_tr) | set(old_va)
        su, st, sv = set(union), set(tr), set(va)
        c = {
            "n_union": len(union), "n_train": len(tr), "n_val": len(va),
            "union_equals_old_union": su == old_u,
            "old_n_train": len(old_tr), "old_n_val": len(old_va),
            "same_val_count_as_old": len(va) == len(old_va),
            "union_nested_in_next": None, "train_nested": None, "val_nested": None,
            "train_val_disjoint": not (st & sv),
            "disjoint_from_test": not (su & set(test)),
            "val_in_old_val": len(sv & set(old_va)), "val_in_old_train": len(sv & set(old_tr)),
            "train_in_old_val": len(st & set(old_va)),
            "val_share_per_Ng": {str(g): sum(ng_of(x) == g for x in va) / per for g in C.NG_VALUES},
            "n_val_per_Ng": {str(g): sum(ng_of(x) == g for x in va) for g in C.NG_VALUES},
            "n_train_per_Ng": {str(g): sum(ng_of(x) == g for x in tr) for g in C.NG_VALUES},
            "old_val_overlap_with_new_val_frac": len(sv & set(old_va)) / max(len(old_va), 1),
        }
        if prev_u is not None:
            c_prev = checks["N"][str(prev_n)]
            c_prev["union_nested_in_next"] = prev_u <= su
            c_prev["train_nested"] = prev_tr <= st
            c_prev["val_nested"] = prev_va <= sv
        checks["N"][str(n)] = c
        prev_u, prev_tr, prev_va, prev_n = su, st, sv, n
        for g in C.NG_VALUES:
            rows.append({"N": n, "Ng": g, "n_train": c["n_train_per_Ng"][str(g)], "n_val": c["n_val_per_Ng"][str(g)]})
        rows.append({"N": n, "Ng": "all", "n_train": len(tr), "n_val": len(va)})
    last = checks["N"][str(C.SWEEP_N[-1])]
    last["union_nested_in_next"] = last["train_nested"] = last["val_nested"] = None

    # pool + test
    write_list(NEW / "pool.txt", pool)                 # CRLF as the old file: byte-identical
    shutil.copyfile(OLD / "test.txt", NEW / "test.txt")
    # fixed roles: no structure val at one N and train at another (all lists agree with the one role map)
    roles_ok = True
    n_role_changes = 0
    for n in C.SWEEP_N:
        for nm in read(NEW / f"N{n}_train.txt"):
            roles_ok &= role[nm] == "train"
        for nm in read(NEW / f"N{n}_val.txt"):
            roles_ok &= role[nm] == "val"
    # old splits for contrast: structures whose role changes between consecutive N
    for a, b in zip(C.SWEEP_N[:-1], C.SWEEP_N[1:]):
        oa_v, ob_t = set(read(OLD / f"N{a}_val.txt")), set(read(OLD / f"N{b}_train.txt"))
        checks["N"][str(a)]["old_val_at_N_that_is_train_at_next_N"] = len(oa_v & ob_t)
        na_v, nb_t = set(read(NEW / f"N{a}_val.txt")), set(read(NEW / f"N{b}_train.txt"))
        checks["N"][str(a)]["new_val_at_N_that_is_train_at_next_N"] = len(na_v & nb_t)
        n_role_changes += len(na_v & nb_t)
    n2000_val_old, n5000_tr_old = set(read(OLD / "N2000_val.txt")), set(read(OLD / "N5000_train.txt"))
    # U_2000 vs the T13 own-record folder
    t13 = {p.name for p in T13_N2000.glob("*.npz")} if T13_N2000.exists() else None
    u2000 = set(read(NEW / "N2000_train.txt")) | set(read(NEW / "N2000_val.txt"))
    u5000 = set(read(NEW / "N5000_train.txt")) | set(read(NEW / "N5000_val.txt"))
    checks.update({
        "rule": "position i within its Ng's pool order is val iff floor(0.15(i+1)+1/2) > floor(0.15 i+1/2)",
        "pool_n": len(pool), "pool_per_Ng": {str(g): len(by_ng[g]) for g in C.NG_VALUES},
        "test_n": len(test), "test_identical_to_old": read(NEW / "test.txt") == test
        and sha(NEW / "test.txt") == sha(OLD / "test.txt"),
        "pool_identical_to_old": sha(NEW / "pool.txt") == sha(OLD / "pool.txt"),
        "pool_disjoint_from_test": not (set(pool) & set(test)),
        "all_unions_equal_old_unions": all(v["union_equals_old_union"] for v in checks["N"].values()),
        "unions_nested": all(v["union_nested_in_next"] for k, v in checks["N"].items() if k != str(C.SWEEP_N[-1])),
        "train_nested": all(v["train_nested"] for k, v in checks["N"].items() if k != str(C.SWEEP_N[-1])),
        "val_nested": all(v["val_nested"] for k, v in checks["N"].items() if k != str(C.SWEEP_N[-1])),
        "roles_fixed_across_N": bool(roles_ok),
        "n_val_to_train_changes_over_consecutive_N_new": n_role_changes,
        "n_val_to_train_changes_over_consecutive_N_old": sum(
            checks["N"][str(a)]["old_val_at_N_that_is_train_at_next_N"] for a in C.SWEEP_N[:-1]),
        "old_N2000_val_in_old_N5000_train": len(n2000_val_old & n5000_tr_old),
        "new_N2000_val_in_new_N5000_train": len(set(read(NEW / "N2000_val.txt")) & set(read(NEW / "N5000_train.txt"))),
        "all_val_counts_equal_old": all(v["same_val_count_as_old"] for v in checks["N"].values()),
        "U2000_n": len(u2000), "U2000_equals_T13_trainval_N2000_files": (t13 == u2000) if t13 is not None else None,
        "T13_trainval_N2000_n_files": len(t13) if t13 is not None else None,
        "U5000_minus_U2000_n": len(u5000 - u2000),
    })
    checks["pass"] = bool(
        checks["all_unions_equal_old_unions"] and checks["unions_nested"] and checks["train_nested"]
        and checks["val_nested"] and checks["roles_fixed_across_N"] and checks["test_identical_to_old"]
        and checks["pool_identical_to_old"] and checks["pool_disjoint_from_test"]
        and checks["all_val_counts_equal_old"] and checks["n_val_to_train_changes_over_consecutive_N_new"] == 0
        and all(v["train_val_disjoint"] and v["disjoint_from_test"] for v in checks["N"].values())
        and checks["U2000_equals_T13_trainval_N2000_files"] in (True, None))
    # copy to the versioned results folder, then hash both sides
    names = [f"N{n}_{r}.txt" for n in C.SWEEP_N for r in ("train", "val")] + ["pool.txt", "test.txt"]
    for nm in names:
        shutil.copyfile(NEW / nm, OUT / nm)
    checks["sha256"] = {nm: sha(NEW / nm) for nm in names}
    checks["sha256_old"] = {nm: sha(OLD / nm) for nm in names}
    checks["copy_in_results_identical"] = all(sha(OUT / nm) == checks["sha256"][nm] for nm in names)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    with (OUT / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("N,Ng,n_train,n_val\n")
        for r in rows:
            fh.write(f"{r['N']},{r['Ng']},{r['n_train']},{r['n_val']}\n")
    print(json.dumps({k: v for k, v in checks.items() if k not in ("N", "sha256", "sha256_old")}, indent=1))
    for n in C.SWEEP_N:
        v = checks["N"][str(n)]
        print(f"N{n}: train {v['n_train']} val {v['n_val']} (old {v['old_n_train']}/{v['old_n_val']}); "
              f"new val in old val {v['val_in_old_val']}, in old train {v['val_in_old_train']}; "
              f"new train in old val {v['train_in_old_val']}")
    print("SPLITS PASS" if checks["pass"] else "SPLITS FAIL")
    return 0 if checks["pass"] else 1


DRAW_BASE = 20261321                          # seed registry (DATA.md): the draw's order, SeedSequence([base, draw, Ng])
DRAWS = (1, 2, 3, 4, 5, 6, 7)                # draw d <-> training seed 123 + d (d_common.SPLIT_DRAW)


def write_list_if_changed(p: Path, names: list[str]) -> None:
    """write_list, but an existing file with identical bytes is left alone (a training run may be reading draws 0-2)."""
    new = "".join(n + "\r\n" for n in names).encode("utf-8")
    if Path(p).exists() and Path(p).read_bytes() == new:
        return
    write_list(p, names)


def copy_if_changed(src: Path, dst: Path) -> None:
    if Path(dst).exists() and Path(dst).read_bytes() == Path(src).read_bytes():
        return
    shutil.copyfile(src, dst)


def draw_lists(draw: int) -> dict[int, tuple[list[str], list[str]]]:
    """N -> (train_N, val_N) of split draw `draw` (0 = data/splits_v2's rule along pool order)."""
    pool = read(NEW / "pool.txt")
    by_ng = {g: [n for n in pool if ng_of(n) == g] for g in C.NG_VALUES}
    order = {}
    for g in C.NG_VALUES:
        lst = by_ng[g]
        if draw == 0:
            order[g] = list(lst)
            continue
        import numpy as np
        rng = np.random.default_rng(np.random.SeedSequence([DRAW_BASE, int(draw), int(g)]))
        u, rest = lst[:500], lst[500:]
        order[g] = [u[i] for i in rng.permutation(len(u))] + [rest[i] for i in rng.permutation(len(rest))]
    role = {nm: ("val" if is_val(i) else "train") for g in C.NG_VALUES for i, nm in enumerate(order[g])}
    key = lambda nm: (ng_of(nm), idx_of(nm))  # noqa: E731
    out = {}
    for n in C.SWEEP_N:
        union = [nm for g in C.NG_VALUES for nm in order[g][: n // 4]]
        out[n] = (sorted([x for x in union if role[x] == "train"], key=key), sorted([x for x in union if role[x] == "val"], key=key))
    return out


def main_draws() -> int:
    test = set(read(NEW / "test.txt"))
    d0 = draw_lists(0)
    for n in C.SWEEP_N:          # draw 0 recomputed = the stored data/splits_v2 lists
        if d0[n][0] != read(NEW / f"N{n}_train.txt") or d0[n][1] != read(NEW / f"N{n}_val.txt"):
            raise SystemExit(f"draw 0 recomputed differs from data/splits_v2 at N {n}")
    lists = {0: d0}
    checks: dict = {"base": DRAW_BASE, "rule": "per Ng: permutation of U_2000 members, then of the other pool members, "
                    "SeedSequence([base, draw, Ng]); U_N = first N/4 per Ng; roles is_val(position)", "draws": {}}
    rows = []
    for d in DRAWS:
        lists[d] = draw_lists(d)
        dd = NEW / f"draw{d}"
        od = OUT / f"draw{d}"
        dd.mkdir(parents=True, exist_ok=True)
        od.mkdir(parents=True, exist_ok=True)
        for n, (tr, va) in lists[d].items():
            for r, lst in (("train", tr), ("val", va)):
                write_list_if_changed(dd / f"N{n}_{r}.txt", lst)
                copy_if_changed(dd / f"N{n}_{r}.txt", od / f"N{n}_{r}.txt")
    for d in (0,) + DRAWS:
        c = {"N": {}}
        prev = None
        role_seen: dict[str, str] = {}
        role_conflicts = 0
        for n in C.SWEEP_N:
            tr, va = lists[d][n]
            st, sv = set(tr), set(va)
            su = st | sv
            r = {"n_train": len(tr), "n_val": len(va), "n_union": len(su),
                 "n_val_per_Ng": {str(g): sum(ng_of(x) == g for x in va) for g in C.NG_VALUES},
                 "sizes_equal_draw0": (len(tr), len(va)) == (len(d0[n][0]), len(d0[n][1])),
                 "per_Ng_union_equal": all(sum(ng_of(x) == g for x in su) == n // 4 for g in C.NG_VALUES),
                 "train_val_disjoint": not (st & sv), "disjoint_from_test": not (su & test),
                 "union_overlap_with_draw": {}, "val_overlap_with_draw": {}}
            for e in (0,) + DRAWS:
                if e != d:
                    ue = set(lists[e][n][0]) | set(lists[e][n][1])
                    r["union_overlap_with_draw"][str(e)] = len(su & ue)
                    r["val_overlap_with_draw"][str(e)] = len(sv & set(lists[e][n][1]))
            if prev is not None:
                c["N"][str(prev[0])].update({"union_nested_in_next": prev[1] | prev[2] <= su, "train_nested": prev[1] <= st,
                                             "val_nested": prev[2] <= sv})
            for x in tr:
                role_conflicts += role_seen.setdefault(x, "train") != "train"
            for x in va:
                role_conflicts += role_seen.setdefault(x, "val") != "val"
            c["N"][str(n)] = r
            prev = (n, st, sv)
            rows.append({"draw": d, "N": n, "n_train": len(tr), "n_val": len(va),
                         **{f"union_overlap_draw{e}": r["union_overlap_with_draw"].get(str(e), len(su)) for e in (0,) + DRAWS},
                         **{f"val_overlap_draw{e}": r["val_overlap_with_draw"].get(str(e), len(sv)) for e in (0,) + DRAWS}})
        u2000 = set(lists[d][2000][0]) | set(lists[d][2000][1])
        u5000 = set(lists[d][5000][0]) | set(lists[d][5000][1])
        u2000_0 = set(d0[2000][0]) | set(d0[2000][1])
        u5000_0 = set(d0[5000][0]) | set(d0[5000][1])
        nest = [v for k, v in c["N"].items() if k != str(C.SWEEP_N[-1])]
        c.update({"role_conflicts_within_draw": role_conflicts,
                  "nested": all(v["union_nested_in_next"] and v["train_nested"] and v["val_nested"] for v in nest),
                  "U2000_equals_draw0_U2000": u2000 == u2000_0, "U5000_equals_draw0_U5000": u5000 == u5000_0,
                  "sizes_equal_draw0": all(v["sizes_equal_draw0"] for v in c["N"].values()),
                  "disjoint": all(v["train_val_disjoint"] and v["disjoint_from_test"] and v["per_Ng_union_equal"]
                                  for v in c["N"].values())})
        c["pass"] = bool(c["role_conflicts_within_draw"] == 0 and c["nested"] and c["U2000_equals_draw0_U2000"]
                         and c["U5000_equals_draw0_U5000"] and c["sizes_equal_draw0"] and c["disjoint"])
        if d:
            c["sha256"] = {f"N{n}_{r}.txt": sha(NEW / f"draw{d}" / f"N{n}_{r}.txt") for n in C.SWEEP_N for r in ("train", "val")}
            c["copy_in_results_identical"] = all(sha(OUT / f"draw{d}" / k) == v for k, v in c["sha256"].items())
            c["pass"] &= c["copy_in_results_identical"]
        checks["draws"][str(d)] = c
    # the U_2000 members of draws 1-2 are T13's trainval_N2000 files (the mask data cover them)
    checks["pass"] = all(v["pass"] for v in checks["draws"].values())
    (OUT / "draws_checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    keys = list(rows[0])
    with (OUT / "draws_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    for r in rows:
        print(" ".join(f"{k} {v}" for k, v in r.items()))
    for d, c in checks["draws"].items():
        print(f"draw {d}: pass {c['pass']}  nested {c['nested']}  role conflicts {c['role_conflicts_within_draw']}  "
              f"U2000 same {c['U2000_equals_draw0_U2000']}  U5000 same {c['U5000_equals_draw0_U5000']}")
    print("DRAWS PASS" if checks["pass"] else "DRAWS FAIL")
    return 0 if checks["pass"] else 1


if __name__ == "__main__":
    sys.exit(main_draws() if "--draws" in sys.argv[1:] else main())
