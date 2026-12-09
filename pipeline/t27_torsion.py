"""T27 validation torsion table; uses T26's fixed shape-loss escape threshold."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as D
import d_score as S
import t26_torsion as T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--only", default=None, help="one T27 name for a tiny check")
    ap.add_argument("--limit", type=int, default=None, help="validation structures if scoring a missing row")
    a = ap.parse_args()
    D.set_mock(a.mock)
    names = D.t27_group_names("t27mock") if a.mock else list(D.t27_all_specs())
    if a.only:
        names = [n for n in names if n == a.only]
    if not names:
        raise SystemExit("no matching T27 networks")
    root = D.T27_RESULTS / ("_mock" if a.mock else "")
    scores = T.read_scores([root / "score"])
    threshold = json.loads(T.OUT.joinpath("thresholds.json").read_text(encoding="utf-8"))["threshold_T"]
    rows = []
    for name in names:
        rd = D.resolve_run(name)
        meta = T.run_meta(rd)
        if meta is None:
            raise FileNotFoundError(f"missing complete run: {rd}")
        score = scores.get((name, "val")) if a.limit is None else None
        if score is None:
            result = S.score_task((name, "val", ("best_model",), "v2", a.limit, None, a.mock))
            per = result["rows"]
            score = {f"mac_{m}": sum(float(r[f"mac_{m}"]) for r in per) / len(per) for m in T.MODES}
            score["n"] = len(per)
        h = T.history(rd)
        row = {"run": name, "source_run": rd.name, "kind": ("mock" if a.mock else D.t27_all_specs()[name].kind),
               "N": meta["N"], "seed": meta["seed"], "split_draw": meta["split_draw"], "val_n": int(score["n"]),
               "best_epoch": meta["best_epoch"], "threshold_T": threshold,
               "escape_epoch": T.escape_epoch(h, threshold)}
        row.update({f"val_mac_{m}": float(score[f"mac_{m}"]) for m in T.MODES})
        row["val_mac_mean"] = sum(row[f"val_mac_{m}"] for m in T.MODES) / 4
        row["torsion_identified"] = row["val_mac_T1"] >= 0.8 and row["val_mac_T2"] >= 0.8
        rows.append(row)
    out = root / "torsion" / ("mock_runs.csv" if a.mock else "runs.csv")
    T.write_csv(out, rows)
    print(f"{out}: {len(rows)} networks, {sum(r['torsion_identified'] for r in rows)} identified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
