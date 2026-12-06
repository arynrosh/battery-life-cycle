"""Side-by-side table: models trained with vs without 40 °C (results/compare_40C.md).

    python scripts/compare_40C.py   # compares outputs/archive_no_40C with outputs
"Same 19 runs" scores the with-40 °C models on the test runs both setups share, so the totals compare
like for like (sample-weighted RMSE from per_run.csv)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WITHOUT, WITH = ROOT / "outputs/archive_no_40C", ROOT / "outputs"
n = pd.read_parquet(ROOT / "data/processed/drive_cycles_1hz.parquet", columns=["run_id"]).run_id.value_counts()


def runs(base, model):
    d = base / model
    s = sorted(p for p in d.glob("seed*") if p.is_dir())
    return s or [d]


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def overall(per_run, drop40):
    r = pd.read_csv(per_run)
    if drop40:
        r = r[r.ambient_c != 40]
    w = r.run_id.map(n)
    return np.sqrt((r.rmse_pct ** 2 * w).sum() / w.sum())


rows = []
for model, name in [("linear", "Ridge"), ("fnn", "FNN"), ("lstm", "LSTM")]:
    a = [json.load(open(p / "metrics.json")) for p in runs(WITHOUT, model)]
    b = [json.load(open(p / "metrics.json")) for p in runs(WITH, model)]
    add = lambda scope, x, y: rows.append({"model": name, "scope": scope, "without 40 °C": x, "with 40 °C": y})
    add("validation (same 5 runs)", ms([m["val"]["rmse_pct"] for m in a]), ms([m["val"]["rmse_pct"] for m in b]))
    add("test, same 19 runs", ms([overall(p / "per_run.csv", False) for p in runs(WITHOUT, model)]),
        ms([overall(p / "per_run.csv", True) for p in runs(WITH, model)]))
    add("test, all runs", ms([m["test"]["rmse_pct"] for m in a]) + " (19)", ms([m["test"]["rmse_pct"] for m in b]) + " (23)")
    for t in ["-20", "-10", "0", "10", "25", "40"]:
        x = ms([m["test_by_temp"][t]["rmse_pct"] for m in a]) if t in a[0]["test_by_temp"] else "–"
        add(f"test {t} °C", x, ms([m["test_by_temp"][t]["rmse_pct"] for m in b]))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/compare_40C.csv", index=False)

lines = ["# Effect of excluding 40 °C", "",
         "Test/validation RMSE in SOC percentage points, mean ± std over seeds 1–5 (ridge: one deterministic run).",
         "'Without 40 °C': 40 °C excluded from training and test (results/exclude_40C.md).",
         "'With 40 °C': all six temperatures (results/include_40C.md).",
         "'Same 19 runs' leaves the four 40 °C test runs out of the with-40 °C score, so both columns cover the same runs.", ""]
for name in ["Ridge", "FNN", "LSTM"]:
    t = df[df.model == name].drop(columns="model")
    lines += [f"## {name}", "", "| scope | without 40 °C | with 40 °C |", "|---|---|---|"]
    lines += [f"| {r.scope} | {r[1]} | {r[2]} |" for r in t.itertuples(index=False)] + [""]
(ROOT / "results/compare_40C.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
