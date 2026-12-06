"""Summarize test/validation results of ridge, FNN and LSTM runs into tables.

    python scripts/results_table.py <run_root> <out_prefix>
e.g. python scripts/results_table.py outputs/archive_no_40C results/exclude_40C
writes <out_prefix>.csv (one row per model x temperature) and <out_prefix>.md (readable tables).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, prefix = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for model in ("linear", "fnn", "lstm"):
    d = root / model
    runs = sorted(d.glob("seed*/metrics.json")) or ([d / "metrics.json"] if (d / "metrics.json").exists() else [])
    if not runs:
        continue
    ms = [json.load(open(p)) for p in runs]
    seeds = [m["seed"] for m in ms]
    def agg(get):
        v = np.array([get(m) for m in ms], float)
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
    base = {"model": {"linear": "Ridge", "fnn": "FNN", "lstm": "LSTM"}[model], "params": ms[0]["params"],
            "seeds": " ".join(map(str, seeds))}
    for scope, get in [("validation", lambda m, k: m["val"][k]), ("test (all)", lambda m, k: m["test"][k])] + \
            [(f"test {t} °C", (lambda t: lambda m, k: m["test_by_temp"][t][k])(t)) for t in ms[0]["test_by_temp"]]:
        r = dict(base, scope=scope)
        for k, name in [("rmse_pct", "rmse"), ("mae_pct", "mae"), ("max_abs_pct", "max_err")]:
            r[f"{name}_mean"], r[f"{name}_std"] = agg(lambda m: get(m, k))
        rows.append(r)
df = pd.DataFrame(rows)
prefix.parent.mkdir(parents=True, exist_ok=True)
df.round(3).to_csv(prefix.with_suffix(".csv"), index=False)

def md(t, index=True):
    """markdown table without the optional tabulate dependency"""
    t = t.reset_index() if index else t
    cols = [str(c) for c in t.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return chr(10).join(out)


fmt = lambda m, s: f"{m:.2f} ± {s:.2f}" if s else f"{m:.2f}"
lines = [f"# Results: {prefix.stem}", "", f"Source: `{root}`. RMSE / MAE / max error in SOC percentage points; "
         "mean ± std over seeds (ridge is deterministic, one run).", ""]
for metric, title in [("rmse", "RMSE"), ("mae", "MAE"), ("max_err", "Max absolute error")]:
    t = df.assign(v=[fmt(a, b) for a, b in zip(df[f"{metric}_mean"], df[f"{metric}_std"])]) \
          .pivot(index="scope", columns="model", values="v")
    temps = sorted((s for s in t.index if s.startswith("test ") and s != "test (all)"),
                   key=lambda s: int(s.split()[1]))
    order = ["validation", "test (all)"] + temps
    t = t.reindex(order)[[c for c in ["Ridge", "FNN", "LSTM"] if c in t.columns]]
    lines += [f"## {title}", "", md(t), ""]
info = df.drop_duplicates("model")[["model", "params", "seeds"]]
lines += ["## Runs", "", md(info, index=False), ""]
prefix.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
