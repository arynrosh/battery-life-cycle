"""Compare the seed-5 FNN and LSTM on the test set: error by run segment, near-full bias,
training-set error, and a cold-start error-vs-time figure (outputs/lstm/lstm_vs_fnn_error_vs_time.png)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from soc.data import Standardizer, WindowDataset, split_frames  # noqa: E402
from soc.features import feature_columns  # noqa: E402
from soc.models import FNN, LSTMRegressor  # noqa: E402

SEED = 5
cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml"))
data = pd.read_parquet(ROOT / cfg["processed_path"])
splits = split_frames(data, cfg["split"])


def load(model):
    ck = torch.load(ROOT / "outputs" / model / f"seed{SEED}" / "model.pt", map_location="cpu", weights_only=False)
    c = ck["config"]
    m = FNN(len(ck["features"]), c["hidden"], c.get("dropout", 0)) if model == "fnn" else \
        LSTMRegressor(len(ck["features"]), c["hidden"], c["layers"])
    m.load_state_dict(ck["state_dict"]); m.eval()
    sc = Standardizer(); sc.mean = np.asarray(ck["scaler"]["mean"]); sc.std = np.asarray(ck["scaler"]["std"])
    return m, ck["features"], sc, c


@torch.no_grad()
def predict(model, df):
    m, cols, sc, c = load(model)
    x = sc(df[cols].to_numpy())
    if model == "fnn":
        return m(torch.from_numpy(x)).numpy().reshape(-1)
    ds = WindowDataset(df, x, c["seq_len"], stride=1)
    dl = torch.utils.data.DataLoader(ds, batch_size=4096)
    return np.concatenate([m(xb).numpy() for xb, _ in dl])


def label(df):
    df = df.copy()
    df["t_min"] = df.groupby("run_id").time_s.transform(lambda s: (s - s.iloc[0]) / 60)
    seg = np.where(df.t_min < 5, "0-5 min", np.where(df.t_min < 10, "5-10 min", "middle"))
    # rest tail: trailing samples with |I| < 0.05 A
    active = df.current.abs() >= 0.05
    last_active = df.t_min.where(active).groupby(df.run_id).transform("max")
    seg = np.where(df.t_min > last_active, "rest", seg)
    df["segment"] = seg
    return df


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
test = label(splits["test"])
for name in ("fnn", "lstm"):
    test[f"err_{name}"] = (predict(name, test) - test.soc) * 100

print("RMSE by segment (SOC points), seed", SEED)
rows = []
for t, g in test.groupby("ambient_c"):
    for name in ("fnn", "lstm"):
        r = {"temp": t, "model": name}
        for s in ["0-5 min", "5-10 min", "middle", "rest"]:
            r[s] = rmse(g.loc[g.segment == s, f"err_{name}"])
        first10 = g.segment.isin(["0-5 min", "5-10 min"])
        r["first10 share sq err %"] = 100 * (g.loc[first10, f"err_{name}"] ** 2).sum() / (g[f"err_{name}"] ** 2).sum()
        r["max |err|"] = g[f"err_{name}"].abs().max()
        rows.append(r)
print(pd.DataFrame(rows).set_index(["temp", "model"]).round(2).to_string())

print("\nMean signed error at 95-100% SOC (test):")
hi = test[test.soc >= 0.95]
print(hi.groupby("ambient_c")[["err_fnn", "err_lstm"]].mean().round(2).to_string())

print("\nTraining-set RMSE (overfitting check):")
tr = splits["train"]
for name in ("fnn", "lstm"):
    print(f"  {name}: train {rmse((predict(name, tr) - tr.soc) * 100):.2f}")

# figure: mean |error| vs time, first 30 min, -20 °C and 25 °C, FNN vs LSTM
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, t in zip(axes, [-20, 25]):
    g = test[(test.ambient_c == t) & (test.t_min < 30) & (test.segment != "rest")]
    for name, color in [("fnn", "#333"), ("lstm", "#d1495b")]:
        curve = g[f"err_{name}"].abs().groupby(g.t_min.floordiv(1)).mean()
        ax.plot(curve.index + 0.5, curve.values, color=color, lw=1.6, label=name.upper())
    ax.set_title(f"{t} °C test runs")
    ax.set_xlabel("time from start of run (min)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("mean |error| (SOC points)")
axes[0].legend()
fig.tight_layout()
out = ROOT / "outputs" / "lstm" / "lstm_vs_fnn_error_vs_time.png"
fig.savefig(out, dpi=150)
print("\nsaved", out)


# shortcut check: start every test run 20 min in (SOC well below 100%), so a flat padded history
# no longer coincides with a full cell. If the LSTM had learned "padding = 100% SOC", its error
# right after this artificial start would be large and positive.
print("\nShortcut check: LSTM on test runs with the first 20 min removed")
late = test[test.t_min >= 20].copy()
late["time_s"] = late.groupby("run_id").time_s.transform(lambda s: s - s.iloc[0])
late = late.reset_index(drop=True)
late["err_cut"] = (predict("lstm", late) - late.soc) * 100
late["t_new"] = late.time_s / 60
rows = []
for t, g in late.groupby("ambient_c"):
    a = g[g.t_new < 2]
    b = g[(g.t_new >= 2) & (g.t_new < 5)]
    full = test[(test.ambient_c == t) & (test.t_min >= 20) & (test.t_min < 22)]
    rows.append({"temp": t, "SOC at cut (%)": 100 * g.groupby("run_id").soc.first().mean(),
                 "RMSE 0-2 min after cut": rmse(a.err_cut), "signed 0-2 min": a.err_cut.mean(),
                 "RMSE 2-5 min after cut": rmse(b.err_cut),
                 "same samples, uncut run": rmse(full.err_lstm)})
print(pd.DataFrame(rows).set_index("temp").round(2).to_string())
