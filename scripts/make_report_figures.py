"""Redraw every report figure in one consistent style, sized for a 3.5 in IEEE column.

    python scripts/make_report_figures.py          # -> outputs/report_figures/figNN_*.png

Uses the seed-5 FNN / LSTM, ridge regression refitted on the training set (it is deterministic),
and the cached feature-group checkpoints in outputs/feature_group_{a,b,c}/.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.lines
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from soc.data import Standardizer, WindowDataset, split_frames  # noqa: E402
from soc.features import (add_charge_features_per_run, add_resistance_features_per_run,  # noqa: E402
                          add_warming_features_per_run, feature_columns)
from soc.models import FNN, LSTMRegressor  # noqa: E402

OUT = ROOT / "outputs" / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 5
W = 3.5  # column width, inches

# ---------------- style ----------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TEMP_C = {-20: "#1757ac", -10: "#519ced", 0: "#00a888", 10: "#f47230", 25: "#c42b2c", 40: "#8e2a6e"}
MODEL_C = {"true": INK, "ridge": "#8c8c8c", "fnn": "#257de0", "lstm": "#f47230"}
CAT = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "lines.linewidth": 1.1,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.unicode_minus": True,
})
T = lambda t: (f"−{abs(t)} °C" if t < 0 else f"{t} °C")


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


def top_legend(ax, ncol, handles=None, labels=None, y=1.02):
    """legend in a row above the axes, left-aligned with the plot."""
    kw = dict(handles=handles, labels=labels) if handles else {}
    ax.legend(**kw, ncol=ncol, loc="lower left", bbox_to_anchor=(0, y), borderaxespad=0,
              handlelength=1.6, columnspacing=1.2)


def minus(x):
    return f"{x:+.1f}".replace("-", "−")


def shade_window(ax, label=True):
    ax.axvspan(0, 5, color="#efefef", zorder=0, lw=0)
    if label:
        ax.text(2.5, 0.97, "300 s window\nfilling", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=5.5, color=INK2)


# ---------------- data and predictions ----------------
cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml"))
data = pd.read_parquet(ROOT / cfg["processed_path"])
data = add_charge_features_per_run(data, [120, 300, 600])
data = add_warming_features_per_run(data, [120])
data = add_resistance_features_per_run(data)
splits = split_frames(data, cfg["split"])
BASE = feature_columns(cfg["rolling_windows_s"])


def label(df):
    df = df.copy()
    df["t_min"] = df.groupby("run_id").time_s.transform(lambda s: (s - s.iloc[0]) / 60)
    active = df.current.abs() >= 0.05
    last_active = df.t_min.where(active).groupby(df.run_id).transform("max")
    df["rest"] = df.t_min > last_active
    df["dT"] = df.groupby("run_id").temp_c.transform(lambda s: s - s.iloc[0])
    return df


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    if "seq_len" in c:
        m = LSTMRegressor(len(ck["features"]), c["hidden"], c["layers"])
    else:
        m = FNN(len(ck["features"]), c["hidden"], c.get("dropout", 0))
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["features"], np.asarray(ck["scaler"]["mean"]), np.asarray(ck["scaler"]["std"]), c


@torch.no_grad()
def predict(path, df):
    m, cols, mu, sd, c = load_ckpt(path)
    x = ((df[cols].to_numpy() - mu) / (sd)).astype(np.float32)
    if "seq_len" in c:
        dl = torch.utils.data.DataLoader(WindowDataset(df, x, c["seq_len"], stride=1), batch_size=4096)
        return np.concatenate([m(xb).numpy() for xb, _ in dl])
    return m(torch.from_numpy(x)).numpy().reshape(-1)


test = label(splits["test"])
test["fnn"] = predict(ROOT / f"outputs/fnn/seed{SEED}/model.pt", test)
test["lstm"] = predict(ROOT / f"outputs/lstm/seed{SEED}/model.pt", test)
sc = Standardizer().fit(splits["train"][BASE].to_numpy())
ridge = Ridge(alpha=1.0).fit(sc(splits["train"][BASE].to_numpy()), splits["train"].soc)
test["ridge"] = np.clip(ridge.predict(sc(test[BASE].to_numpy())), 0, 1)
for k in ("fnn", "lstm", "ridge"):
    test[f"err_{k}"] = (test[k] - test.soc) * 100
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


def run(t, cyc, df=test):
    return df[(df.ambient_c == t) & (df.cycle == cyc)].sort_values("time_s")


def binned(g, col, width):
    b = g.t_min.floordiv(width) * width
    s = g[col].abs().groupby(b).mean()
    return s.index + width / 2, s.values


# ---------------- Fig. 1: ridge vs FNN at −20 °C ----------------
fig, axes = plt.subplots(4, 1, figsize=(W, 5.0), sharey=True)
for ax, cyc in zip(axes, ["HWFET", "LA92", "UDDS", "US06"]):
    g = run(-20, cyc)
    ax.plot(g.t_min, g.soc * 100, color=MODEL_C["true"], lw=1.4, label="True SOC")
    ax.plot(g.t_min, g.ridge * 100, color=MODEL_C["ridge"], lw=0.9, label="Ridge regression")
    ax.plot(g.t_min, g.fnn * 100, color=MODEL_C["fnn"], lw=0.9, label="FNN")
    ax.set_title(f"{cyc}   (RMSE: ridge {rmse(g.err_ridge):.1f}, FNN {rmse(g.err_fnn):.1f} points)")
    ax.set_ylabel("SOC (%)")
    ax.set_ylim(-3, 105)
axes[-1].set_xlabel("Time from start of run (min)")
axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.18))
fig.tight_layout(h_pad=0.6)
save(fig, "fig01_ridge_vs_fnn_m20C.png")

# ---------------- Fig. 2: FNN error vs time, cold and warm ----------------
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True, sharey=True)
drive = test[~test.rest & (test.t_min < 60)]
for ax, temps, name in [(axes[0], [-20, -10, 0], "Cold test runs"), (axes[1], [10, 25, 40], "Warm test runs")]:
    shade_window(ax, label=False)
    for t in temps:
        x, y = binned(drive[drive.ambient_c == t], "err_fnn", 1)
        ax.plot(x, y, color=TEMP_C[t], lw=1.3 if t == -20 else 1.0, label=T(t))
    ax.set_title(name)
    ax.set_ylabel("Mean |error| (SOC %)")
    h, l = ax.get_legend_handles_labels()
    h.append(matplotlib.patches.Patch(color="#efefef")); l.append("300 s window filling")
    ax.legend(h, l, loc="upper right", ncol=2)
axes[-1].set_xlabel("Time from start of run (min)")
axes[0].set_xlim(0, 60)
axes[0].set_ylim(0, None)
fig.tight_layout(h_pad=0.6)
save(fig, "fig02_error_vs_time_cold_warm.png")


# ---------------- deep-dive helper (Figs. 3 and 7) ----------------
def deep_dive(g, tmax, name, title, ann_left=False):
    g = g[~g.rest] if tmax is None else g[(g.t_min <= tmax)]
    worst = g.loc[g.err_fnn.abs().idxmax()]
    fig, axes = plt.subplots(4, 1, figsize=(W, 4.9), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1, 0.8]})
    ax = axes[0]
    ax.plot(g.t_min, g.soc * 100, color=MODEL_C["true"], lw=1.4, label="True SOC")
    ax.plot(g.t_min, g.fnn * 100, color=MODEL_C["fnn"], lw=0.9, label="FNN prediction")
    ax.set_ylabel("SOC (%)")
    ax.set_title(title, pad=14)
    top_legend(ax, 2)
    ax = axes[1]
    ax.plot(g.t_min, g.voltage, color="#9dc8f7", lw=0.5, label="Measured")
    ax.plot(g.t_min, g.v_avg_300s, color="#1757ac", lw=1.3, label="300 s mean")
    ax.set_ylabel("Voltage (V)")
    top_legend(ax, 2)
    ax = axes[2]
    ax.plot(g.t_min, g.current, color="#9dc8f7", lw=0.5, label="Measured")
    ax.plot(g.t_min, g.i_avg_300s, color="#1757ac", lw=1.3, label="300 s mean")
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_ylabel("Current (A)\n(− = discharge)")
    ax = axes[3]
    ax.plot(g.t_min, g.temp_c, color=INK, lw=1.0)
    ax.set_ylabel("Cell temp. (°C)")
    ax.set_xlabel("Time from start of run (min)")
    for a in axes:
        a.axvline(worst.t_min, color=INK2, ls=":", lw=0.9)
    axes[0].annotate(f"Largest error: {minus(worst.err_fnn)} points\nat {worst.t_min:.1f} min",
                     xy=(worst.t_min, worst.fnn * 100), xytext=(-8 if ann_left else 8, -20),
                     textcoords="offset points", ha="right" if ann_left else "left",
                     fontsize=6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.5)
    save(fig, name)


deep_dive(run(-20, "HWFET"), 20, "fig03_deep_dive_m20C_HWFET.png", "−20 °C HWFET test run, first 20 minutes")

# ---------------- Fig. 4: HWFET at every temperature ----------------
fig, axes = plt.subplots(3, 1, figsize=(W, 4.4), sharex=True)
for t in [-20, -10, 0, 10, 40]:
    g = run(t, "HWFET")
    g = g[g.t_min <= 20]
    kw = dict(color=TEMP_C[t], lw=1.3 if t == -20 else 1.0, label=T(t))
    axes[0].plot(g.t_min, g.err_fnn.rolling(30, min_periods=1).mean(), **kw)
    axes[1].plot(g.t_min, g.v_avg_300s, **kw)
    axes[2].plot(g.t_min, g.dT, **kw)
axes[0].axhline(0, color=AXIS, lw=0.6)
axes[0].set_ylabel("FNN error (SOC points)\n(− = under-predicts)")
axes[0].set_title("Prediction error (30 s mean)")
axes[1].set_ylabel("Voltage (V)")
axes[1].set_title("300 s mean voltage")
axes[2].set_ylabel("Temperature rise (°C)")
axes[2].set_title("Cell warming since start of run")
axes[2].set_xlabel("Time from start of run (min)")
axes[0].set_title("Prediction error (30 s mean)", pad=14)
top_legend(axes[0], 5)
fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.6)
save(fig, "fig04_hwfet_compare_temps.png")

# ---------------- Fig. 5: recovery at −20 °C ----------------
RECOVERY = {"HWFET": 8.47, "LA92": 8.92, "UDDS": 9.02, "US06": 15.43}  # neg_temp_analysis, seed 5, 40 °C baseline
fig, axes = plt.subplots(3, 1, figsize=(W, 4.4), sharex=True)
for c, (cyc, rec) in zip(CAT, RECOVERY.items()):
    g = run(-20, cyc)
    g = g[g.t_min <= 20]
    axes[0].plot(g.t_min, g.err_fnn.rolling(30, min_periods=1).mean(), color=c, label=cyc)
    axes[1].plot(g.t_min, g.err_fnn.abs().rolling(60, min_periods=1).mean(), color=c, label=cyc)
    axes[2].plot(g.t_min, g.dT, color=c, label=cyc)
    for a in axes:
        a.axvline(rec, color=c, ls=":", lw=0.9)
axes[0].axhline(0, color=AXIS, lw=0.6)
axes[0].set_ylabel("FNN error (SOC points)\n(− = under-predicts)")
axes[0].set_title("Prediction error (30 s mean)")
axes[1].axhline(3, color=INK2, ls="--", lw=0.8, label="3-point threshold")
axes[1].set_ylabel("Mean |error| (SOC points)")
axes[1].set_title("60 s rolling mean absolute error")
axes[2].set_ylabel("Temperature rise (°C)")
axes[2].set_title("Cell warming since start of run")
axes[2].set_xlabel("Time from start of run (min)")
axes[0].set_title("Prediction error (30 s mean)", pad=14)
top_legend(axes[0], 4)
axes[1].legend(handles=[axes[1].lines[-1], matplotlib.lines.Line2D([], [], color=INK2, ls=":", lw=0.9,
                label="recovery time (colour = run)")], loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.6)
save(fig, "fig05_recovery_m20C.png")

# ---------------- Fig. 6: warm error, first 20 min ----------------
fig, ax = plt.subplots(figsize=(W, 2.2))
d20 = test[~test.rest & (test.t_min < 20)]
for t in [0, 10, 25, 40]:
    x, y = binned(d20[d20.ambient_c == t], "err_fnn", 0.5)
    ax.plot(x, y, color=TEMP_C[t], label=T(t))
for w, lab in [(0.5, "30 s"), (2, "120 s"), (5, "300 s")]:
    ax.axvline(w, color=INK2, ls=":", lw=0.8)
    ax.text(w, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.5,
            color=INK2)
ax.set_title("Dotted lines: 30 s, 120 s and 300 s rolling windows full", pad=12,
             fontweight="normal", fontsize=6.5, color=INK2)
ax.set_xlim(0, 20)
ax.set_ylim(0, None)
ax.set_xlabel("Time from start of run (min)")
ax.set_ylabel("Mean |error| (SOC %)")
ax.legend(loc="upper right", ncol=3)
ax.set_ylim(0, 3.2)
fig.tight_layout()
save(fig, "fig06_warm_error_vs_time.png")

# ---------------- Fig. 7: 10 °C US06 ----------------
deep_dive(run(10, "US06"), None, "fig07_warm_deep_dive_10C_US06.png", "10 °C US06 test run, whole drive cycle",
          ann_left=True)

# ---------------- Fig. 8: US06 against true SOC ----------------
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
for t in [-20, -10, 0, 10, 25, 40]:
    g = run(t, "US06")
    g = g[~g.rest]
    kw = dict(color=TEMP_C[t], lw=1.5 if t == 10 else 0.9, label=T(t))
    axes[0].plot(g.soc * 100, g.err_fnn.rolling(60, min_periods=1).mean(), **kw)
    axes[1].plot(g.soc * 100, g.v_avg_300s, **kw)
axes[0].axhline(0, color=AXIS, lw=0.6)
axes[0].set_ylabel("FNN error (SOC points)\n(− = under-predicts)")
axes[0].set_title("Prediction error (60 s mean)")
axes[1].set_ylabel("Voltage (V)")
axes[1].set_title("300 s mean voltage")
axes[1].set_xlabel("True SOC (%)   (run proceeds left to right)")
axes[1].invert_xaxis()
axes[0].set_title("Prediction error (60 s mean)", pad=24)
top_legend(axes[0], 5, y=1.04)
for t_ in axes[0].get_legend().get_texts():
    t_.set_fontsize(6)
fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.6)
save(fig, "fig08_warm_us06_compare_temps.png")

# ---------------- Fig. 9: Group A and B features ----------------
train = label(splits["train"])
fig, axes = plt.subplots(3, 2, figsize=(W, 3.9), sharex="col", sharey="row")
for col, t in enumerate([-20, 25]):
    g = run(t, "Mixed1", train)
    axes[0, col].set_title(f"{T(t)} (Mixed1)", loc="center")
    for c, w in zip(CAT, [120, 300, 600]):
        axes[0, col].plot(g.t_min, g[f"dah_{w}s"], color=c, lw=0.8, label=f"{w} s")
    axes[1, col].plot(g.t_min, g.dT_start, color=CAT[0], lw=0.9, label="since start of run")
    axes[1, col].plot(g.t_min, g.dT_amb, color=CAT[1], lw=0.9, label="above ambient")
    axes[2, col].plot(g.t_min, g.dTdt_120s, color=CAT[0], lw=0.7)
    axes[2, col].set_xlabel("Time (min)")
axes[0, 0].set_ylabel("A: charge moved\nin window (Ah)")
axes[1, 0].set_ylabel("B: temperature\nrise (°C)")
axes[2, 0].set_ylabel("B: rise over\nlast 120 s (°C)")
hA, lA = axes[0, 0].get_legend_handles_labels()
hB, lB = axes[1, 0].get_legend_handles_labels()
fig.legend(hA, lA, title="Group A window", title_fontsize=6, ncol=3, loc="upper center",
           bbox_to_anchor=(0.3, 0.0), handlelength=1.4, columnspacing=0.9)
fig.legend(hB, lB, title="Group B temperature rise", title_fontsize=6, ncol=1, loc="upper center",
           bbox_to_anchor=(0.78, 0.0), handlelength=1.4)
fig.align_ylabels(axes[:, 0])
fig.tight_layout(h_pad=0.5, w_pad=0.4)
save(fig, "fig09_feat_ab_examples.png")

# ---------------- Fig. 10: feature groups on validation ----------------
val = label(splits["val"])
COLD, WARM_ = [-20, -10, 0], [10, 25, 40]


def val_curve(tags_dirs, seeds):
    """mean |error| per minute (first 40 min) averaged over seeds, for cold and warm runs."""
    out = {}
    for tag, path in tags_dirs:
        frames = []
        for s in seeds:
            v = val.assign(err=(predict(ROOT / path / f"seed{s}" / "model.pt", val) - val.soc) * 100)
            frames.append(v[v.t_min < 40])
        v = pd.concat(frames)
        out[tag] = {name: binned(v[v.ambient_c.isin(ts)], "err", 1) for name, ts in [("cold", COLD), ("warm", WARM_)]}
    return out


rows = [
    ("Group A: charge moved\n(2 seeds)", [("Baseline", "outputs/exp_baseline/fnn"),
                                   ("+ all of group A", "outputs/feature_group_a/base+A")], [1, 2]),
    ("Group B: self-heating\n(5 seeds)", [("Baseline", "outputs/exp_baseline/fnn"),
                                   ("+ all of group B", "outputs/feature_group_b/base+B"),
                                   ("+ ΔT_start only", "outputs/feature_group_b/base+dT_start")], [1, 2, 3, 4, 5]),
    ("Group C: resistance\n(5 seeds)", [("Baseline", "outputs/exp_baseline/fnn"),
                                 ("+ all of group C", "outputs/feature_group_c/base+C"),
                                 ("+ v_ocv only", "outputs/feature_group_c/base+v_ocv")], [1, 2, 3, 4, 5]),
]
fig, axes = plt.subplots(3, 2, figsize=(W, 4.6), sharex=True, sharey=True)
for r, (name, tags, seeds) in enumerate(rows):
    curves = val_curve(tags, seeds)
    for col, side in enumerate(["cold", "warm"]):
        ax = axes[r, col]
        for (tag, _), c in zip(tags, [INK, CAT[0], CAT[1]]):
            x, y = curves[tag][side]
            ax.plot(x, y, color=c, lw=1.2 if tag == "Baseline" else 0.9, label=tag)
        ax.axvline(10, color=INK2, ls=":", lw=0.7)
        if r == 0:
            ax.set_title("Cold validation runs" if side == "cold" else "Warm validation runs", loc="center")
    axes[r, 0].set_ylabel(name, fontsize=6.5)
    axes[r, 1].legend(loc="upper right", fontsize=5.5)
fig.supxlabel("Time from start of run (min)", fontsize=7)
axes[0, 0].set_xlim(0, 40)
axes[0, 0].set_ylim(0, None)
fig.align_ylabels(axes[:, 0])
fig.supylabel("Mean absolute error (SOC %)", fontsize=7, x=0.0)
fig.tight_layout(h_pad=0.5, w_pad=0.4)
save(fig, "fig10_feat_val_error_vs_time.png")

# ---------------- Fig. 11: Group C features ----------------
fig, axes = plt.subplots(2, 2, figsize=(W, 3.0), sharey="row")
for col, t in enumerate([-20, 25]):
    g = run(t, "Mixed1", train)
    ax = axes[0, col]
    ax.plot(g.soc * 100, g.voltage, color="#b6b6b6", lw=0.4, label="Measured voltage")
    ax.plot(g.soc * 100, g.v_ocv, color=CAT[0], lw=0.6, label="OCV estimate")
    ax.invert_xaxis()
    ax.set_xlabel("True SOC (%)")
    ax.set_title(f"{T(t)} (Mixed1)", loc="center")
    ax = axes[1, col]
    ax.plot(g.t_min, g.r_step * 1000, color=CAT[1], lw=0.6)
    ax.set_xlabel("Time (min)")
axes[0, 0].set_ylabel("Voltage (V)")
axes[1, 0].set_ylabel("Resistance\nestimate (mΩ)")
axes[0, 1].legend(loc="lower left", fontsize=5.5)
fig.align_ylabels(axes[:, 0])
fig.tight_layout(h_pad=0.6, w_pad=0.4)
save(fig, "fig11_feat_c_examples.png")

# ---------------- Fig. 12: FNN vs LSTM ----------------
fig, axes = plt.subplots(2, 1, figsize=(W, 3.3), sharex=True, sharey=True)
d30 = test[~test.rest & (test.t_min < 30)]
for ax, t in zip(axes, [-20, 25]):
    g = d30[d30.ambient_c == t]
    for k in ("fnn", "lstm"):
        x, y = binned(g, f"err_{k}", 1)
        ax.plot(x, y, color=MODEL_C[k], lw=1.2, label=k.upper())
    ax.set_title(f"{T(t)} test runs")
    ax.set_ylabel("Mean |error| (SOC %)")
    ax.legend(loc="upper right", ncol=2)
axes[-1].set_xlabel("Time from start of run (min)")
axes[0].set_xlim(0, 30)
axes[0].set_ylim(0, None)
fig.tight_layout(h_pad=0.6)
save(fig, "fig12_lstm_vs_fnn_error_vs_time.png")
