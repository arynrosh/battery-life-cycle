"""Resampling and feature engineering.

Drive cycles are logged at 10 Hz with some variable-rate stretches. We bin to a
fixed rate (1 Hz by default) and add *causal* rolling means of voltage and
current. The rolling means give a memory-less model (FNN, trees) a sense of
recent load history, which is what separates "low voltage because SOC is low"
from "low voltage because the cell is under a big pulse right now".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = ["voltage", "current", "temp_c"]


def resample(df: pd.DataFrame, hz: float = 1.0) -> pd.DataFrame:
    """Bin onto a uniform grid: mean of V/I/T per bin, last value of Ah/SOC."""
    bins = np.floor(df["time_s"].to_numpy() * hz).astype(np.int64)
    g = df.assign(_bin=bins).groupby("_bin", sort=True)
    out = g[["voltage", "current", "temp_c"]].mean()
    for col in ("ah", "soc"):
        if col in df:
            out[col] = g[col].last()
    out = out.reset_index()
    out["time_s"] = out.pop("_bin") / hz
    return out


def add_rolling_features(df: pd.DataFrame, windows_s: list[int], hz: float = 1.0) -> pd.DataFrame:
    """Causal (trailing) rolling means. Computed per file so nothing leaks
    across files or from the future."""
    df = df.copy()
    for w in windows_s:
        n = max(1, int(round(w * hz)))
        df[f"v_avg_{w}s"] = df["voltage"].rolling(n, min_periods=1).mean()
        df[f"i_avg_{w}s"] = df["current"].rolling(n, min_periods=1).mean()
    return df


def add_charge_features(df: pd.DataFrame, windows_s: list[int]) -> pd.DataFrame:
    """Charge moved (Ah) over trailing time windows, for one run:
    dah_w(t) = Ah(t) - Ah(t - w)  (negative while discharging).
    Uses only *differences* of the Ah counter (what a BMS coulomb counter gives),
    never its absolute value, which the SOC label is built from. Windows are in
    seconds of time_s, so logging gaps are handled. Before a window fills, it is
    the charge moved since the start of the run."""
    df = df.copy()
    t = df["time_s"].to_numpy()
    ah = df["ah"].to_numpy()
    for w in windows_s:
        j = np.searchsorted(t, t - w, side="left")   # first sample inside the window
        df[f"dah_{w}s"] = ah - ah[j]
    return df


def add_charge_features_per_run(data: pd.DataFrame, windows_s: list[int]) -> pd.DataFrame:
    """add_charge_features applied run by run, so no window spans two runs."""
    parts = [add_charge_features(g, windows_s) for _, g in data.groupby("run_id", sort=False)]
    return pd.concat(parts).loc[data.index]


def add_warming_features(df: pd.DataFrame, slope_windows_s: list[int] = (120,)) -> pd.DataFrame:
    """Cell self-heating, for one run:
    dT_start   = T(t) - T(run start)   (warming since the run began)
    dT_amb     = T(t) - ambient        (needs an `ambient_c` column; includes a
                                        sensor offset of up to -1.6 degC at 40 degC)
    dTdt_{w}s  = T(t) - T(t - w)       (warming over the last w seconds, time-based)"""
    df = df.copy()
    T = df["temp_c"].to_numpy()
    t = df["time_s"].to_numpy()
    df["dT_start"] = T - T[0]
    if "ambient_c" in df:
        df["dT_amb"] = T - df["ambient_c"].to_numpy()
    for w in slope_windows_s:
        j = np.searchsorted(t, t - w, side="left")
        df[f"dTdt_{w}s"] = T - T[j]
    return df


def add_warming_features_per_run(data: pd.DataFrame, slope_windows_s: list[int] = (120,)) -> pd.DataFrame:
    """add_warming_features applied run by run."""
    parts = [add_warming_features(g, slope_windows_s) for _, g in data.groupby("run_id", sort=False)]
    return pd.concat(parts).loc[data.index]


def add_resistance_features(df: pd.DataFrame, min_step_a: float = 1.0, n_steps: int = 5,
                            default_r: float = 0.035) -> pd.DataFrame:
    """Present-state cell response, for one run:
    r_step = internal resistance (ohm): dV/dI at each 1 s current step with |dI| > min_step_a,
             median of the last n_steps estimates, held between steps. Before the first step
             of a run it is default_r (causal; the first step comes within seconds).
    v_ocv  = V - r_step * I: voltage with the resistive drop removed, an open-circuit-voltage
             estimate (I < 0 on discharge, so this adds back the sag)."""
    df = df.copy()
    dI = df["current"].diff()
    dV = df["voltage"].diff()
    step = dI.abs() > min_step_a
    est = (dV[step] / dI[step]).rolling(n_steps, min_periods=1).median()
    df["r_step"] = est.reindex(df.index).ffill().fillna(default_r)
    df["v_ocv"] = df["voltage"] - df["r_step"] * df["current"]
    return df


def add_resistance_features_per_run(data: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """add_resistance_features applied run by run."""
    parts = [add_resistance_features(g, **kwargs) for _, g in data.groupby("run_id", sort=False)]
    return pd.concat(parts).loc[data.index]


def feature_columns(windows_s: list[int], charge_windows_s: list[int] = (),
                    warming_features: list[str] = (), response_features: list[str] = ()) -> list[str]:
    cols = list(BASE_FEATURES)
    for w in windows_s:
        cols += [f"v_avg_{w}s", f"i_avg_{w}s"]
    cols += [f"dah_{w}s" for w in charge_windows_s]
    cols += list(warming_features)
    cols += list(response_features)
    return cols
