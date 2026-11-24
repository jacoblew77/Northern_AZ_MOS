"""
experiment_mos_suite.py — Rigorous 7-Method Min-T MOS Benchmark Suite (Zero API Calls)
Evaluates 7 scientifically grounded MOS post-processing techniques on the exact same
chronological 75% Train / 25% Blind Holdout split using cached HRRR-Zarr matrices
(zarr_pixel_cache/) and raw observations (obs_cache/).

Outputs a compact JSON report (`mos_experiment_results.json`) with overall leaderboard,
Cool vs. Warm season MAE, RMSE, worst-case cold bust, and per-station winners.
"""
import argparse
import datetime
import json
import math
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mos_core import CANDIDATE_PREDICTORS, CYCLE_PERIODS, extract_period_features, get_verify_date_mst
from train_mos import CACHE_DIR, OBS_CACHE_DIR, SAMPLE_STEP_DAYS, forward_screening_regression

warnings.filterwarnings("ignore")

EQ_FILE = "mos_equations.json"
RESULTS_FILE = "mos_experiment_results.json"

DEFAULT_TEST_STATIONS = [
    "KFLG",    # Flagstaff Pulliam Airport
    "AZ0678",  # Bellemont WFO
    "KRQE",    # Window Rock Airport
    "KGCN",    # Grand Canyon Nat'l Park Arpt
    "KPRC",    # Prescott Regional Airport
    "QPVA3",   # Pleasant Valley RAWS
    "FRVA3",   # Fort Valley SNOTEL
    "AZT05",   # I-40 @ Riordan Overpass RWIS
    "AZ6323",  # Payson COOP
    "AV601",   # Bellemont CWOP
    "KPAN",    # Control: Payson Airport
    "AZ82",    # Control: Mogollon ASOS
]

PHYSICS_EXTRA_COLS = [
    "hrrr_min_dp2m",
    "hrrr_t_minus_mindp",
    "rci_clear_calm",
    "rci_dry",
    "snow_clear_calm",
    "inv_proxy_700_2m",
    "wspd10_log",
]

ALL_PHYSICS_COLS = CANDIDATE_PREDICTORS + PHYSICS_EXTRA_COLS

METHOD_NAMES = [
    "M0_baseline_ols",
    "M1_seasonal_ols",
    "M2_physics_ridge",
    "M3_l1_huber_residual",
    "M4_gbdt_l1_residual",
    "M5_causal_bias_l1",
    "M6_ensemble_blend",
]


def load_obs_pkl(sid: str) -> pd.DataFrame:
    safe_sid = "".join(c for c in sid if c.isalnum() or c in ("_", "-"))
    for suffix in ("_raw_diurnal_v2.pkl", "_diurnal.pkl"):
        path = os.path.join(OBS_CACHE_DIR, f"{safe_sid}{suffix}")
        if os.path.exists(path):
            with open(path, "rb") as f:
                df = pickle.load(f)
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
    return pd.DataFrame()


def load_zarr_matrix_pkl(sid: str) -> dict:
    path = os.path.join(CACHE_DIR, f"{sid}_mat_step{SAMPLE_STEP_DAYS}.pkl")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if isinstance(bundle, dict) and "run_dts" in bundle and "vars" in bundle:
        return bundle
    return {}


def compute_window_min_dpt_f(var_arrays: dict, fhrs: list) -> float:
    arr = var_arrays.get("dpt_2m")
    if arr is None:
        return np.nan
    vals = []
    for fh in fhrs:
        idx = fh - 1
        if 0 <= idx < len(arr):
            k = float(arr[idx])
            if 180.0 <= k <= 340.0:
                vals.append((k - 273.15) * 9.0 / 5.0 + 32.0)
    return float(min(vals)) if len(vals) == len(fhrs) else np.nan


def add_physics_features(feats: dict, var_arrays: dict, fhrs: list) -> dict:
    """Adds nonlinear nocturnal boundary-layer & cold-air-pooling predictors."""
    min_td = compute_window_min_dpt_f(var_arrays, fhrs)
    if np.isnan(min_td):
        min_td = feats["hrrr_win_dp2m"]

    t_ext = feats["hrrr_ext_t"]
    tcdc = np.clip(feats["hrrr_tcdc"], 0.0, 100.0)
    wspd = max(0.0, feats["hrrr_wspd10_kt"])
    dpd = max(0.0, feats["hrrr_win_dpd"])
    snow_in = max(0.0, feats["hrrr_snow_in"])

    # Radiational Cooling Index: clear skies * light-wind decoupling
    rci_clear_calm = (1.0 - tcdc / 100.0) * math.exp(-wspd / 5.0)
    rci_dry = rci_clear_calm * dpd
    snow_flag = 1.0 if snow_in >= 0.2 else 0.0
    snow_clear_calm = snow_flag * rci_clear_calm

    # Free-atmosphere (700 mb in °F) minus 2m surface temp -> valley inversion strength proxy
    tmp_700_f = feats["hrrr_tmp_700"] * 9.0 / 5.0 + 32.0
    inv_proxy = tmp_700_f - t_ext

    feats["hrrr_min_dp2m"] = min_td
    feats["hrrr_t_minus_mindp"] = t_ext - min_td
    feats["rci_clear_calm"] = rci_clear_calm
    feats["rci_dry"] = rci_dry
    feats["snow_clear_calm"] = snow_clear_calm
    feats["inv_proxy_700_2m"] = inv_proxy
    feats["wspd10_log"] = math.log1p(wspd)
    return feats


def predict_ols_df(df: pd.DataFrame, sel_vars: list, wts: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(df)), df[sel_vars].values]) @ wts


def compute_causal_ewma_bias(
    dates: pd.Series,
    errors: np.ndarray,
    lag_days: int = 2,
    halflife_days: float = 7.0,
    damp: float = 0.5,
) -> np.ndarray:
    """
    Computes strictly causal EWMA of past forecast errors (obs - pred) using only
    dates <= (current_date - lag_days) so there is zero data leakage.
    """
    n = len(dates)
    adj = np.zeros(n, dtype=np.float64)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    decay = math.log(2.0) / halflife_days

    for i in range(n):
        cutoff = dt_arr[i] - lag_days
        # Look back up to 21 days prior to cutoff
        mask = (dt_arr < cutoff + 1) & (dt_arr >= cutoff - 21)
        if np.any(mask):
            age = (cutoff - dt_arr[mask]).astype(np.float64)
            w = np.exp(-decay * age)
            ewma = float(np.sum(w * errors[mask]) / np.sum(w))
            adj[i] = damp * np.clip(ewma, -5.0, 5.0)
    return adj


def evaluate_period(df_p: pd.DataFrame) -> dict:
    """Runs all 7 methods on one (station, cycle, period) using 75% train / 25% blind test."""
    df_p = df_p.sort_values("verify_date").reset_index(drop=True)
    split_idx = int(len(df_p) * 0.75)
    tr_df = df_p.iloc[:split_idx].copy()
    te_df = df_p.iloc[split_idx:].copy()

    y_tr = tr_df["target"].values
    y_te = te_df["target"].values
    raw_tr = tr_df["hrrr_ext_t"].values
    raw_te = te_df["hrrr_ext_t"].values
    res_tr = y_tr - raw_tr  # Forecast error target for residual models

    is_cool_tr = tr_df["verify_date"].dt.month.isin([10, 11, 12, 1, 2, 3]).values
    is_cool_te = te_df["verify_date"].dt.month.isin([10, 11, 12, 1, 2, 3]).values

    preds = {}

    # M0: Current baseline forward-screening OLS
    sel0, wts0 = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)
    preds["M0_baseline_ols"] = predict_ols_df(te_df, sel0, wts0)

    # M1: NWS 2-Season Stratified OLS (Cool Oct-Mar vs Warm Apr-Sep)
    pred_m1 = np.empty(len(te_df), dtype=np.float64)
    for season_flag in (True, False):
        tr_s = tr_df[is_cool_tr == season_flag]
        te_mask = (is_cool_te == season_flag)
        if not np.any(te_mask):
            continue
        if len(tr_s) >= 80:
            sel_s, wts_s = forward_screening_regression(tr_s, "target", CANDIDATE_PREDICTORS)
            pred_m1[te_mask] = predict_ols_df(te_df.iloc[te_mask], sel_s, wts_s)
        else:
            pred_m1[te_mask] = preds["M0_baseline_ols"][te_mask]
    preds["M1_seasonal_ols"] = pred_m1

    X_tr_phys = tr_df[ALL_PHYSICS_COLS].values
    X_te_phys = te_df[ALL_PHYSICS_COLS].values

    # M2: RidgeCV on residuals with boundary-layer physics features
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge.fit(X_tr_phys, res_tr)
    preds["M2_physics_ridge"] = raw_te + ridge.predict(X_te_phys)

    # M3: Huber (robust L1-like) regression on residuals with physics features
    huber = make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.25, alpha=10.0, max_iter=500))
    huber.fit(X_tr_phys, res_tr)
    pred_m3_tr = raw_tr + huber.predict(X_tr_phys)
    pred_m3_te = raw_te + huber.predict(X_te_phys)
    preds["M3_l1_huber_residual"] = pred_m3_te

    # M4: HistGradientBoostingRegressor with exact L1 (absolute_error) loss on residuals
    gbdt = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.04,
        max_iter=180,
        max_depth=4,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        l2_regularization=2.0,
        random_state=42,
    )
    gbdt.fit(X_tr_phys, res_tr)
    pred_m4_te = raw_te + gbdt.predict(X_te_phys)
    preds["M4_gbdt_l1_residual"] = pred_m4_te

    # M5: M3 + strictly causal 14-day EWMA bias correction (2-day lag)
    all_dates = pd.concat([tr_df["verify_date"], te_df["verify_date"]], ignore_index=True)
    all_errs = np.concatenate([y_tr - pred_m3_tr, y_te - pred_m3_te])
    causal_adj_all = compute_causal_ewma_bias(all_dates, all_errs, lag_days=2, halflife_days=7.0, damp=0.5)
    preds["M5_causal_bias_l1"] = pred_m3_te + causal_adj_all[split_idx:]

    # M6: 50/50 Ensemble Blend of Huber Linear (M3) + L1 GBDT (M4)
    preds["M6_ensemble_blend"] = 0.5 * pred_m3_te + 0.5 * pred_m4_te

    return {
        "obs": y_te,
        "raw": raw_te,
        "is_cool": is_cool_te,
        "preds": preds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-stations", action="store_true", help="Run on all cached stations.")
    parser.add_argument("--stations", default="", help="Comma-separated station IDs to test.")
    args = parser.parse_args()

    with open(EQ_FILE, "r") as f:
        eq_bundle = json.load(f)

    all_eq_stations = eq_bundle.get("stations", {})
    if args.all_stations:
        target_ids = sorted(all_eq_stations.keys())
    elif args.stations.strip():
        target_ids = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    else:
        target_ids = [s for s in DEFAULT_TEST_STATIONS if s in all_eq_stations]

    print(f"Running 7-Method Min-T MOS Benchmark across {len(target_ids)} station(s)...")
    print("Split: 75% Chronological Train / 25% Blind Holdout\n")

    global_obs, global_raw, global_cool = [], [], []
    global_preds = {m: [] for m in METHOD_NAMES}
    station_reports = []

    for sid in target_ids:
        if sid not in all_eq_stations:
            continue
        obs_df = load_obs_pkl(sid)
        zarr_bundle = load_zarr_matrix_pkl(sid)
        if obs_df.empty or not zarr_bundle:
            print(f"[!] Missing cache for {sid} — skipping.")
            continue

        meta = all_eq_stations[sid]["meta"]
        run_dts = zarr_bundle["run_dts"]
        var_mats = zarr_bundle["vars"]

        stn_obs, stn_raw, stn_cool = [], [], []
        stn_preds = {m: [] for m in METHOD_NAMES}

        for cyc, periods in CYCLE_PERIODS.items():
            cyc_hr = int(cyc.replace("Z", ""))
            for period in periods:
                if period["kind"] != "min":
                    continue
                rows = []
                for r_idx, init_dt in enumerate(run_dts):
                    if init_dt.hour != cyc_hr:
                        continue
                    v_date = pd.Timestamp(get_verify_date_mst(init_dt, period["fhrs"]))
                    if v_date not in obs_df.index:
                        continue
                    target_val = obs_df.loc[v_date, "obs_min"]
                    if pd.isna(target_val):
                        continue

                    var_arrays = {vkey: mat[r_idx] for vkey, mat in var_mats.items()}
                    feats = extract_period_features(var_arrays, period, init_dt, meta)
                    if not feats:
                        continue
                    feats = add_physics_features(feats, var_arrays, period["fhrs"])
                    feats["target"] = float(target_val)
                    feats["verify_date"] = v_date
                    rows.append(feats)

                if len(rows) < 200:
                    continue

                res = evaluate_period(pd.DataFrame(rows))
                stn_obs.append(res["obs"])
                stn_raw.append(res["raw"])
                stn_cool.append(res["is_cool"])
                for m in METHOD_NAMES:
                    stn_preds[m].append(res["preds"][m])

        if not stn_obs:
            continue

        y = np.concatenate(stn_obs)
        raw = np.concatenate(stn_raw)
        cool = np.concatenate(stn_cool)

        global_obs.append(y)
        global_raw.append(raw)
        global_cool.append(cool)

        m_metrics = {}
        for m in METHOD_NAMES:
            p = np.concatenate(stn_preds[m])
            global_preds[m].append(p)
            err = p - y
            m_metrics[m] = {
                "mae": round(float(np.mean(np.abs(err))), 3),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
                "cool_mae": round(float(np.mean(np.abs(err[cool]))), 3) if np.any(cool) else None,
                "warm_mae": round(float(np.mean(np.abs(err[~cool]))), 3) if np.any(~cool) else None,
                "worst_cold": round(float(np.min(err)), 1),
            }

        base_mae = m_metrics["M0_baseline_ols"]["mae"]
        best_m = min(METHOD_NAMES, key=lambda k: m_metrics[k]["mae"])
        best_mae = m_metrics[best_m]["mae"]

        station_reports.append({
            "id": sid,
            "name": meta["name"],
            "network": meta["network"],
            "n_holdout": len(y),
            "raw_mae": round(float(np.mean(np.abs(raw - y))), 3),
            "best_method": best_m,
            "best_delta_vs_M0": round(best_mae - base_mae, 3),
            "methods": m_metrics,
        })

    # Compute overall pooled leaderboard across all tested stations
    g_y = np.concatenate(global_obs)
    g_raw = np.concatenate(global_raw)
    g_cool = np.concatenate(global_cool)
    g_base_mae = float(np.mean(np.abs(np.concatenate(global_preds["M0_baseline_ols"]) - g_y)))

    leaderboard = []
    for m in METHOD_NAMES:
        gp = np.concatenate(global_preds[m])
        err = gp - g_y
        mae = float(np.mean(np.abs(err)))
        leaderboard.append({
            "method": m,
            "mae": round(mae, 3),
            "delta_vs_M0": round(mae - g_base_mae, 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "cool_mae": round(float(np.mean(np.abs(err[g_cool]))), 3),
            "warm_mae": round(float(np.mean(np.abs(err[~g_cool]))), 3),
            "p95_abs_err": round(float(np.percentile(np.abs(err), 95)), 2),
        })
    leaderboard.sort(key=lambda x: x["mae"])

    print("=== OVERALL LEADERBOARD (Pooled Across All Tested Stations) ===")
    print(f"{'Method':24s} | {'MAE':7s} | {'ΔvsM0':7s} | {'RMSE':7s} | {'Cool MAE':8s} | {'Warm MAE':8s} | {'P95 Err':7s}")
    print("-" * 82)
    for row in leaderboard:
        print(
            f"{row['method']:24s} | {row['mae']:6.3f}° | {row['delta_vs_M0']:+6.3f}° | "
            f"{row['rmse']:6.3f}° | {row['cool_mae']:7.3f}° | {row['warm_mae']:7.3f}° | {row['p95_abs_err']:6.2f}°"
        )

    print("\n=== PER-STATION SUMMARY ===")
    for sr in station_reports:
        m0 = sr["methods"]["M0_baseline_ols"]["mae"]
        bm = sr["best_method"]
        bmae = sr["methods"][bm]["mae"]
        print(f"{sr['id']:8s} ({sr['name'][:24]:24s}): M0={m0:.3f}° -> Best={bm} ({bmae:.3f}°, {sr['best_delta_vs_M0']:+.3f}°)")

    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "75% train / 25% blind holdout",
        "stations_tested": len(station_reports),
        "raw_hrrr_pooled_mae": round(float(np.mean(np.abs(g_raw - g_y))), 3),
        "leaderboard": leaderboard,
        "stations": station_reports,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved compact JSON report to {RESULTS_FILE}.")


if __name__ == "__main__":
    main()
