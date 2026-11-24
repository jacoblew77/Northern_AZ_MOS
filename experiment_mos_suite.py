"""
experiment_mos_suite.py — Round 2 Min-T MOS Benchmark Suite (Zero API Calls)
Tests expanded nocturnal boundary-layer physics, regularized 2-season Ridge,
Ridge + L1-GBDT ensembling, and strictly causal EWMA bias correction on the
exact same 75% Chronological Train / 25% Blind Holdout split.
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
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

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

PHYSICS_V1_COLS = [
    "hrrr_min_dp2m",
    "hrrr_t_minus_mindp",
    "rci_clear_calm",
    "rci_dry",
    "snow_clear_calm",
    "inv_proxy_700_2m",
    "wspd10_log",
]

PHYSICS_V2_EXTRA = [
    "hrrr_t_drop",
    "hrrr_dpt_drop",
    "u10_x_rci",
    "v10_x_rci",
    "inv_x_rci",
]

V1_COLS = CANDIDATE_PREDICTORS + PHYSICS_V1_COLS
V2_COLS = V1_COLS + PHYSICS_V2_EXTRA

METHOD_NAMES = [
    "M0_baseline_ols",
    "M2_physics_ridge",
    "R1_ridge_v2_physics",
    "R2_ridge_seasonal",
    "R3_ridge_causal_ewma",
    "R4_gbdt_v2_l1",
    "R5_blend_ridge_gbdt",
    "R6_blend_causal_ewma",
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


def _valid_k_to_f(arr, fh: int) -> float:
    if arr is None:
        return np.nan
    idx = fh - 1
    if 0 <= idx < len(arr):
        k = float(arr[idx])
        if 180.0 <= k <= 340.0:
            return (k - 273.15) * 9.0 / 5.0 + 32.0
    return np.nan


def add_physics_features(feats: dict, var_arrays: dict, fhrs: list) -> dict:
    """Adds Round 1 + Round 2 nocturnal boundary-layer & cold-air-pooling predictors."""
    dpt_arr = var_arrays.get("dpt_2m")
    tmp_arr = var_arrays.get("tmp_2m")

    dpts = [_valid_k_to_f(dpt_arr, fh) for fh in fhrs]
    valid_dpts = [d for d in dpts if not np.isnan(d)]
    min_td = float(min(valid_dpts)) if valid_dpts else feats["hrrr_win_dp2m"]
    start_td = dpts[0] if not np.isnan(dpts[0]) else feats["hrrr_win_dp2m"]

    start_t = _valid_k_to_f(tmp_arr, fhrs[0])
    t_ext = feats["hrrr_ext_t"]
    if np.isnan(start_t):
        start_t = feats["hrrr_win_temp"]

    tcdc = np.clip(feats["hrrr_tcdc"], 0.0, 100.0)
    wspd = max(0.0, feats["hrrr_wspd10_kt"])
    dpd = max(0.0, feats["hrrr_win_dpd"])
    snow_in = max(0.0, feats["hrrr_snow_in"])

    rci_clear_calm = (1.0 - tcdc / 100.0) * math.exp(-wspd / 5.0)
    rci_dry = rci_clear_calm * dpd
    snow_flag = 1.0 if snow_in >= 0.2 else 0.0
    snow_clear_calm = snow_flag * rci_clear_calm

    tmp_700_f = feats["hrrr_tmp_700"] * 9.0 / 5.0 + 32.0
    inv_proxy = tmp_700_f - t_ext

    # Round 1 physics
    feats["hrrr_min_dp2m"] = min_td
    feats["hrrr_t_minus_mindp"] = t_ext - min_td
    feats["rci_clear_calm"] = rci_clear_calm
    feats["rci_dry"] = rci_dry
    feats["snow_clear_calm"] = snow_clear_calm
    feats["inv_proxy_700_2m"] = inv_proxy
    feats["wspd10_log"] = math.log1p(wspd)

    # Round 2 physics: nocturnal cooling/drying trends & directional drainage interactions
    feats["hrrr_t_drop"] = max(0.0, start_t - t_ext)
    feats["hrrr_dpt_drop"] = start_td - min_td
    feats["u10_x_rci"] = feats["hrrr_u10_kt"] * rci_clear_calm
    feats["v10_x_rci"] = feats["hrrr_v10_kt"] * rci_clear_calm
    feats["inv_x_rci"] = inv_proxy * rci_clear_calm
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
    """Strictly causal EWMA of past forecast errors (obs - pred) using dates <= current - lag_days."""
    n = len(dates)
    adj = np.zeros(n, dtype=np.float64)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    decay = math.log(2.0) / halflife_days

    for i in range(n):
        cutoff = dt_arr[i] - lag_days
        mask = (dt_arr <= cutoff) & (dt_arr >= cutoff - 21)
        if np.any(mask):
            age = (cutoff - dt_arr[mask]).astype(np.float64)
            w = np.exp(-decay * age)
            ewma = float(np.sum(w * errors[mask]) / np.sum(w))
            adj[i] = damp * np.clip(ewma, -5.0, 5.0)
    return adj


def evaluate_period(df_p: pd.DataFrame) -> dict:
    df_p = df_p.sort_values("verify_date").reset_index(drop=True)
    split_idx = int(len(df_p) * 0.75)
    tr_df = df_p.iloc[:split_idx].copy()
    te_df = df_p.iloc[split_idx:].copy()

    y_tr = tr_df["target"].values
    y_te = te_df["target"].values
    raw_tr = tr_df["hrrr_ext_t"].values
    raw_te = te_df["hrrr_ext_t"].values
    res_tr = y_tr - raw_tr

    is_cool_tr = tr_df["verify_date"].dt.month.isin([10, 11, 12, 1, 2, 3]).values
    is_cool_te = te_df["verify_date"].dt.month.isin([10, 11, 12, 1, 2, 3]).values
    all_dates = pd.concat([tr_df["verify_date"], te_df["verify_date"]], ignore_index=True)

    preds = {}

    # M0: Baseline forward-screening OLS
    sel0, wts0 = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)
    preds["M0_baseline_ols"] = predict_ols_df(te_df, sel0, wts0)

    # M2: Round 1 anchor — RidgeCV on residuals with v1 physics
    X_tr_v1, X_te_v1 = tr_df[V1_COLS].values, te_df[V1_COLS].values
    ridge_v1 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_v1.fit(X_tr_v1, res_tr)
    preds["M2_physics_ridge"] = raw_te + ridge_v1.predict(X_te_v1)

    # R1: RidgeCV on residuals with v2 physics
    X_tr_v2, X_te_v2 = tr_df[V2_COLS].values, te_df[V2_COLS].values
    ridge_v2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_v2.fit(X_tr_v2, res_tr)
    pred_r1_tr = raw_tr + ridge_v2.predict(X_tr_v2)
    pred_r1_te = raw_te + ridge_v2.predict(X_te_v2)
    preds["R1_ridge_v2_physics"] = pred_r1_te

    # R2: 2-Season (Cool/Warm) RidgeCV with v2 physics
    pred_r2_te = np.empty(len(te_df), dtype=np.float64)
    for season_flag in (True, False):
        tr_mask = (is_cool_tr == season_flag)
        te_mask = (is_cool_te == season_flag)
        if not np.any(te_mask):
            continue
        if np.sum(tr_mask) >= 100:
            rm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
            rm.fit(X_tr_v2[tr_mask], res_tr[tr_mask])
            pred_r2_te[te_mask] = raw_te[te_mask] + rm.predict(X_te_v2[te_mask])
        else:
            pred_r2_te[te_mask] = pred_r1_te[te_mask]
    preds["R2_ridge_seasonal"] = pred_r2_te

    # R3: R1 Ridge v2 + strictly causal EWMA bias correction
    errs_r1 = np.concatenate([y_tr - pred_r1_tr, y_te - pred_r1_te])
    adj_r3 = compute_causal_ewma_bias(all_dates, errs_r1, lag_days=2, halflife_days=7.0, damp=0.5)
    preds["R3_ridge_causal_ewma"] = pred_r1_te + adj_r3[split_idx:]

    # R4: L1 HistGradientBoostingRegressor on residuals with v2 physics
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
    gbdt.fit(X_tr_v2, res_tr)
    pred_r4_tr = raw_tr + gbdt.predict(X_tr_v2)
    pred_r4_te = raw_te + gbdt.predict(X_te_v2)
    preds["R4_gbdt_v2_l1"] = pred_r4_te

    # R5: 50/50 Blend of R1 (Ridge v2) + R4 (L1 GBDT v2)
    pred_r5_tr = 0.5 * pred_r1_tr + 0.5 * pred_r4_tr
    pred_r5_te = 0.5 * pred_r1_te + 0.5 * pred_r4_te
    preds["R5_blend_ridge_gbdt"] = pred_r5_te

    # R6: R5 Blend + strictly causal EWMA bias correction
    errs_r5 = np.concatenate([y_tr - pred_r5_tr, y_te - pred_r5_te])
    adj_r6 = compute_causal_ewma_bias(all_dates, errs_r5, lag_days=2, halflife_days=7.0, damp=0.5)
    preds["R6_blend_causal_ewma"] = pred_r5_te + adj_r6[split_idx:]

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

    print(f"Running Round 2 Min-T MOS Benchmark across {len(target_ids)} station(s)...")
    print("Split: 75% Chronological Train / 25% Blind Holdout\n")

    global_obs, global_raw, global_cool = [], [], []
    global_preds = {m: [] for m in METHOD_NAMES}
    station_reports = []

    pbar = tqdm(target_ids, desc="Benchmarking Stations", unit="stn")
    for sid in pbar:
        if sid not in all_eq_stations:
            continue
        pbar.set_postfix_str(sid)
        obs_df = load_obs_pkl(sid)
        zarr_bundle = load_zarr_matrix_pkl(sid)
        if obs_df.empty or not zarr_bundle:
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

    print("\n=== ROUND 2 LEADERBOARD (Pooled Across All Tested Stations) ===")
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
        "round": 2,
        "split": "75% train / 25% blind holdout",
        "stations_tested": len(station_reports),
        "raw_hrrr_pooled_mae": round(float(np.mean(np.abs(g_raw - g_y))), 3),
        "leaderboard": leaderboard,
        "stations": station_reports,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Round 2 JSON report to {RESULTS_FILE}.")


if __name__ == "__main__":
    main()
