"""
experiment_mos_suite.py — Hyper MOS Iteration 1 Ablation & Regime Benchmark
Tests 7 layered Hyper MOS upgrades (H1..H7) head-to-head against Original OLS (M0)
and Current Production Super MOS (R5 base / R6 + Causal EWMA) with ZERO API calls,
using cached HRRR-Zarr matrices (zarr_pixel_cache/) and raw observations (obs_cache/).

Outputs mos_experiment_results.json with:
- Overall MAE, RMSE, P95 error, Win% vs R6
- Persistent Regime MAE (persist_mae) vs Sudden Pattern-Change MAE (change_mae)
- Day-1 vs Day-2 MAE, Cool vs Warm season MAE, standalone learner attribution,
  top feature importances, and a Multi-Model Archive Probe for Iteration 2.
"""
import argparse
import datetime
import json
import math
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from mos_core import (
    CANDIDATE_PREDICTORS,
    CYCLE_PERIODS,
    PHYSICS_V2_COLS,
    add_physics_features,
    extract_period_features,
    get_verify_date_mst,
)
from train_mos import CACHE_DIR, OBS_CACHE_DIR, SAMPLE_STEP_DAYS, forward_screening_regression

warnings.filterwarnings("ignore")

EQ_FILE = "mos_equations.json"
CONTROL_FILE = "control_stations.json"
RESULTS_FILE = "mos_experiment_results.json"

V3_EXTRA_COLS = [
    "ext_pos_frac",
    "ext_minus_win_mean",
    "ext_3hr_diff",
    "wspd_at_ext",
    "tcdc_at_ext",
    "rh_at_ext",
    "dlwrf_at_ext",
    "rci_at_ext",
    "wspd10_max_win",
    "tcdc_max_win",
    "d_tmp700_win",
    "abs_d_tmp700_win",
    "d_hgt500_win",
    "d_pwat_win",
    "pre_mean_t",
    "pre_dswrf_mean",
    "evap_cool_proxy",
]
PHYSICS_V3_COLS = PHYSICS_V2_COLS + V3_EXTRA_COLS

SPATIAL_ANEN_COLS = [
    "meso_ridge_t_diff",
    "meso_reg_t_anom",
    "meso_reg_t_spread",
    "meso_upwind_snow",
    "meso_reg_tcdc",
    "meso_reg_qpf",
    "anen_med_res",
    "anen_iqr_res",
]
HYPER_LOCAL_COLS = PHYSICS_V3_COLS + SPATIAL_ANEN_COLS

STATIC_POOLED_COLS = [
    "stn_elev_kft",
    "stn_lat",
    "stn_lon",
    "stn_elev_rel_reg",
    "stn_clim_amp",
    "stn_is_coop",
]
POOLED_COLS = HYPER_LOCAL_COLS + STATIC_POOLED_COLS

REGIME_KERNEL_COLS = [
    "rci_clear_calm",
    "hrrr_tcdc",
    "wspd10_log",
    "hrrr_snow_in",
    "hrrr_tmp_700",
    "d_tmp700_win",
]

ANALOG_MATCH_COLS = [
    "hrrr_ext_t",
    "rci_clear_calm",
    "hrrr_tcdc",
    "wspd10_log",
    "hrrr_snow_in",
    "inv_proxy_700_2m",
    "hrrr_win_dpd",
    "d_tmp700_win",
]

METHOD_NAMES = [
    "M0_original_ols",
    "R5_super_base",
    "R6_super_mos_current",
    "H1_v3_traj_base",
    "H2_spatial_anen_base",
    "H3_diverse_learners_base",
    "H4_global_local_pooled_base",
    "H5_analog_regime_ewma",
    "H6_hybrid_spatial_ewma",
    "H7_hyper_online_hedge",
]

SUBMODEL_NAMES = [
    "lin_huber_ridge",
    "hist_gbdt_l1",
    "lightgbm_l1",
    "catboost_l1",
    "pooled_regional_l1",
    "analog_twin_med",
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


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


def _arr_val(arr, fh: int, default: float = np.nan) -> float:
    if arr is None:
        return default
    idx = fh - 1
    if 0 <= idx < len(arr):
        v = float(arr[idx])
        if not np.isnan(v):
            return v
    return default


def _k_to_f(k: float) -> float:
    return (k - 273.15) * 9.0 / 5.0 + 32.0 if (180.0 <= k <= 340.0) else np.nan


def _k_to_c(k: float) -> float:
    return (k - 273.15) if (180.0 <= k <= 340.0) else np.nan


def add_v3_trajectory_features(feats: dict, var_arrays: dict, period: dict) -> dict:
    """Extracts intra-window hourly curve shape, extreme-hour conditions, synoptic tendencies, and pre-window state."""
    fhrs = period["fhrs"]
    kind = period["kind"]
    tmp_arr = var_arrays.get("tmp_2m")
    u10_arr = var_arrays.get("u_10m")
    v10_arr = var_arrays.get("v_10m")
    tcdc_arr = var_arrays.get("tcdc")
    rh_arr = var_arrays.get("rh_2m")
    dlwrf_arr = var_arrays.get("dlwrf")
    dswrf_arr = var_arrays.get("dswrf")
    t700_arr = var_arrays.get("tmp_700")
    h500_arr = var_arrays.get("hgt_500")
    pwat_arr = var_arrays.get("pwat")

    temps = [_k_to_f(_arr_val(tmp_arr, fh)) for fh in fhrs]
    valid_pairs = [(i, fh, t) for i, (fh, t) in enumerate(zip(fhrs, temps)) if not np.isnan(t)]

    if valid_pairs:
        ext_item = min(valid_pairs, key=lambda x: x[2]) if kind == "min" else max(valid_pairs, key=lambda x: x[2])
        ext_pos_idx, ext_fh, ext_t = ext_item
        ext_pos_frac = ext_pos_idx / max(1, len(fhrs) - 1)
        sorted_t = sorted([x[2] for x in valid_pairs], reverse=(kind == "max"))
        top3_mean = float(np.mean(sorted_t[: min(3, len(sorted_t))]))
        ext_3hr_diff = ext_t - top3_mean
    else:
        ext_fh = fhrs[len(fhrs) // 2]
        ext_t = feats["hrrr_ext_t"]
        ext_pos_frac = 0.5
        ext_3hr_diff = 0.0

    # Conditions specifically AT the extreme hour
    u_ext = _arr_val(u10_arr, ext_fh, np.nan)
    v_ext = _arr_val(v10_arr, ext_fh, np.nan)
    wspd_ext = math.hypot(u_ext * 1.94384, v_ext * 1.94384) if not (np.isnan(u_ext) or np.isnan(v_ext)) else feats["hrrr_wspd10_kt"]
    tcdc_ext = float(np.clip(_arr_val(tcdc_arr, ext_fh, feats["hrrr_tcdc"]), 0.0, 100.0))
    rh_ext = float(np.clip(_arr_val(rh_arr, ext_fh, feats["hrrr_win_rh"]), 0.0, 100.0))
    dlwrf_ext = float(_arr_val(dlwrf_arr, ext_fh, feats["hrrr_dlwrf"]))
    rci_ext = (1.0 - tcdc_ext / 100.0) * math.exp(-max(0.0, wspd_ext) / 5.0)

    # Window max mixing / cloud bursts
    wspds_win = []
    tcdcs_win = []
    for fh in fhrs:
        u_v, v_v = _arr_val(u10_arr, fh), _arr_val(v10_arr, fh)
        if not (np.isnan(u_v) or np.isnan(v_v)):
            wspds_win.append(math.hypot(u_v * 1.94384, v_v * 1.94384))
        tc_v = _arr_val(tcdc_arr, fh)
        if not np.isnan(tc_v):
            tcdcs_win.append(float(np.clip(tc_v, 0.0, 100.0)))

    wspd10_max_win = float(max(wspds_win)) if wspds_win else feats["hrrr_wspd10_kt"]
    tcdc_max_win = float(max(tcdcs_win)) if tcdcs_win else feats["hrrr_tcdc"]

    # Synoptic tendencies across window (end minus start)
    t700_s, t700_e = _k_to_c(_arr_val(t700_arr, fhrs[0])), _k_to_c(_arr_val(t700_arr, fhrs[-1]))
    d_tmp700 = float(t700_e - t700_s) if not (np.isnan(t700_s) or np.isnan(t700_e)) else 0.0

    h500_s, h500_e = _arr_val(h500_arr, fhrs[0]), _arr_val(h500_arr, fhrs[-1])
    d_hgt500 = float(h500_e - h500_s) if not (np.isnan(h500_s) or np.isnan(h500_e)) else 0.0

    pw_s, pw_e = _arr_val(pwat_arr, fhrs[0]), _arr_val(pwat_arr, fhrs[-1])
    d_pwat = float(pw_e - pw_s) if not (np.isnan(pw_s) or np.isnan(pw_e)) else 0.0

    # Antecedent 6-hour pre-window conditioning (if earlier forecast hours exist in same run)
    pre_fhrs = [fh for fh in range(max(1, fhrs[0] - 6), fhrs[0])]
    if pre_fhrs:
        pre_ts = [_k_to_f(_arr_val(tmp_arr, fh)) for fh in pre_fhrs]
        valid_pre_t = [x for x in pre_ts if not np.isnan(x)]
        pre_mean_t = float(np.mean(valid_pre_t)) if valid_pre_t else feats["hrrr_win_temp"]

        pre_sw = [_arr_val(dswrf_arr, fh) for fh in pre_fhrs]
        valid_sw = [max(0.0, x) for x in pre_sw if not np.isnan(x)]
        pre_dswrf = float(np.mean(valid_sw)) if valid_sw else feats["hrrr_dswrf"]
    else:
        pre_mean_t = feats["hrrr_win_temp"]
        pre_dswrf = feats["hrrr_dswrf"]

    evap_cool = math.log1p(max(0.0, feats["hrrr_qpf_in"]) * 10.0) * max(0.0, feats["hrrr_win_dpd"])

    feats["ext_pos_frac"] = float(ext_pos_frac)
    feats["ext_minus_win_mean"] = float(ext_t - feats["hrrr_win_temp"])
    feats["ext_3hr_diff"] = float(ext_3hr_diff)
    feats["wspd_at_ext"] = float(wspd_ext)
    feats["tcdc_at_ext"] = float(tcdc_ext)
    feats["rh_at_ext"] = float(rh_ext)
    feats["dlwrf_at_ext"] = float(dlwrf_ext)
    feats["rci_at_ext"] = float(rci_ext)
    feats["wspd10_max_win"] = float(wspd10_max_win)
    feats["tcdc_max_win"] = float(tcdc_max_win)
    feats["d_tmp700_win"] = float(d_tmp700)
    feats["abs_d_tmp700_win"] = abs(float(d_tmp700))
    feats["d_hgt500_win"] = float(d_hgt500)
    feats["d_pwat_win"] = float(d_pwat)
    feats["pre_mean_t"] = float(pre_mean_t)
    feats["pre_dswrf_mean"] = float(pre_dswrf)
    feats["evap_cool_proxy"] = float(evap_cool)
    return feats


def extract_station_data_worker(task: tuple) -> dict:
    """Worker that loads one station's Zarr + Obs pkl, extracts all 12 period DataFrames + gap-free HRRR summaries, and frees raw arrays."""
    sid, meta = task
    obs_df = load_obs_pkl(sid)
    zarr_bundle = load_zarr_matrix_pkl(sid)
    if obs_df.empty or not zarr_bundle:
        return {}

    run_dts = zarr_bundle["run_dts"]
    var_mats = zarr_bundle["vars"]
    periods_data = {}
    grid_summaries = {}

    for cyc, periods in CYCLE_PERIODS.items():
        cyc_hr = int(cyc.replace("Z", ""))
        for period in periods:
            slot_key = f"{cyc}_{period['key']}"
            obs_col = "obs_min" if period["kind"] == "min" else "obs_max"
            has_obs_col = obs_col in obs_df.columns

            rows = []
            g_inits, g_ext, g_tcdc, g_snow, g_qpf = [], [], [], [], []

            for r_idx, init_dt in enumerate(run_dts):
                if init_dt.hour != cyc_hr:
                    continue
                var_arrays = {vkey: mat[r_idx] for vkey, mat in var_mats.items()}
                feats = extract_period_features(var_arrays, period, init_dt, meta)
                if not feats:
                    continue

                # Gap-free HRRR summary for neighbor mesoscale features
                g_inits.append(init_dt)
                g_ext.append(float(feats["hrrr_ext_t"]))
                g_tcdc.append(float(feats["hrrr_tcdc"]))
                g_snow.append(float(feats["hrrr_snow_in"]))
                g_qpf.append(float(feats["hrrr_qpf_in"]))

                if not has_obs_col:
                    continue
                v_date = pd.Timestamp(get_verify_date_mst(init_dt, period["fhrs"]))
                if v_date not in obs_df.index:
                    continue
                target_val = obs_df.loc[v_date, obs_col]
                if pd.isna(target_val):
                    continue

                feats = add_physics_features(feats, var_arrays, period["fhrs"])
                feats = add_v3_trajectory_features(feats, var_arrays, period)
                feats["target"] = float(target_val)
                feats["verify_date"] = v_date
                feats["init_dt"] = init_dt
                rows.append(feats)

            if g_inits:
                grid_summaries[slot_key] = pd.DataFrame({
                    "ext_t": np.array(g_ext, dtype=np.float32),
                    "tcdc": np.array(g_tcdc, dtype=np.float32),
                    "snow": np.array(g_snow, dtype=np.float32),
                    "qpf": np.array(g_qpf, dtype=np.float32),
                }, index=pd.Index(g_inits, name="init_dt"))

            if len(rows) >= 200:
                df_p = pd.DataFrame(rows).sort_values("verify_date").reset_index(drop=True)
                periods_data[slot_key] = df_p

    return {
        "sid": sid,
        "meta": meta,
        "periods": periods_data,
        "grid_summaries": grid_summaries,
    }


def build_neighbor_topology(all_meta: dict, target_ids: list, max_radius_km: float = 95.0) -> tuple:
    """Finds 6 nearest neighbors + 2 highest-elevation neighbors within max_radius_km for each station."""
    sids = sorted(all_meta.keys())
    topo = {}
    needed_context = set(target_ids)

    # Also include up to 35 diverse stations across Northern AZ for strong regional pooling
    step = max(1, len(sids) // 35)
    for s in sids[::step]:
        needed_context.add(s)

    for sid in sids:
        m0 = all_meta[sid]
        lat0, lon0, el0 = m0["lat"], m0["lon"], float(m0.get("elev_ft", 5000))
        cands = []
        for oid in sids:
            if oid == sid:
                continue
            m1 = all_meta[oid]
            dist = haversine_km(lat0, lon0, m1["lat"], m1["lon"])
            if dist <= max_radius_km:
                cands.append((dist, float(m1.get("elev_ft", 5000)), oid))
        cands.sort(key=lambda x: x[0])
        nearest = cands[:6]
        higher = sorted([c for c in cands if c[1] >= el0 + 350.0], key=lambda x: (-x[1], x[0]))[:2]
        if not higher and cands:
            higher = sorted(cands, key=lambda x: -x[1])[:1]

        topo[sid] = {
            "nearest": nearest,
            "higher": higher,
            "reg_mean_elev": float(np.mean([c[1] for c in nearest] + [el0])) if nearest else el0,
        }
        if sid in target_ids:
            for _, _, oid in nearest + higher:
                needed_context.add(oid)

    return topo, sorted(needed_context)


def attach_mesoscale_features(df_p: pd.DataFrame, sid: str, meta: dict, slot_key: str, topo_info: dict, extracted_store: dict) -> pd.DataFrame:
    """Attaches 3D mesoscale neighbor HRRR gradients aligned strictly by init_dt."""
    el0 = float(meta.get("elev_ft", 5000))
    idx = pd.Index(df_p["init_dt"])
    local_ext = df_p["hrrr_ext_t"].values.astype(np.float64)

    near_exts, near_tcdcs, near_qpfs = [], [], []
    for dist_km, el_n, nid in topo_info["nearest"]:
        g_df = extracted_store.get(nid, {}).get("grid_summaries", {}).get(slot_key)
        if g_df is None:
            continue
        sub = g_df.reindex(idx)
        # Lapse-rate adjust neighbor HRRR ext_t to target elevation (~3.5°F per 1000 ft) for fair horizontal anomaly
        lapse_adj = (el_n - el0) * 0.0035
        near_exts.append(sub["ext_t"].values.astype(np.float64) + lapse_adj)
        near_tcdcs.append(sub["tcdc"].values.astype(np.float64))
        near_qpfs.append(sub["qpf"].values.astype(np.float64))

    if near_exts:
        ext_mat = np.vstack(near_exts)
        reg_mean_ext = np.nanmean(ext_mat, axis=0)
        reg_std_ext = np.nanstd(ext_mat, axis=0)
        reg_tcdc = np.nanmean(np.vstack(near_tcdcs), axis=0)
        reg_qpf = np.nanmean(np.vstack(near_qpfs), axis=0)

        reg_anom = np.where(np.isnan(reg_mean_ext), 0.0, local_ext - reg_mean_ext)
        reg_spread = np.where(np.isnan(reg_std_ext), 0.0, reg_std_ext)
        reg_tcdc = np.where(np.isnan(reg_tcdc), df_p["hrrr_tcdc"].values, reg_tcdc)
        reg_qpf = np.where(np.isnan(reg_qpf), df_p["hrrr_qpf_in"].values, reg_qpf)
    else:
        reg_anom = np.zeros(len(df_p), dtype=np.float64)
        reg_spread = np.zeros(len(df_p), dtype=np.float64)
        reg_tcdc = df_p["hrrr_tcdc"].values.astype(np.float64)
        reg_qpf = df_p["hrrr_qpf_in"].values.astype(np.float64)

    high_diffs, high_snows = [], []
    for dist_km, el_h, hid in topo_info["higher"]:
        g_df = extracted_store.get(hid, {}).get("grid_summaries", {}).get(slot_key)
        if g_df is None:
            continue
        sub = g_df.reindex(idx)
        # Potential temperature proxy: ridge temp + dry adiabatic warming to valley floor minus valley temp
        pot_diff = (sub["ext_t"].values.astype(np.float64) + (el_h - el0) * 0.0054) - local_ext
        high_diffs.append(pot_diff)
        high_snows.append(sub["snow"].values.astype(np.float64))

    if high_diffs:
        ridge_diff = np.nanmean(np.vstack(high_diffs), axis=0)
        ridge_diff = np.where(np.isnan(ridge_diff), 0.0, ridge_diff)
        upwind_snow = np.nanmax(np.vstack(high_snows), axis=0)
        upwind_snow = np.where(np.isnan(upwind_snow), df_p["hrrr_snow_in"].values, upwind_snow)
    else:
        ridge_diff = np.zeros(len(df_p), dtype=np.float64)
        upwind_snow = df_p["hrrr_snow_in"].values.astype(np.float64)

    out = df_p.copy()
    out["meso_ridge_t_diff"] = ridge_diff
    out["meso_reg_t_anom"] = reg_anom
    out["meso_reg_t_spread"] = reg_spread
    out["meso_upwind_snow"] = upwind_snow
    out["meso_reg_tcdc"] = reg_tcdc
    out["meso_reg_qpf"] = reg_qpf
    return out


def attach_analog_twin_features(df_p: pd.DataFrame, split_idx: int, k_neighbors: int = 25) -> pd.DataFrame:
    """Computes strictly causal K=25 Historical Analog Twin median residual and IQR from the training archive."""
    mat = df_p[ANALOG_MATCH_COLS].values.astype(np.float64)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    tr_mat = mat[:split_idx]
    mu = np.mean(tr_mat, axis=0)
    sd = np.std(tr_mat, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)

    z_all = (mat - mu) / sd
    z_tr = z_all[:split_idx]
    res_tr = (df_p["target"].values[:split_idx] - df_p["hrrr_ext_t"].values[:split_idx]).astype(np.float64)

    doy_all = df_p["verify_date"].dt.dayofyear.values.astype(np.float64)
    doy_tr = doy_all[:split_idx]
    dt_days = df_p["verify_date"].values.astype("datetime64[D]").astype(np.int64)
    dt_tr = dt_days[:split_idx]

    n = len(df_p)
    med_out = np.zeros(n, dtype=np.float64)
    iqr_out = np.full(n, float(np.percentile(res_tr, 75) - np.percentile(res_tr, 25)), dtype=np.float64)

    # Feature importance weights for analog matching (emphasize RCI, snow, inversion, synoptic shift)
    col_w = np.array([1.0, 1.5, 1.0, 1.2, 1.4, 1.2, 1.0, 1.3], dtype=np.float64)
    zw_all = z_all * col_w
    zw_tr = z_tr * col_w

    for i in range(n):
        raw_doy_diff = np.abs(doy_tr - doy_all[i])
        doy_dist = np.minimum(raw_doy_diff, 365.25 - raw_doy_diff)
        valid = doy_dist <= 45.0
        if i < split_idx:
            # Exclude +-5 days around self in training to prevent synoptic autocorrelation leakage
            valid = valid & (np.abs(dt_tr - dt_days[i]) > 5)

        cand_idx = np.flatnonzero(valid)
        if len(cand_idx) < 8:
            cand_idx = np.flatnonzero(np.abs(dt_tr - dt_days[i]) > 5) if i < split_idx else np.arange(split_idx)

        diff = zw_tr[cand_idx] - zw_all[i]
        dists = np.sqrt(np.sum(diff * diff, axis=1))
        k_use = min(k_neighbors, len(cand_idx))
        top_local = np.argpartition(dists, k_use - 1)[:k_use]
        chosen_res = res_tr[cand_idx[top_local]]
        chosen_d = dists[top_local]

        # Distance-weighted trimmed/median blend for smooth, outlier-proof analog guidance
        wts = 1.0 / (chosen_d + 0.35)
        order = np.argsort(chosen_res)
        s_res = chosen_res[order]
        s_wts = wts[order]
        cdf = np.cumsum(s_wts) / np.sum(s_wts)
        q25 = float(np.interp(0.25, cdf, s_res))
        q50 = float(np.interp(0.50, cdf, s_res))
        q75 = float(np.interp(0.75, cdf, s_res))
        med_out[i] = q50
        iqr_out[i] = q75 - q25

    out = df_p.copy()
    out["anen_med_res"] = med_out
    out["anen_iqr_res"] = iqr_out
    return out


def add_static_pooled_cols(df_p: pd.DataFrame, meta: dict, reg_mean_elev: float) -> pd.DataFrame:
    out = df_p.copy()
    el = float(meta.get("elev_ft", 5000))
    c_min = meta.get("clim_min_w", [40.0, 0.0, 0.0])[0]
    c_max = meta.get("clim_max_w", [70.0, 0.0, 0.0])[0]
    out["stn_elev_kft"] = el / 1000.0
    out["stn_lat"] = float(meta.get("lat", 35.2))
    out["stn_lon"] = float(meta.get("lon", -111.6))
    out["stn_elev_rel_reg"] = (el - reg_mean_elev) / 1000.0
    out["stn_clim_amp"] = float(c_max - c_min)
    out["stn_is_coop"] = 1.0 if meta.get("network") == "AZCLIMATE" else 0.0
    return out


def clean_xy(df: pd.DataFrame, cols: list, ref_medians: np.ndarray = None) -> tuple:
    raw = df[cols].values.astype(np.float64)
    if ref_medians is None:
        ref_medians = np.nanmedian(raw, axis=0)
        ref_medians = np.where(np.isnan(ref_medians), 0.0, ref_medians)
    inds = np.where(np.isnan(raw))
    if len(inds[0]) > 0:
        raw = raw.copy()
        raw[inds] = np.take(ref_medians, inds[1])
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return raw, ref_medians


def compute_pattern_change_index(df_p: pd.DataFrame) -> np.ndarray:
    """Computes daily synoptic Pattern-Change Index (PCI) from 24h airmass/cloud/wind jumps + in-window frontal shift."""
    n = len(df_p)
    pci = np.zeros(n, dtype=np.float64)
    dt_days = df_p["verify_date"].values.astype("datetime64[D]").astype(np.int64)
    t700 = df_p["hrrr_tmp_700"].values.astype(np.float64)
    tcdc = df_p["hrrr_tcdc"].values.astype(np.float64)
    wspd = df_p["hrrr_wspd10_kt"].values.astype(np.float64)
    in_front = df_p["abs_d_tmp700_win"].values.astype(np.float64)

    for i in range(n):
        prev_mask = (dt_days < dt_days[i]) & (dt_days >= dt_days[i] - 3)
        if np.any(prev_mask):
            j = np.flatnonzero(prev_mask)[-1]
            d_t700 = abs(t700[i] - t700[j]) / 3.0
            d_tcdc = abs(tcdc[i] - tcdc[j]) / 40.0
            d_wspd = abs(wspd[i] - wspd[j]) / 6.0
        else:
            d_t700, d_tcdc, d_wspd = 0.0, 0.0, 0.0
        pci[i] = d_t700 + (in_front[i] / 2.5) + 0.7 * d_tcdc + 0.7 * d_wspd
    return pci


def fit_station_local_models_worker(task: tuple) -> dict:
    """Fits M0, R5, H1, H2, H3, and H4 base predictions for one (station, slot_key)."""
    sid, slot_key, df_p, split_idx, reg_pred_all = task

    tr_df = df_p.iloc[:split_idx]
    te_df = df_p.iloc[split_idx:]

    y_tr = tr_df["target"].values.astype(np.float64)
    y_te = te_df["target"].values.astype(np.float64)
    y_all = df_p["target"].values.astype(np.float64)
    raw_tr = tr_df["hrrr_ext_t"].values.astype(np.float64)
    raw_te = te_df["hrrr_ext_t"].values.astype(np.float64)
    raw_all = df_p["hrrr_ext_t"].values.astype(np.float64)
    res_tr = y_tr - raw_tr

    # M0: Original MOS (Forward-screening OLS)
    sel0, wts0 = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)
    pred_m0_te = np.column_stack([np.ones(len(te_df)), te_df[sel0].values]) @ wts0

    # R5: Current Super MOS Base (50% Ridge + 50% L1-HistGBDT on v2 physics)
    X_tr_v2, med_v2 = clean_xy(tr_df, PHYSICS_V2_COLS)
    X_all_v2, _ = clean_xy(df_p, PHYSICS_V2_COLS, med_v2)

    ridge_v2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_v2.fit(X_tr_v2, res_tr)
    gbdt_v2 = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.04, max_iter=160,
        max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
    )
    gbdt_v2.fit(X_tr_v2, res_tr)
    pred_r5_all = raw_all + 0.5 * ridge_v2.predict(X_all_v2) + 0.5 * gbdt_v2.predict(X_all_v2)

    # H1: Physics v3 (Intra-window trajectory + extreme-hour + synoptic tendency + antecedent)
    X_tr_v3, med_v3 = clean_xy(tr_df, PHYSICS_V3_COLS)
    X_all_v3, _ = clean_xy(df_p, PHYSICS_V3_COLS, med_v3)

    ridge_v3 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_v3.fit(X_tr_v3, res_tr)
    gbdt_v3 = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.04, max_iter=160,
        max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
    )
    gbdt_v3.fit(X_tr_v3, res_tr)
    pred_h1_all = raw_all + 0.5 * ridge_v3.predict(X_all_v3) + 0.5 * gbdt_v3.predict(X_all_v3)

    # H2: Physics v3 + 3D Mesoscale Spatial Gradients + Historical Analog Twins (AnEn)
    X_tr_h2, med_h2 = clean_xy(tr_df, HYPER_LOCAL_COLS)
    X_all_h2, _ = clean_xy(df_p, HYPER_LOCAL_COLS, med_h2)

    ridge_h2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_h2.fit(X_tr_h2, res_tr)
    gbdt_h2 = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.04, max_iter=160,
        max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
    )
    gbdt_h2.fit(X_tr_h2, res_tr)
    pred_h2_all = raw_all + 0.5 * ridge_h2.predict(X_all_h2) + 0.5 * gbdt_h2.predict(X_all_h2)

    # H3: Diverse MAE Ensemble (Huber/Ridge Linear + HistGBDT + LightGBM + Symmetric CatBoost)
    try:
        huber = make_pipeline(StandardScaler(), HuberRegressor(alpha=15.0, epsilon=1.35, max_iter=300))
        huber.fit(X_tr_h2, res_tr)
        lin_res_all = 0.5 * ridge_h2.predict(X_all_h2) + 0.5 * huber.predict(X_all_h2)
    except Exception:
        lin_res_all = ridge_h2.predict(X_all_h2)

    lgbm = LGBMRegressor(
        objective="mae", n_estimators=220, learning_rate=0.035,
        num_leaves=15, max_depth=5, min_child_samples=25,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.72,
        reg_alpha=0.5, reg_lambda=2.5, n_jobs=1, random_state=42, verbose=-1,
    )
    lgbm.fit(X_tr_h2, res_tr)
    lgbm_res_all = lgbm.predict(X_all_h2)

    cat = CatBoostRegressor(
        loss_function="MAE", iterations=260, learning_rate=0.04,
        depth=5, l2_leaf_reg=4.0, random_seed=42, thread_count=1, verbose=0,
    )
    cat.fit(X_tr_h2, res_tr)
    cat_res_all = cat.predict(X_all_h2)

    hgb_res_all = gbdt_h2.predict(X_all_h2)

    sub_preds_all = {
        "lin_huber_ridge": raw_all + lin_res_all,
        "hist_gbdt_l1": raw_all + hgb_res_all,
        "lightgbm_l1": raw_all + lgbm_res_all,
        "catboost_l1": raw_all + cat_res_all,
        "pooled_regional_l1": raw_all + reg_pred_all,
        "analog_twin_med": raw_all + df_p["anen_med_res"].values.astype(np.float64),
    }

    # H3 static blend: 30% Robust Linear + 20% HistGBDT + 25% LightGBM + 25% CatBoost
    pred_h3_all = (
        0.30 * sub_preds_all["lin_huber_ridge"]
        + 0.20 * sub_preds_all["hist_gbdt_l1"]
        + 0.25 * sub_preds_all["lightgbm_l1"]
        + 0.25 * sub_preds_all["catboost_l1"]
    )

    # H4 Global-Local Blend: 78% Station Specialist (H3) + 22% Regional Northern AZ Foundation
    pred_h4_all = 0.78 * pred_h3_all + 0.22 * sub_preds_all["pooled_regional_l1"]

    # Standardized regime state for Analog-EWMA (fitted strictly on tr_df)
    reg_mat, med_reg = clean_xy(tr_df, REGIME_KERNEL_COLS)
    reg_all, _ = clean_xy(df_p, REGIME_KERNEL_COLS, med_reg)
    r_mu = np.mean(reg_mat, axis=0)
    r_sd = np.where(np.std(reg_mat, axis=0) < 1e-6, 1.0, np.std(reg_mat, axis=0))
    z_regime_all = (reg_all - r_mu) / r_sd

    pci_all = compute_pattern_change_index(df_p)
    # Normalize gain importances per station so every station contributes equally
    imp_raw = lgbm.booster_.feature_importance(importance_type="gain").astype(np.float64)
    imp_norm = imp_raw / max(1e-9, np.sum(imp_raw))

    return {
        "sid": sid,
        "slot_key": slot_key,
        "split_idx": split_idx,
        "verify_dates": df_p["verify_date"],
        "y_all": y_all,
        "raw_all": raw_all,
        "pci_all": pci_all,
        "z_regime_all": z_regime_all,
        "pred_m0_te": pred_m0_te,
        "pred_r5_all": pred_r5_all,
        "pred_h1_all": pred_h1_all,
        "pred_h2_all": pred_h2_all,
        "pred_h3_all": pred_h3_all,
        "pred_h4_all": pred_h4_all,
        "sub_preds_all": sub_preds_all,
        "lgbm_gain_norm": imp_norm,
    }


def compute_causal_ewma_std(dates: pd.Series, errors: np.ndarray, lag_days: int = 2, halflife_days: float = 7.0, damp: float = 0.5, prior_k: float = 2.0) -> np.ndarray:
    """Exact production Super MOS (R6) causal time-only EWMA."""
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
            ewma = float(np.sum(w * errors[mask]) / (np.sum(w) + prior_k))
            adj[i] = damp * np.clip(ewma, -5.0, 5.0)
    return adj


def compute_analog_regime_ewma(dates: pd.Series, errors: np.ndarray, z_regime: np.ndarray, lag_days: int = 2, halflife_days: float = 12.0, sigma: float = 1.75, damp: float = 0.62, prior_k: float = 2.0) -> np.ndarray:
    """H5: 45-day Kernel-Weighted Analog-EWMA (Recency x Atmospheric State Similarity)."""
    n = len(dates)
    adj = np.zeros(n, dtype=np.float64)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    decay = math.log(2.0) / halflife_days
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma * z_regime.shape[1])

    for i in range(n):
        cutoff = dt_arr[i] - lag_days
        mask = (dt_arr <= cutoff) & (dt_arr >= cutoff - 45)
        if np.any(mask):
            age = (cutoff - dt_arr[mask]).astype(np.float64)
            w_time = np.exp(-decay * age)
            diff = z_regime[mask] - z_regime[i]
            d2 = np.sum(diff * diff, axis=1)
            w_sim = np.exp(-d2 * inv_2sig2)
            w = w_time * w_sim
            w_sum = float(np.sum(w))
            if w_sum > 1e-6:
                ewma = float(np.sum(w * errors[mask]) / (w_sum + prior_k))
                adj[i] = damp * np.clip(ewma, -5.5, 5.5)
    return adj


def compute_spatial_neighbor_ewma(
    dates: pd.Series,
    own_analog_adj: np.ndarray,
    own_time_adj: np.ndarray,
    pci_all: np.ndarray,
    sid: str,
    meta: dict,
    topo_info: dict,
    neighbor_err_series: dict,
    lag_days: int = 2,
    halflife_days: float = 8.0,
) -> np.ndarray:
    """H6: Pattern-Change-Gated Hybrid Analog/Time EWMA + 5-Nearest-Neighbor Empirical Bayes Error Sharing."""
    n = len(dates)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    el0 = float(meta.get("elev_ft", 5000))
    decay = math.log(2.0) / halflife_days

    # Gate pure time-EWMA down when PCI spikes (sudden pattern change), leaning on regime-aware Analog-EWMA
    gate_persist = np.exp(-np.maximum(0.0, pci_all - 1.2) / 2.2)
    own_hybrid = (1.0 - 0.35 * gate_persist) * own_analog_adj + (0.35 * gate_persist) * own_time_adj

    near_list = [
        (dist_km, el_n, nid)
        for dist_km, el_n, nid in topo_info["nearest"][:5]
        if nid in neighbor_err_series
    ]
    if not near_list:
        return own_hybrid

    neigh_adj = np.zeros(n, dtype=np.float64)
    has_neigh = np.zeros(n, dtype=bool)

    for i in range(n):
        cutoff = dt_arr[i] - lag_days
        earliest = cutoff - 18
        num, den = 0.0, 0.0
        for dist_km, el_n, nid in near_list:
            n_dt, n_err = neighbor_err_series[nid]
            mask = (n_dt <= cutoff) & (n_dt >= earliest)
            if not np.any(mask):
                continue
            age = (cutoff - n_dt[mask]).astype(np.float64)
            w_t = np.exp(-decay * age)
            n_ewma = float(np.sum(w_t * np.clip(n_err[mask], -7.0, 7.0)) / (np.sum(w_t) + 2.5))
            w_spatial = math.exp(-dist_km / 45.0) * math.exp(-abs(el_n - el0) / 1800.0)
            num += w_spatial * n_ewma
            den += w_spatial
        if den > 1e-4:
            neigh_adj[i] = 0.50 * gate_persist[i] * np.clip(num / den, -4.5, 4.5)
            has_neigh[i] = True

    return np.where(has_neigh, 0.75 * own_hybrid + 0.25 * neigh_adj, own_hybrid)


def compute_online_hedge_predictions(dates: pd.Series, y_all: np.ndarray, sub_preds: dict, lag_days: int = 2, gamma: float = 0.965, eta: float = 0.06) -> np.ndarray:
    """H7: Strictly causal (t - 2d) Discounted Online Hedge across the 6 diverse sub-models."""
    keys = SUBMODEL_NAMES
    m_cnt = len(keys)
    mat = np.column_stack([sub_preds[k] for k in keys])  # (n, M)
    n = len(dates)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)

    # Prior weights favoring strong local + regional learners, allowing Analog Twin to surge if regimes shift
    prior_w = np.array([0.22, 0.16, 0.21, 0.21, 0.15, 0.05], dtype=np.float64)
    log_w = np.log(prior_w)
    out = np.zeros(n, dtype=np.float64)
    ptr = 0

    for i in range(n):
        cutoff = dt_arr[i] - lag_days
        while ptr < i and dt_arr[ptr] <= cutoff:
            losses = np.clip(np.abs(y_all[ptr] - mat[ptr]), 0.0, 12.0)
            log_w = gamma * log_w + (1.0 - gamma) * np.log(prior_w) - eta * losses
            ptr += 1

        lw = log_w - np.max(log_w)
        w = np.exp(lw)
        w = w / np.sum(w)
        w = np.clip(w, 0.03, 0.45)
        w = w / np.sum(w)
        out[i] = float(np.dot(w, mat[i]))
    return out


def probe_multimodel_sources() -> dict:
    """Fast (<3s), non-fatal HTTP readiness probe of GFS/ECMWF S3 & dynamical.org Zarr endpoints for Iteration 2."""
    probe = {}
    s = requests.Session()
    test_dt = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=2)).strftime("%Y%m%d")

    checks = {
        "noaa_gfs_s3_idx": f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{test_dt}/00/atmos/gfs.t00z.pgrb2.0p25.f024.idx",
        "dynamical_gfs_stac": "https://stac.dynamical.org/noaa-gfs-forecast/collection.json",
        "dynamical_ifs_ens_stac": "https://stac.dynamical.org/ecmwf-ifs-ens-forecast-15-day-0-25-degree/collection.json",
        "ecmwf_open_s3_index": f"https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/{test_dt}/00z/ifs/0p25/oper/{test_dt}000000-24h-oper-fc.index",
    }
    for name, url in checks.items():
        t0 = time.time()
        try:
            r = s.get(url, timeout=4)
            info = {"status": r.status_code, "ms": int((time.time() - t0) * 1000)}
            if r.status_code == 200 and name.endswith("_stac"):
                js = r.json()
                info["assets"] = list(js.get("assets", {}).keys())[:6]
            elif r.status_code == 200 and name.endswith("_idx"):
                info["lines"] = len(r.text.splitlines())
            probe[name] = info
        except Exception as exc:
            probe[name] = {"status": "error", "detail": str(exc)[:120]}
    return probe


def build_kind_report(station_slots: dict, eval_ids: list, all_meta: dict, kind: str, imp_accum: list) -> dict:
    """Aggregates holdout errors across Overall, Persistent vs Sudden Pattern-Change, Day-1 vs Day-2, and Season."""
    stn_records = []

    for sid in eval_ids:
        slots = [v for k, v in station_slots.get(sid, {}).items() if v["kind"] == kind]
        if not slots:
            continue

        obs_l, raw_l, cool_l, pci_l, day2_l = [], [], [], [], []
        m_preds = {m: [] for m in METHOD_NAMES}
        sub_preds = {sm: [] for sm in SUBMODEL_NAMES}

        for sl in slots:
            obs_l.append(sl["y_te"])
            raw_l.append(sl["raw_te"])
            cool_l.append(sl["cool_te"])
            pci_l.append(sl["pci_te"])
            day2_l.append(np.full(len(sl["y_te"]), sl["is_day2"], dtype=bool))
            for m in METHOD_NAMES:
                m_preds[m].append(sl["preds_te"][m])
            for sm in SUBMODEL_NAMES:
                sub_preds[sm].append(sl["sub_te"][sm])

        y = np.concatenate(obs_l)
        raw = np.concatenate(raw_l)
        cool = np.concatenate(cool_l)
        pci = np.concatenate(pci_l)
        day2 = np.concatenate(day2_l)
        change_mask = pci >= np.percentile(pci, 75)

        err_map = {m: (np.concatenate(m_preds[m]) - y) for m in METHOD_NAMES}
        sub_err_map = {sm: (np.concatenate(sub_preds[sm]) - y) for sm in SUBMODEL_NAMES}

        stn_records.append({
            "id": sid,
            "name": all_meta[sid]["name"],
            "net": all_meta[sid]["network"],
            "elev_ft": int(all_meta[sid].get("elev_ft", 5000)),
            "n": int(len(y)),
            "raw_err": raw - y,
            "cool": cool,
            "change": change_mask,
            "day2": day2,
            "err_map": err_map,
            "sub_err_map": sub_err_map,
        })

    if not stn_records:
        return {}

    g_raw = np.concatenate([r["raw_err"] for r in stn_records])
    g_cool = np.concatenate([r["cool"] for r in stn_records])
    g_change = np.concatenate([r["change"] for r in stn_records])
    g_day2 = np.concatenate([r["day2"] for r in stn_records])

    r6_mae = float(np.mean(np.abs(np.concatenate([r["err_map"]["R6_super_mos_current"] for r in stn_records]))))
    m0_mae = float(np.mean(np.abs(np.concatenate([r["err_map"]["M0_original_ols"] for r in stn_records]))))

    leaderboard = []
    for m in METHOD_NAMES:
        ge = np.concatenate([r["err_map"][m] for r in stn_records])
        mae = float(np.mean(np.abs(ge)))
        wins_r6 = sum(
            1 for r in stn_records
            if np.mean(np.abs(r["err_map"][m])) < np.mean(np.abs(r["err_map"]["R6_super_mos_current"]))
        )
        leaderboard.append({
            "method": m,
            "mae": round(mae, 3),
            "delta_vs_R6": round(mae - r6_mae, 3),
            "delta_vs_M0": round(mae - m0_mae, 3),
            "persist_mae": round(float(np.mean(np.abs(ge[~g_change]))), 3),
            "change_mae": round(float(np.mean(np.abs(ge[g_change]))), 3),
            "day1_mae": round(float(np.mean(np.abs(ge[~g_day2]))), 3) if np.any(~g_day2) else None,
            "day2_mae": round(float(np.mean(np.abs(ge[g_day2]))), 3) if np.any(g_day2) else None,
            "cool_mae": round(float(np.mean(np.abs(ge[g_cool]))), 3),
            "warm_mae": round(float(np.mean(np.abs(ge[~g_cool]))), 3),
            "rmse": round(float(np.sqrt(np.mean(ge ** 2))), 3),
            "p95_abs_err": round(float(np.percentile(np.abs(ge), 95)), 2),
            "win_rate_vs_R6_pct": round(100.0 * wins_r6 / len(stn_records), 1),
        })
    leaderboard.sort(key=lambda x: x["mae"])

    submodel_scores = {}
    for sm in SUBMODEL_NAMES:
        se = np.concatenate([r["sub_err_map"][sm] for r in stn_records])
        submodel_scores[sm] = {
            "mae": round(float(np.mean(np.abs(se))), 3),
            "persist_mae": round(float(np.mean(np.abs(se[~g_change]))), 3),
            "change_mae": round(float(np.mean(np.abs(se[g_change]))), 3),
        }

    best_method = leaderboard[0]["method"]
    stn_rows = []
    for r in stn_records:
        m_r6 = float(np.mean(np.abs(r["err_map"]["R6_super_mos_current"])))
        m_best = float(np.mean(np.abs(r["err_map"][best_method])))
        stn_rows.append({
            "id": r["id"],
            "name": r["name"],
            "net": r["net"],
            "elev_ft": r["elev_ft"],
            "raw": round(float(np.mean(np.abs(r["raw_err"]))), 3),
            "M0": round(float(np.mean(np.abs(r["err_map"]["M0_original_ols"]))), 3),
            "R6": round(m_r6, 3),
            "H4": round(float(np.mean(np.abs(r["err_map"]["H4_global_local_pooled_base"]))), 3),
            "H5": round(float(np.mean(np.abs(r["err_map"]["H5_analog_regime_ewma"]))), 3),
            "H6": round(float(np.mean(np.abs(r["err_map"]["H6_hybrid_spatial_ewma"]))), 3),
            "H7": round(float(np.mean(np.abs(r["err_map"]["H7_hyper_online_hedge"]))), 3),
            "best_delta_vs_R6": round(m_best - m_r6, 3),
        })
    stn_rows.sort(key=lambda x: x["best_delta_vs_R6"])

    top_features = []
    if imp_accum:
        mean_imp = np.mean(np.vstack(imp_accum), axis=0)
        order = np.argsort(mean_imp)[::-1][:18]
        top_features = [
            {"feature": HYPER_LOCAL_COLS[idx], "gain_pct": round(float(100.0 * mean_imp[idx]), 2)}
            for idx in order
        ]

    return {
        "stations_evaluated": len(stn_records),
        "total_holdout_forecasts": int(len(g_raw)),
        "raw_hrrr_pooled_mae": round(float(np.mean(np.abs(g_raw))), 3),
        "best_method": best_method,
        "leaderboard": leaderboard,
        "standalone_submodels": submodel_scores,
        "top_18_features_lgbm_gain": top_features,
        "stations_detail": stn_rows,
    }


def main():
    t_start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-stations", action="store_true", help="Evaluate all 180 stations instead of 25 control stations.")
    parser.add_argument("--stations", default="", help="Optional comma-separated station IDs.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    args = parser.parse_args()

    with open(EQ_FILE, "r") as f:
        eq_bundle = json.load(f)
    all_eq_stations = eq_bundle.get("stations", {})
    all_meta = {sid: s["meta"] for sid, s in all_eq_stations.items()}

    if args.stations.strip():
        eval_ids = [s.strip().upper() for s in args.stations.split(",") if s.strip().upper() in all_meta]
    elif args.all_stations or not os.path.exists(CONTROL_FILE):
        eval_ids = sorted(all_meta.keys())
    else:
        with open(CONTROL_FILE, "r") as f:
            ctrl_map = json.load(f)
        eval_ids = sorted({str(v).strip().upper() for v in ctrl_map.values() if v and str(v).strip().upper() in all_meta})

    topo, context_ids = build_neighbor_topology(all_meta, eval_ids)
    print(
        f"Hyper MOS Iteration 1: Evaluating {len(eval_ids)} target stations "
        f"(loading {len(context_ids)} total context stations for 3D terrain & regional pooling, 0 API calls)..."
    )

    extracted_store = {}
    extract_tasks = [(sid, all_meta[sid]) for sid in context_ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(extract_station_data_worker, t): t[0] for t in extract_tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="1/3 Extracting v3 Physics & Grids", unit="stn"):
            res = fut.result()
            if res:
                extracted_store[res["sid"]] = res

    eval_ids = [sid for sid in eval_ids if sid in extracted_store]
    station_slots = {sid: {} for sid in eval_ids}
    imp_by_kind = {"min": [], "max": []}

    all_slot_specs = [
        (cyc, period, f"{cyc}_{period['key']}")
        for cyc, periods in CYCLE_PERIODS.items()
        for period in periods
    ]

    pbar_slots = tqdm(all_slot_specs, desc="2/3 Fitting Pooled + Local Hyper Models", unit="slot")
    for cyc, period, slot_key in pbar_slots:
        pbar_slots.set_postfix_str(slot_key)
        kind = period["kind"]
        is_day2 = period["key"].endswith("_2")

        # Prepare spatial + static features for all context stations in this slot
        slot_dfs = {}
        split_indices = {}
        holdout_start_dates = []

        for sid, bundle in extracted_store.items():
            if slot_key not in bundle["periods"]:
                continue
            df_s = attach_mesoscale_features(bundle["periods"][slot_key], sid, bundle["meta"], slot_key, topo[sid], extracted_store)
            sp_idx = int(len(df_s) * 0.75)
            if sid in eval_ids:
                df_s = attach_analog_twin_features(df_s, sp_idx, k_neighbors=25)
                holdout_start_dates.append(df_s.iloc[sp_idx]["verify_date"])
            else:
                df_s["anen_med_res"] = 0.0
                df_s["anen_iqr_res"] = 4.0
            df_s = add_static_pooled_cols(df_s, bundle["meta"], topo[sid]["reg_mean_elev"])
            slot_dfs[sid] = df_s
            split_indices[sid] = sp_idx

        eval_in_slot = [sid for sid in eval_ids if sid in slot_dfs]
        if not eval_in_slot:
            continue

        # Strictly causal global cutoff date so zero holdout weather ever enters the Pooled Regional model
        global_cutoff = min(holdout_start_dates)
        pooled_frames = []
        for sid, df_s in slot_dfs.items():
            sub_tr = df_s[df_s["verify_date"] < global_cutoff]
            if len(sub_tr) >= 100:
                pooled_frames.append(sub_tr)

        reg_preds_by_sid = {}
        neighbor_err_series = {}

        if pooled_frames:
            big_tr = pd.concat(pooled_frames, ignore_index=True)
            X_pool_tr, pool_med = clean_xy(big_tr, POOLED_COLS)
            res_pool_tr = (big_tr["target"].values - big_tr["hrrr_ext_t"].values).astype(np.float64)
            reg_model = LGBMRegressor(
                objective="mae", n_estimators=260, learning_rate=0.04,
                num_leaves=31, max_depth=6, min_child_samples=60,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_lambda=3.0, n_jobs=args.workers, random_state=42, verbose=-1,
            )
            reg_model.fit(X_pool_tr, res_pool_tr)

            for sid, df_s in slot_dfs.items():
                X_s, _ = clean_xy(df_s, POOLED_COLS, pool_med)
                rp = reg_model.predict(X_s)
                reg_preds_by_sid[sid] = rp
                # Lightweight neighbor error series for non-eval context stations
                if sid not in eval_in_slot:
                    dt_int = df_s["verify_date"].values.astype("datetime64[D]").astype(np.int64)
                    err_s = df_s["target"].values.astype(np.float64) - (df_s["hrrr_ext_t"].values.astype(np.float64) + rp)
                    neighbor_err_series[sid] = (dt_int, err_s)
        else:
            for sid, df_s in slot_dfs.items():
                reg_preds_by_sid[sid] = np.zeros(len(df_s), dtype=np.float64)

        fit_tasks = [
            (sid, slot_key, slot_dfs[sid], split_indices[sid], reg_preds_by_sid[sid])
            for sid in eval_in_slot
        ]
        slot_results = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(fit_station_local_models_worker, fit_tasks):
                slot_results[res["sid"]] = res
                imp_by_kind[kind].append(res["lgbm_gain_norm"])
                dt_int = res["verify_dates"].values.astype("datetime64[D]").astype(np.int64)
                neighbor_err_series[res["sid"]] = (dt_int, res["y_all"] - res["pred_h4_all"])

        # Apply R6, H5 (Analog-EWMA), H6 (Hybrid Spatial Neighbor EWMA), and H7 (Online Hedge)
        for sid, res in slot_results.items():
            sp = res["split_idx"]
            v_dates = res["verify_dates"]
            y_all = res["y_all"]

            err_r5 = y_all - res["pred_r5_all"]
            adj_r6 = compute_causal_ewma_std(v_dates, err_r5, lag_days=2, halflife_days=7.0, damp=0.5, prior_k=2.0)

            err_h4 = y_all - res["pred_h4_all"]
            adj_h5_analog = compute_analog_regime_ewma(v_dates, err_h4, res["z_regime_all"])
            adj_h4_time = compute_causal_ewma_std(v_dates, err_h4, lag_days=2, halflife_days=7.0, damp=0.55, prior_k=2.0)
            adj_h6_spatial = compute_spatial_neighbor_ewma(
                v_dates, adj_h5_analog, adj_h4_time, res["pci_all"],
                sid, all_meta[sid], topo[sid], neighbor_err_series,
            )

            hedge_base_all = compute_online_hedge_predictions(v_dates, y_all, res["sub_preds_all"])
            err_hedge = y_all - hedge_base_all
            adj_hedge_analog = compute_analog_regime_ewma(v_dates, err_hedge, res["z_regime_all"])
            adj_hedge_time = compute_causal_ewma_std(v_dates, err_hedge, lag_days=2, halflife_days=7.0, damp=0.55, prior_k=2.0)
            adj_h7 = compute_spatial_neighbor_ewma(
                v_dates, adj_hedge_analog, adj_hedge_time, res["pci_all"],
                sid, all_meta[sid], topo[sid], neighbor_err_series,
            )

            preds_te = {
                "M0_original_ols": res["pred_m0_te"],
                "R5_super_base": res["pred_r5_all"][sp:],
                "R6_super_mos_current": (res["pred_r5_all"] + adj_r6)[sp:],
                "H1_v3_traj_base": res["pred_h1_all"][sp:],
                "H2_spatial_anen_base": res["pred_h2_all"][sp:],
                "H3_diverse_learners_base": res["pred_h3_all"][sp:],
                "H4_global_local_pooled_base": res["pred_h4_all"][sp:],
                "H5_analog_regime_ewma": (res["pred_h4_all"] + adj_h5_analog)[sp:],
                "H6_hybrid_spatial_ewma": (res["pred_h4_all"] + adj_h6_spatial)[sp:],
                "H7_hyper_online_hedge": (hedge_base_all + adj_h7)[sp:],
            }

            station_slots[sid][slot_key] = {
                "kind": kind,
                "is_day2": is_day2,
                "y_te": y_all[sp:],
                "raw_te": res["raw_all"][sp:],
                "cool_te": v_dates.iloc[sp:].dt.month.isin([10, 11, 12, 1, 2, 3]).values,
                "pci_te": res["pci_all"][sp:],
                "preds_te": preds_te,
                "sub_te": {sm: arr[sp:] for sm, arr in res["sub_preds_all"].items()},
            }

    print("3/3 Probing multi-model cloud archives (GFS / ECMWF) & building verification report...")
    mm_probe = probe_multimodel_sources()
    min_report = build_kind_report(station_slots, eval_ids, all_meta, "min", imp_by_kind["min"])
    max_report = build_kind_report(station_slots, eval_ids, all_meta, "max", imp_by_kind["max"])

    for label, rep in (("MIN T (MORNING LOWS)", min_report), ("MAX T (AFTERNOON HIGHS)", max_report)):
        if not rep:
            continue
        print(f"\n=== HYPER MOS ITERATION 1: {label} ({rep['stations_evaluated']} stns | Raw: {rep['raw_hrrr_pooled_mae']:.3f}°) ===")
        print(f"{'Method':28s} | {'MAE':6s} | {'ΔvsR6':6s} | {'Persist':7s} | {'Change':7s} | {'Day1':6s} | {'Day2':6s} | {'P95':5s} | {'WinR6%':6s}")
        print("-" * 102)
        for row in rep["leaderboard"]:
            d1 = f"{row['day1_mae']:5.3f}°" if row["day1_mae"] is not None else "  --  "
            d2 = f"{row['day2_mae']:5.3f}°" if row["day2_mae"] is not None else "  --  "
            print(
                f"{row['method']:28s} | {row['mae']:5.3f}° | {row['delta_vs_R6']:+5.3f}° | "
                f"{row['persist_mae']:6.3f}° | {row['change_mae']:6.3f}° | {d1} | {d2} | "
                f"{row['p95_abs_err']:4.2f}° | {row['win_rate_vs_R6_pct']:5.1f}%"
            )

    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "iteration": "hyper_mos_iter_1",
        "runtime_seconds": round(time.time() - t_start, 1),
        "scope": "all_180_stations" if args.all_stations else "25_curated_control_stations_plus_regional_context",
        "split": "75% chronological train / 25% blind holdout (strictly causal)",
        "multimodel_archive_probe": mm_probe,
        "min_t": min_report,
        "max_t": max_report,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Hyper MOS Iteration 1 report to {RESULTS_FILE} in {out['runtime_seconds']}s.")


if __name__ == "__main__":
    main()
