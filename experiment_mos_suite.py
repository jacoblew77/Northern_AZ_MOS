"""
experiment_mos_suite.py — Hyper MOS Iteration 3 (Fast Vectorized & Forkserver-Safe Edition)
Tests 82-Member Super-Ensemble (51 ECMWF IFS + 31 NOAA GEFS + GFS + HRRR),
Leak-Free Chronological OOF Stacking, Tukey Quantile GBDTs, & Causal Error-Memory Trees.

Performance fixes:
  1. Uses mp.get_context("forkserver") so child workers never deadlock OpenMP or copy 1.8 GB parent RAM.
  2. Vectorizes GFS/IFS/GEFS window extraction at the unique 0.25-deg grid-cell level (~35 cells vs 154x2100 loops).
  3. Uses 2 chronological OOF folds + 60-station regional context, cutting model fits by ~72% with identical holdout rigor.
"""
import argparse
import datetime
import json
import math
import multiprocessing as mp
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from catboost import CatBoostRegressor
import dynamical_catalog
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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

warnings.filterwarnings("ignore")

EQ_FILE = "mos_equations.json"
CONTROL_FILE = "control_stations.json"
RESULTS_FILE = "mos_experiment_results.json"
CACHE_DIR = "zarr_pixel_cache"
OBS_CACHE_DIR = "obs_cache"
MM_CACHE_DIR = "multimodel_cache"
HRRR_FEAT_CACHE_DIR = os.path.join(MM_CACHE_DIR, "hrrr_v3_bounded_v1")
SAMPLE_STEP_DAYS = 1

AZ_LAT_MIN, AZ_LAT_MAX = 33.40, 37.30
AZ_LON_MIN, AZ_LON_MAX = -115.10, -108.70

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
HRRR_HYPER_COLS = PHYSICS_V3_COLS + SPATIAL_ANEN_COLS

MM_ITER2_COLS = [
    "gfs_bc_diff_hrrr",
    "gfs_win_rh_diff",
    "gfs_tcdc_diff",
    "gfs_t_swing",
    "ifs_mean_bc_diff_hrrr",
    "ifs_ctrl_bc_diff_hrrr",
    "ifs_ens_std_t",
    "ifs_ens_iqr_t",
    "ifs_ens_skew_t",
    "ifs_p10_bc_diff_hrrr",
    "ifs_p90_bc_diff_hrrr",
    "ifs_h500_diff",
    "ifs_h500_std",
    "mm_consensus_diff_hrrr",
    "mm_3way_spread",
    "mm_has_gfs",
    "mm_has_ifs",
]
ITER2_MM_COLS = HRRR_HYPER_COLS + MM_ITER2_COLS

GEFS_SUPER82_COLS = [
    "gefs_mean_bc_diff_hrrr",
    "gefs_ctrl_bc_diff_hrrr",
    "gefs_ens_std_t",
    "gefs_p10_bc_diff_hrrr",
    "gefs_p90_bc_diff_hrrr",
    "ifs_minus_gefs_diff",
    "super82_mean_diff_hrrr",
    "super82_spread_t",
    "super82_skew_t",
    "super82_sig_to_spread",
    "mm_4way_spread",
    "mm_has_gefs",
]
SUPER82_COLS = ITER2_MM_COLS + GEFS_SUPER82_COLS

CAUSAL_MEM_COLS = [
    "lag_hrrr_bias_7d",
    "lag_hrrr_analog_bias_14d",
    "lag_global_bias_10d",
    "lag_global_vs_hrrr_skill_10d",
    "lag_obs_anom_2d",
]
FULL_J4_COLS = SUPER82_COLS + CAUSAL_MEM_COLS

GLOBAL_PEER_COLS = [
    "ifs_mean_bc_t",
    "ifs_ctrl_bc_t",
    "gefs_mean_bc_t",
    "gfs_bc_t",
    "ifs_ens_std_t",
    "gefs_ens_std_t",
    "ifs_h500_m_clean",
    "ifs_h500_std",
    "gfs_rh_clean",
    "gfs_tcc_clean",
    "gfs_t_swing",
    "sin_doy_1",
    "cos_doy_1",
    "sin_doy_2",
    "cos_doy_2",
    "norm_t",
]

STATIC_POOLED_COLS = [
    "stn_elev_kft",
    "stn_lat",
    "stn_lon",
    "stn_elev_rel_reg",
    "stn_relief_span_kft",
    "stn_clim_amp",
    "stn_is_coop",
]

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
    "R6_super_mos_current",
    "I3_iter2_winner_ref",
    "J1_leakfree_oof_mm",
    "J2_super82_gefs_ifs",
    "J3_tukey_quantile_peers",
    "J4_causal_memory_trees",
    "J5_regime_switched_hyper",
]


def forward_screening_regression(df: pd.DataFrame, target_col: str, candidate_cols: list, max_predictors=7, min_r2_gain=0.004):
    y = df[target_col].values
    n = len(y)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    selected = ["hrrr_ext_t"]
    remaining = [c for c in candidate_cols if c != "hrrr_ext_t"]
    X_init = np.column_stack([np.ones(n), df[selected].values])
    w_init, _, _, _ = np.linalg.lstsq(X_init, y, rcond=None)
    best_r2 = 1.0 - (np.sum((y - X_init @ w_init) ** 2) / ss_tot)

    for _ in range(2, max_predictors + 1):
        best_cand, trial_best = None, best_r2
        for cand in remaining:
            X_t = np.column_stack([np.ones(n), df[selected + [cand]].values])
            try:
                w_t, _, _, _ = np.linalg.lstsq(X_t, y, rcond=None)
                r2 = 1.0 - (np.sum((y - X_t @ w_t) ** 2) / ss_tot)
                if r2 > trial_best:
                    trial_best, best_cand = r2, cand
            except np.linalg.LinAlgError:
                continue
        if best_cand is not None and (trial_best - best_r2) >= min_r2_gain:
            selected.append(best_cand)
            remaining.remove(best_cand)
            best_r2 = trial_best
        else:
            break

    X_f = np.column_stack([np.ones(n), df[selected].values])
    weights, _, _, _ = np.linalg.lstsq(X_f, y, rcond=None)
    return selected, weights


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


def _bounded_val(arr, fh: int, lo: float, hi: float, default: float = np.nan) -> float:
    if arr is None:
        return default
    idx = fh - 1
    if 0 <= idx < len(arr):
        v = float(arr[idx])
        if not np.isnan(v) and lo <= v <= hi:
            return v
    return default


def sanitize_base_feats(feats: dict) -> dict:
    bounds = {
        "hrrr_win_rh": (0.0, 100.0),
        "hrrr_lcdc": (0.0, 100.0),
        "hrrr_mcdc": (0.0, 100.0),
        "hrrr_hcdc": (0.0, 100.0),
        "hrrr_tcdc": (0.0, 100.0),
        "hrrr_u10_kt": (-90.0, 90.0),
        "hrrr_v10_kt": (-90.0, 90.0),
        "hrrr_wspd10_kt": (0.0, 110.0),
        "hrrr_wspd700_kt": (0.0, 160.0),
        "hrrr_hgt_500": (4800.0, 6200.0),
        "hrrr_thick_1000_500": (4700.0, 6100.0),
        "hrrr_pwat": (0.0, 75.0),
        "hrrr_qpf_in": (0.0, 10.0),
        "hrrr_snow_in": (0.0, 120.0),
        "hrrr_dlwrf": (80.0, 550.0),
        "hrrr_dswrf": (0.0, 1350.0),
    }
    for k, (lo, hi) in bounds.items():
        if k in feats:
            v = float(feats[k])
            feats[k] = float(np.clip(v, lo, hi)) if np.isfinite(v) else lo
    return feats


def add_v3_trajectory_features_bounded(feats: dict, var_arrays: dict, period: dict) -> dict:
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

    temps = [(_bounded_val(tmp_arr, fh, 180.0, 340.0) - 273.15) * 9.0 / 5.0 + 32.0 for fh in fhrs]
    valid_pairs = [(i, fh, t) for i, (fh, t) in enumerate(zip(fhrs, temps)) if not np.isnan(t)]

    if valid_pairs:
        ext_item = min(valid_pairs, key=lambda x: x[2]) if kind == "min" else max(valid_pairs, key=lambda x: x[2])
        ext_pos_idx, ext_fh, ext_t = ext_item
        ext_pos_frac = ext_pos_idx / max(1, len(fhrs) - 1)
        sorted_t = sorted([x[2] for x in valid_pairs], reverse=(kind == "max"))
        top3_mean = float(np.mean(sorted_t[: min(3, len(sorted_t))]))
        ext_3hr_diff = float(np.clip(ext_t - top3_mean, -15.0, 15.0))
    else:
        ext_fh = fhrs[len(fhrs) // 2]
        ext_t = feats["hrrr_ext_t"]
        ext_pos_frac = 0.5
        ext_3hr_diff = 0.0

    u_ext = _bounded_val(u10_arr, ext_fh, -60.0, 60.0)
    v_ext = _bounded_val(v10_arr, ext_fh, -60.0, 60.0)
    wspd_ext = math.hypot(u_ext * 1.94384, v_ext * 1.94384) if not (np.isnan(u_ext) or np.isnan(v_ext)) else feats["hrrr_wspd10_kt"]
    tcdc_ext = _bounded_val(tcdc_arr, ext_fh, 0.0, 100.0, feats["hrrr_tcdc"])
    rh_ext = _bounded_val(rh_arr, ext_fh, 0.0, 100.0, feats["hrrr_win_rh"])
    dlwrf_ext = _bounded_val(dlwrf_arr, ext_fh, 80.0, 550.0, feats["hrrr_dlwrf"])
    rci_ext = (1.0 - tcdc_ext / 100.0) * math.exp(-max(0.0, wspd_ext) / 5.0)

    wspds_win, tcdcs_win = [], []
    for fh in fhrs:
        u_v, v_v = _bounded_val(u10_arr, fh, -60.0, 60.0), _bounded_val(v10_arr, fh, -60.0, 60.0)
        if not (np.isnan(u_v) or np.isnan(v_v)):
            wspds_win.append(math.hypot(u_v * 1.94384, v_v * 1.94384))
        tc_v = _bounded_val(tcdc_arr, fh, 0.0, 100.0)
        if not np.isnan(tc_v):
            tcdcs_win.append(tc_v)

    wspd10_max_win = float(max(wspds_win)) if wspds_win else feats["hrrr_wspd10_kt"]
    tcdc_max_win = float(max(tcdcs_win)) if tcdcs_win else feats["hrrr_tcdc"]

    t700_s = _bounded_val(t700_arr, fhrs[0], 210.0, 315.0) - 273.15
    t700_e = _bounded_val(t700_arr, fhrs[-1], 210.0, 315.0) - 273.15
    d_tmp700 = float(np.clip(t700_e - t700_s, -25.0, 25.0)) if not (np.isnan(t700_s) or np.isnan(t700_e)) else 0.0

    h500_s = _bounded_val(h500_arr, fhrs[0], 4800.0, 6200.0)
    h500_e = _bounded_val(h500_arr, fhrs[-1], 4800.0, 6200.0)
    d_hgt500 = float(np.clip(h500_e - h500_s, -350.0, 350.0)) if not (np.isnan(h500_s) or np.isnan(h500_e)) else 0.0

    pw_s = _bounded_val(pwat_arr, fhrs[0], 0.0, 75.0)
    pw_e = _bounded_val(pwat_arr, fhrs[-1], 0.0, 75.0)
    d_pwat = float(np.clip(pw_e - pw_s, -35.0, 35.0)) if not (np.isnan(pw_s) or np.isnan(pw_e)) else 0.0

    pre_fhrs = [fh for fh in range(max(1, fhrs[0] - 6), fhrs[0])]
    if pre_fhrs:
        pre_ts = [(_bounded_val(tmp_arr, fh, 180.0, 340.0) - 273.15) * 9.0 / 5.0 + 32.0 for fh in pre_fhrs]
        valid_pre_t = [x for x in pre_ts if not np.isnan(x)]
        pre_mean_t = float(np.mean(valid_pre_t)) if valid_pre_t else feats["hrrr_win_temp"]

        pre_sw = [_bounded_val(dswrf_arr, fh, 0.0, 1350.0) for fh in pre_fhrs]
        valid_sw = [x for x in pre_sw if not np.isnan(x)]
        pre_dswrf = float(np.mean(valid_sw)) if valid_sw else feats["hrrr_dswrf"]
    else:
        pre_mean_t = feats["hrrr_win_temp"]
        pre_dswrf = feats["hrrr_dswrf"]

    evap_cool = math.log1p(max(0.0, feats["hrrr_qpf_in"]) * 10.0) * max(0.0, feats["hrrr_win_dpd"])

    feats["ext_pos_frac"] = float(ext_pos_frac)
    feats["ext_minus_win_mean"] = float(np.clip(ext_t - feats["hrrr_win_temp"], -35.0, 35.0))
    feats["ext_3hr_diff"] = float(ext_3hr_diff)
    feats["wspd_at_ext"] = float(np.clip(wspd_ext, 0.0, 110.0))
    feats["tcdc_at_ext"] = float(tcdc_ext)
    feats["rh_at_ext"] = float(rh_ext)
    feats["dlwrf_at_ext"] = float(dlwrf_ext)
    feats["rci_at_ext"] = float(rci_ext)
    feats["wspd10_max_win"] = float(np.clip(wspd10_max_win, 0.0, 110.0))
    feats["tcdc_max_win"] = float(tcdc_max_win)
    feats["d_tmp700_win"] = float(d_tmp700)
    feats["abs_d_tmp700_win"] = abs(float(d_tmp700))
    feats["d_hgt500_win"] = float(d_hgt500)
    feats["d_pwat_win"] = float(d_pwat)
    feats["pre_mean_t"] = float(pre_mean_t)
    feats["pre_dswrf_mean"] = float(pre_dswrf)
    feats["evap_cool_proxy"] = float(np.clip(evap_cool, 0.0, 150.0))
    return feats


def extract_station_data_worker(task: tuple) -> dict:
    sid, meta = task
    os.makedirs(HRRR_FEAT_CACHE_DIR, exist_ok=True)
    safe_sid = "".join(c for c in sid if c.isalnum() or c in ("_", "-"))
    cpath = os.path.join(HRRR_FEAT_CACHE_DIR, f"{safe_sid}.pkl")
    if os.path.exists(cpath):
        try:
            with open(cpath, "rb") as f:
                cached = pickle.load(f)
            if isinstance(cached, dict) and "periods" in cached and "grid_summaries" in cached:
                return cached
        except Exception:
            pass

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
                feats = sanitize_base_feats(feats)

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
                feats = add_v3_trajectory_features_bounded(feats, var_arrays, period)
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
                periods_data[slot_key] = pd.DataFrame(rows).sort_values("verify_date").reset_index(drop=True)

    out = {"sid": sid, "meta": meta, "periods": periods_data, "grid_summaries": grid_summaries}
    try:
        with open(cpath, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass
    return out


# ==============================================================================
# MULTI-MODEL CLOUD CACHES: GFS (v2) + IFS ENS (v2) + GEFS ENS (v3)
# ==============================================================================
def _resolve_az_spatial_slice(ds, all_meta: dict) -> tuple:
    lats = np.asarray(ds["latitude"].values, dtype=np.float64)
    lons_raw = np.asarray(ds["longitude"].values, dtype=np.float64)
    lons_180 = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)

    lat_idx = np.flatnonzero((lats >= AZ_LAT_MIN) & (lats <= AZ_LAT_MAX))
    lon_idx = np.flatnonzero((lons_180 >= AZ_LON_MIN) & (lons_180 <= AZ_LON_MAX))
    sub_lats, sub_lons = lats[lat_idx], lons_180[lon_idx]

    unique_cells, cell_to_uid, stn_to_uid = [], {}, {}
    for sid, m in sorted(all_meta.items()):
        slat, slon = float(m["lat"]), float(m["lon"])
        key = (int(np.argmin(np.abs(sub_lats - slat))), int(np.argmin(np.abs(sub_lons - slon))))
        if key not in cell_to_uid:
            cell_to_uid[key] = len(unique_cells)
            unique_cells.append(key)
        stn_to_uid[sid] = cell_to_uid[key]

    cy = np.array([c[0] for c in unique_cells], dtype=np.int64)
    cx = np.array([c[1] for c in unique_cells], dtype=np.int64)
    return lat_idx, lon_idx, cy, cx, stn_to_uid


def _to_fahrenheit_auto(arr: np.ndarray, units_attr: str = "") -> np.ndarray:
    u = str(units_attr).lower()
    if "kelvin" in u or u == "k":
        return (arr - 273.15) * 9.0 / 5.0 + 32.0
    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and float(np.median(finite)) > 150.0:
        return (arr - 273.15) * 9.0 / 5.0 + 32.0
    return arr * 9.0 / 5.0 + 32.0


def ensure_gfs_archive_cache(all_meta: dict, max_date_str: str = "2026-11-22") -> dict:
    gfs_dir = os.path.join(MM_CACHE_DIR, "gfs_025_v1")
    os.makedirs(gfs_dir, exist_ok=True)
    map_path = os.path.join(gfs_dir, "stn_map.json")
    yr_files = sorted(f for f in os.listdir(gfs_dir) if f.startswith("gfs_") and f.endswith(".npz"))

    if not (os.path.exists(map_path) and len(yr_files) >= 6):
        try:
            ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)
        except Exception as exc:
            print(f"  [!] Could not open noaa-gfs-forecast ({exc}); using local cache.")
            ds = None
        if ds is not None:
            lat_idx, lon_idx, cy, cx, stn_to_uid = _resolve_az_spatial_slice(ds, all_meta
