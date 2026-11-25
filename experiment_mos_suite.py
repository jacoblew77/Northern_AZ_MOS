"""
experiment_mos_suite.py — Hyper MOS Iteration 3: 82-Member Super-Ensemble (ECMWF IFS + NOAA GEFS + GFS + HRRR),
Leak-Free Chronological OOF Stacking, Tukey Quantile GBDTs, & Causal Error-Memory Trees

- Restores Iteration 2's 534 MB multimodel_cache (GFS + IFS ENS + HRRR v3) in ~5s.
- Adds 31-Member NOAA GEFS 0.25° (2020-2026) in ~2.5 min (saved into cache v3).
- Fixes Iteration 2's in-sample regional OOF weight bias & cuts fitting runtime in half.
- Zero Synoptic/IEM API calls. Outputs mos_experiment_results.json.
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
# MULTI-MODEL CLOUD CACHES: GFS (v2 cached) + IFS ENS (v2 cached) + GEFS ENS (new)
# ==============================================================================
def _resolve_az_spatial_slice(ds, all_meta: dict) -> tuple:
    lats = np.asarray(ds["latitude"].values, dtype=np.float64)
    lons_raw = np.asarray(ds["longitude"].values, dtype=np.float64)
    lons_180 = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)

    lat_idx = np.flatnonzero((lats >= AZ_LAT_MIN) & (lats <= AZ_LAT_MAX))
    lon_idx = np.flatnonzero((lons_180 >= AZ_LON_MIN) & (lons_180 <= AZ_LON_MAX))

    sub_lats = lats[lat_idx]
    sub_lons = lons_180[lon_idx]

    unique_cells = []
    cell_to_uid = {}
    stn_to_uid = {}
    for sid, m in sorted(all_meta.items()):
        slat, slon = float(m["lat"]), float(m["lon"])
        iy = int(np.argmin(np.abs(sub_lats - slat)))
        ix = int(np.argmin(np.abs(sub_lons - slon)))
        key = (iy, ix)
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
    """Loads cached GFS 0.25° years immediately if already on disk, fetching only missing years."""
    gfs_dir = os.path.join(MM_CACHE_DIR, "gfs_025_v1")
    os.makedirs(gfs_dir, exist_ok=True)
    map_path = os.path.join(gfs_dir, "stn_map.json")
    yr_files = sorted(f for f in os.listdir(gfs_dir) if f.startswith("gfs_") and f.endswith(".npz"))

    # Fast-path: if all 6 years (2021..2026) are already cached from Iteration 2, skip opening remote Zarr
    need_remote = not (os.path.exists(map_path) and len(yr_files) >= 6)

    if need_remote:
        try:
            ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)
        except Exception as exc:
            print(f"  [!] Could not open noaa-gfs-forecast ({exc}); using local cache.")
            ds = None

        if ds is not None:
            lat_idx, lon_idx, cy, cx, stn_to_uid = _resolve_az_spatial_slice(ds, all_meta)
            with open(map_path, "w") as f:
                json.dump(stn_to_uid, f)

            lead_hrs_all = np.round(pd.to_timedelta(ds["lead_time"].values).total_seconds() / 3600.0).astype(int)
            lead_sel = np.flatnonzero((lead_hrs_all >= 0) & (lead_hrs_all <= 42))
            sel_lead_hrs = lead_hrs_all[lead_sel]

            init_pd = pd.to_datetime(ds["init_time"].values)
            init_pd = init_pd[init_pd <= pd.Timestamp(max_date_str + "T23:59:59")]

            cand_vars = {"t2m": "temperature_2m", "rh2m": "relative_humidity_2m", "tcc": "total_cloud_cover_atmosphere"}
            avail_vars = {short: v for short, v in cand_vars.items() if v in ds.data_vars}
            t_units = ds[avail_vars["t2m"]].attrs.get("units", "") if "t2m" in avail_vars else "degree_Celsius"

            years = sorted(set(init_pd.year))
            cur_year = datetime.date.today().year
            for yr in years:
                yr_file = os.path.join(gfs_dir, f"gfs_{yr}.npz")
                yr_mask = np.flatnonzero(init_pd.year == yr)
                if len(yr_mask) == 0:
                    continue
                if os.path.exists(yr_file):
                    try:
                        existing = np.load(yr_file)
                        if yr < cur_year or len(existing["init_ns"]) >= len(yr_mask) - 12:
                            continue
                    except Exception:
                        pass

                print(f"  [GFS Cache] Fetching Northern AZ GFS 0.25° year {yr} ({len(yr_mask)} runs)...")
                yr_arrays = {short: np.full((len(yr_mask), len(cy), len(lead_sel)), np.nan, dtype=np.float16) for short in avail_vars}
                batch_sz = 160
                for b0 in tqdm(range(0, len(yr_mask), batch_sz), desc=f"GFS {yr}", leave=False):
                    b_idx = yr_mask[b0 : b0 + batch_sz]
                    sl_init = slice(int(b_idx[0]), int(b_idx[-1]) + 1)
                    sl_lat = slice(int(lat_idx[0]), int(lat_idx[-1]) + 1)
                    sl_lon = slice(int(lon_idx[0]), int(lon_idx[-1]) + 1)
                    sl_lead = slice(int(lead_sel[0]), int(lead_sel[-1]) + 1)
                    for short, vname in avail_vars.items():
                        block = ds[vname].isel(init_time=sl_init, lead_time=sl_lead, latitude=sl_lat, longitude=sl_lon).to_numpy()
                        pts = block[:, :, cy, cx].transpose(0, 2, 1).astype(np.float32)
                        if short == "t2m":
                            pts = _to_fahrenheit_auto(pts, t_units)
                        elif short in ("rh2m", "tcc"):
                            pts = np.where((pts < -0.5) | (pts > 105.0), np.nan, np.clip(pts, 0.0, 100.0))
                        yr_arrays[short][b0 : b0 + len(b_idx)] = pts.astype(np.float16)

                np.savez_compressed(yr_file, init_ns=init_pd[yr_mask].values.astype("datetime64[ns]").astype(np.int64), lead_hrs=sel_lead_hrs.astype(np.int16), **yr_arrays)

    yr_files = sorted(f for f in os.listdir(gfs_dir) if f.startswith("gfs_") and f.endswith(".npz"))
    if not os.path.exists(map_path) or not yr_files:
        return {"available": False, "runs_cached": 0, "vars": []}

    with open(map_path, "r") as f:
        stn_to_uid = json.load(f)
    init_list, arrays_by_k, lead_hrs = [], {}, None
    for fn in yr_files:
        z = np.load(os.path.join(gfs_dir, fn))
        init_list.append(z["init_ns"])
        if lead_hrs is None:
            lead_hrs = z["lead_hrs"].astype(int)
        for k in z.files:
            if k not in ("init_ns", "lead_hrs"):
                arrays_by_k.setdefault(k, []).append(z[k])

    all_init_ns = np.concatenate(init_list)
    init_dts = pd.to_datetime(all_init_ns).to_pydatetime()
    run_to_idx = {datetime.datetime(d.year, d.month, d.day, d.hour): i for i, d in enumerate(init_dts)}
    cat_arrays = {k: np.concatenate(v_list, axis=0) for k, v_list in arrays_by_k.items()}

    return {
        "available": True,
        "runs_cached": len(all_init_ns),
        "vars": sorted(cat_arrays.keys()),
        "stn_to_uid": stn_to_uid,
        "run_to_idx": run_to_idx,
        "lead_to_pos": {int(h): idx for idx, h in enumerate(lead_hrs)},
        "arrays": cat_arrays,
    }


def ensure_ifs_ens_archive_cache(all_meta: dict, max_date_str: str = "2026-11-22") -> dict:
    """Loads cached 51-Member ECMWF IFS ENS years immediately if already on disk."""
    ifs_dir = os.path.join(MM_CACHE_DIR, "ifs_ens_025_v1")
    os.makedirs(ifs_dir, exist_ok=True)
    map_path = os.path.join(ifs_dir, "stn_map.json")
    yr_files = sorted(f for f in os.listdir(ifs_dir) if f.startswith("ifs_ens_") and f.endswith(".npz"))

    need_remote = not (os.path.exists(map_path) and len(yr_files) >= 7)

    if need_remote:
        try:
            ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree", chunks=None)
        except Exception as exc:
            print(f"  [!] Could not open ecmwf-ifs-ens ({exc}); using local cache.")
            ds = None

        if ds is not None:
            lat_idx, lon_idx, cy, cx, stn_to_uid = _resolve_az_spatial_slice(ds, all_meta)
            with open(map_path, "w") as f:
                json.dump(stn_to_uid, f)

            lead_hrs_all = np.round(pd.to_timedelta(ds["lead_time"].values).total_seconds() / 3600.0).astype(int)
            lead_sel = np.flatnonzero((lead_hrs_all >= 0) & (lead_hrs_all <= 72))
            sel_lead_hrs = lead_hrs_all[lead_sel]

            init_pd_full = pd.to_datetime(ds["init_time"].values)
            valid_init_mask = np.flatnonzero(
                (init_pd_full >= pd.Timestamp("2020-12-01"))
                & (init_pd_full <= pd.Timestamp(max_date_str + "T23:59:59"))
            )
            has_h500 = "geopotential_height_500hpa" in ds.data_vars
            t_units = ds["temperature_2m"].attrs.get("units", "degree_Celsius")

            years = sorted(set(init_pd_full[valid_init_mask].year))
            cur_year = datetime.date.today().year
            for yr in years:
                yr_file = os.path.join(ifs_dir, f"ifs_ens_{yr}.npz")
                yr_global_idx = valid_init_mask[init_pd_full[valid_init_mask].year == yr]
                if len(yr_global_idx) == 0:
                    continue
                if os.path.exists(yr_file):
                    try:
                        existing = np.load(yr_file)
                        if yr < cur_year or len(existing["init_ns"]) >= len(yr_global_idx) - 4:
                            continue
                    except Exception:
                        pass

                print(f"  [ECMWF IFS ENS Cache] Fetching 51-member IFS 0.25° year {yr} ({len(yr_global_idx)} runs)...")
                t_stats = np.full((len(yr_global_idx), len(cy), len(lead_sel), 6), np.nan, dtype=np.float16)
                h500_stats = np.full((len(yr_global_idx), len(cy), len(lead_sel), 2), np.nan, dtype=np.float16)

                batch_sz = 45
                sl_lat = slice(int(lat_idx[0]), int(lat_idx[-1]) + 1)
                sl_lon = slice(int(lon_idx[0]), int(lon_idx[-1]) + 1)
                sl_lead = slice(int(lead_sel[0]), int(lead_sel[-1]) + 1)

                for b0 in tqdm(range(0, len(yr_global_idx), batch_sz), desc=f"IFS ENS {yr}", leave=False):
                    b_idx = yr_global_idx[b0 : b0 + batch_sz]
                    sl_init = slice(int(b_idx[0]), int(b_idx[-1]) + 1)
                    da_t = ds["temperature_2m"].isel(init_time=sl_init, lead_time=sl_lead, latitude=sl_lat, longitude=sl_lon)
                    arr_t = da_t.transpose("init_time", "lead_time", "ensemble_member", "latitude", "longitude").to_numpy()
                    pts_t = np.transpose(_to_fahrenheit_auto(arr_t[:, :, :, cy, cx].astype(np.float32), t_units), (0, 3, 1, 2))
                    q10, q50, q90 = np.nanpercentile(pts_t, [10, 50, 90], axis=-1)
                    t_stats[b0 : b0 + len(b_idx)] = np.stack([np.nanmean(pts_t, axis=-1), pts_t[:, :, :, 0], np.nanstd(pts_t, axis=-1), q10, q50, q90], axis=-1).astype(np.float16)

                    if has_h500:
                        da_h = ds["geopotential_height_500hpa"].isel(init_time=sl_init, lead_time=sl_lead, latitude=sl_lat, longitude=sl_lon)
                        arr_h = da_h.transpose("init_time", "lead_time", "ensemble_member", "latitude", "longitude").to_numpy()
                        pts_h = arr_h[:, :, :, cy, cx].astype(np.float32)
                        pts_h = np.transpose(np.where((pts_h < 4500.0) | (pts_h > 6300.0), np.nan, pts_h), (0, 3, 1, 2))
                        h500_stats[b0 : b0 + len(b_idx)] = np.stack([np.nanmean(pts_h, axis=-1), np.nanstd(pts_h, axis=-1)], axis=-1).astype(np.float16)

                np.savez_compressed(yr_file, init_ns=init_pd_full[yr_global_idx].values.astype("datetime64[ns]").astype(np.int64), lead_hrs=sel_lead_hrs.astype(np.int16), t_stats=t_stats, h500_stats=h500_stats)

    yr_files = sorted(f for f in os.listdir(ifs_dir) if f.startswith("ifs_ens_") and f.endswith(".npz"))
    if not os.path.exists(map_path) or not yr_files:
        return {"available": False, "runs_cached": 0, "vars": []}

    with open(map_path, "r") as f:
        stn_to_uid = json.load(f)
    init_list, t_list, h_list, lead_hrs = [], [], [], None
    for fn in yr_files:
        z = np.load(os.path.join(ifs_dir, fn))
        init_list.append(z["init_ns"])
        t_list.append(z["t_stats"])
        h_list.append(z["h500_stats"])
        if lead_hrs is None:
            lead_hrs = z["lead_hrs"].astype(int)

    all_init_ns = np.concatenate(init_list)
    init_dts = pd.to_datetime(all_init_ns).to_pydatetime()
    run_to_idx = {datetime.datetime(d.year, d.month, d.day, d.hour): i for i, d in enumerate(init_dts)}
    return {
        "available": True,
        "runs_cached": len(all_init_ns),
        "vars": ["t_stats(mean,ctrl,std,p10,p50,p90)", "h500_stats(mean,std)"],
        "stn_to_uid": stn_to_uid,
        "run_to_idx": run_to_idx,
        "lead_to_pos": {int(h): idx for idx, h in enumerate(lead_hrs)},
        "t_stats": np.concatenate(t_list, axis=0),
        "h500_stats": np.concatenate(h_list, axis=0),
    }


def ensure_gefs_ens_archive_cache(all_meta: dict, max_date_str: str = "2026-11-22") -> dict:
    """Incrementally caches 31-Member NOAA GEFS 0.25° (2020-12-01..present, tiny 2.1 MiB chunks) in ~2.5 min."""
    gefs_dir = os.path.join(MM_CACHE_DIR, "gefs_ens_025_v1")
    os.makedirs(gefs_dir, exist_ok=True)
    map_path = os.path.join(gefs_dir, "stn_map.json")
    yr_files = sorted(f for f in os.listdir(gefs_dir) if f.startswith("gefs_ens_") and f.endswith(".npz"))

    need_remote = not (os.path.exists(map_path) and len(yr_files) >= 7)

    if need_remote:
        try:
            ds = dynamical_catalog.open("noaa-gefs-forecast-35-day", chunks=None)
        except Exception as exc:
            print(f"  [!] Could not open noaa-gefs-forecast-35-day ({exc}); using local cache.")
            ds = None

        if ds is not None and "temperature_2m" in ds.data_vars:
            lat_idx, lon_idx, cy, cx, stn_to_uid = _resolve_az_spatial_slice(ds, all_meta)
            with open(map_path, "w") as f:
                json.dump(stn_to_uid, f)

            lead_hrs_all = np.round(pd.to_timedelta(ds["lead_time"].values).total_seconds() / 3600.0).astype(int)
            lead_sel = np.flatnonzero((lead_hrs_all >= 0) & (lead_hrs_all <= 72))
            sel_lead_hrs = lead_hrs_all[lead_sel]

            init_pd_full = pd.to_datetime(ds["init_time"].values)
            valid_init_mask = np.flatnonzero(
                (init_pd_full >= pd.Timestamp("2020-12-01"))
                & (init_pd_full <= pd.Timestamp(max_date_str + "T23:59:59"))
            )
            t_units = ds["temperature_2m"].attrs.get("units", "degree_Celsius")

            years = sorted(set(init_pd_full[valid_init_mask].year))
            cur_year = datetime.date.today().year
            for yr in years:
                yr_file = os.path.join(gefs_dir, f"gefs_ens_{yr}.npz")
                yr_global_idx = valid_init_mask[init_pd_full[valid_init_mask].year == yr]
                if len(yr_global_idx) == 0:
                    continue
                if os.path.exists(yr_file):
                    try:
                        existing = np.load(yr_file)
                        if yr < cur_year or len(existing["init_ns"]) >= len(yr_global_idx) - 4:
                            continue
                    except Exception:
                        pass

                print(f"  [NOAA GEFS ENS Cache] Fetching 31-member GEFS 0.25° year {yr} ({len(yr_global_idx)} daily 00Z runs)...")
                t_stats = np.full((len(yr_global_idx), len(cy), len(lead_sel), 6), np.nan, dtype=np.float16)

                batch_sz = 90
                sl_lat = slice(int(lat_idx[0]), int(lat_idx[-1]) + 1)
                sl_lon = slice(int(lon_idx[0]), int(lon_idx[-1]) + 1)
                sl_lead = slice(int(lead_sel[0]), int(lead_sel[-1]) + 1)

                for b0 in tqdm(range(0, len(yr_global_idx), batch_sz), desc=f"GEFS ENS {yr}", leave=False):
                    b_idx = yr_global_idx[b0 : b0 + batch_sz]
                    sl_init = slice(int(b_idx[0]), int(b_idx[-1]) + 1)
                    da_t = ds["temperature_2m"].isel(init_time=sl_init, lead_time=sl_lead, latitude=sl_lat, longitude=sl_lon)
                    arr_t = da_t.transpose("init_time", "lead_time", "ensemble_member", "latitude", "longitude").to_numpy()
                    pts_t = np.transpose(_to_fahrenheit_auto(arr_t[:, :, :, cy, cx].astype(np.float32), t_units), (0, 3, 1, 2))
                    q10, q50, q90 = np.nanpercentile(pts_t, [10, 50, 90], axis=-1)
                    t_stats[b0 : b0 + len(b_idx)] = np.stack([np.nanmean(pts_t, axis=-1), pts_t[:, :, :, 0], np.nanstd(pts_t, axis=-1), q10, q50, q90], axis=-1).astype(np.float16)

                np.savez_compressed(yr_file, init_ns=init_pd_full[yr_global_idx].values.astype("datetime64[ns]").astype(np.int64), lead_hrs=sel_lead_hrs.astype(np.int16), t_stats=t_stats)

    yr_files = sorted(f for f in os.listdir(gefs_dir) if f.startswith("gefs_ens_") and f.endswith(".npz"))
    if not os.path.exists(map_path) or not yr_files:
        return {"available": False, "runs_cached": 0, "vars": []}

    with open(map_path, "r") as f:
        stn_to_uid = json.load(f)
    init_list, t_list, lead_hrs = [], [], None
    for fn in yr_files:
        z = np.load(os.path.join(gefs_dir, fn))
        init_list.append(z["init_ns"])
        t_list.append(z["t_stats"])
        if lead_hrs is None:
            lead_hrs = z["lead_hrs"].astype(int)

    all_init_ns = np.concatenate(init_list)
    init_dts = pd.to_datetime(all_init_ns).to_pydatetime()
    run_to_idx = {datetime.datetime(d.year, d.month, d.day, d.hour): i for i, d in enumerate(init_dts)}
    return {
        "available": True,
        "runs_cached": len(all_init_ns),
        "vars": ["t_stats(mean,ctrl,std,p10,p50,p90)"],
        "stn_to_uid": stn_to_uid,
        "run_to_idx": run_to_idx,
        "lead_to_pos": {int(h): idx for idx, h in enumerate(lead_hrs)},
        "t_stats": np.concatenate(t_list, axis=0),
    }


# ==============================================================================
# 82-MEMBER SUPER-ENSEMBLE & CAUSAL ERROR-MEMORY FEATURE ENGINEERING
# ==============================================================================
def _fit_eval_harmonic_bias(doy_all: np.ndarray, raw_diff_all: np.ndarray, valid_mask: np.ndarray, split_idx: int) -> np.ndarray:
    tr_ok = valid_mask.copy()
    tr_ok[split_idx:] = False
    if np.sum(tr_ok) < 60:
        med = float(np.nanmedian(raw_diff_all[tr_ok])) if np.any(tr_ok) else 0.0
        return np.full(len(doy_all), med, dtype=np.float64)

    ang = 2.0 * math.pi * doy_all / 365.25
    X = np.column_stack([np.ones(len(doy_all)), np.sin(ang), np.cos(ang)])
    w, _, _, _ = np.linalg.lstsq(X[tr_ok], raw_diff_all[tr_ok], rcond=None)
    return X @ w


def attach_multimodel_super82_features(
    df_p: pd.DataFrame,
    sid: str,
    period: dict,
    split_idx: int,
    gfs_cache: dict,
    ifs_cache: dict,
    gefs_cache: dict,
) -> pd.DataFrame:
    """Extracts synced T+4:15 GFS 0.25° + 51-mem ECMWF IFS ENS + 31-mem NOAA GEFS ENS (82-Member Super-Ensemble)."""
    n = len(df_p)
    fhrs = period["fhrs"]
    kind = period["kind"]
    inits = df_p["init_dt"].tolist()
    hrrr_ext = df_p["hrrr_ext_t"].values.astype(np.float64)
    hrrr_rh = df_p["hrrr_win_rh"].values.astype(np.float64)
    hrrr_tcdc = df_p["hrrr_tcdc"].values.astype(np.float64)
    hrrr_h500 = df_p["hrrr_hgt_500"].values.astype(np.float64)
    doy_all = df_p["verify_date"].dt.dayofyear.values.astype(np.float64)

    # 1. NOAA GFS 0.25° (T+4:15 -> same-cycle GFS, fallback T-6h)
    gfs_ext = np.full(n, np.nan, dtype=np.float64)
    gfs_swing = np.zeros(n, dtype=np.float64)
    gfs_rh = np.full(n, np.nan, dtype=np.float64)
    gfs_tcc = np.full(n, np.nan, dtype=np.float64)

    if gfs_cache.get("available") and sid in gfs_cache["stn_to_uid"]:
        uid = int(gfs_cache["stn_to_uid"][sid])
        r_map = gfs_cache["run_to_idx"]
        l_map = gfs_cache["lead_to_pos"]
        arr_t = gfs_cache["arrays"].get("t2m")
        arr_rh = gfs_cache["arrays"].get("rh2m")
        arr_tcc = gfs_cache["arrays"].get("tcc")

        for i, init_dt in enumerate(inits):
            r_idx = r_map.get(init_dt)
            lag_use = 0
            if r_idx is None:
                r_idx = r_map.get(init_dt - datetime.timedelta(hours=6))
                lag_use = 6
            if r_idx is None or arr_t is None:
                continue
            pos_list = [l_map[fh + lag_use] for fh in fhrs if (fh + lag_use) in l_map]
            if not pos_list:
                continue
            ts = arr_t[r_idx, uid, pos_list].astype(np.float64)
            valid_ts = ts[np.isfinite(ts)]
            if valid_ts.size >= 3:
                ext_v = float(np.min(valid_ts)) if kind == "min" else float(np.max(valid_ts))
                gfs_ext[i] = ext_v
                gfs_swing[i] = float(np.clip(ext_v - valid_ts[0], -45.0, 45.0))
            if arr_rh is not None:
                v = arr_rh[r_idx, uid, pos_list].astype(np.float64)
                if np.any(np.isfinite(v)):
                    gfs_rh[i] = float(np.nanmean(v))
            if arr_tcc is not None:
                v = arr_tcc[r_idx, uid, pos_list].astype(np.float64)
                if np.any(np.isfinite(v)):
                    gfs_tcc[i] = float(np.nanmean(v))

    # Helper for 00Z global ensembles under T+4:15 arrival (00Z uses D-1; 06Z/12Z/18Z use Day D!)
    def extract_00z_ens(ens_cache: dict, has_h500: bool = False):
        m_ext = np.full(n, np.nan, dtype=np.float64)
        c_ext = np.full(n, np.nan, dtype=np.float64)
        sd_t = np.full(n, np.nan, dtype=np.float64)
        p10_e = np.full(n, np.nan, dtype=np.float64)
        p90_e = np.full(n, np.nan, dtype=np.float64)
        h5_m = np.full(n, np.nan, dtype=np.float64)
        h5_sd = np.full(n, np.nan, dtype=np.float64)
        if not ens_cache.get("available") or sid not in ens_cache["stn_to_uid"]:
            return m_ext, c_ext, sd_t, p10_e, p90_e, h5_m, h5_sd

        uid = int(ens_cache["stn_to_uid"][sid])
        r_map = ens_cache["run_to_idx"]
        l_map = ens_cache["lead_to_pos"]
        t_stats = ens_cache["t_stats"]
        h_stats = ens_cache.get("h500_stats") if has_h500 else None

        for i, init_dt in enumerate(inits):
            day_back = 1 if init_dt.hour == 0 else 0
            e_init = datetime.datetime(init_dt.year, init_dt.month, init_dt.day, 0) - datetime.timedelta(days=day_back)
            r_idx = r_map.get(e_init)
            if r_idx is None and day_back == 0:
                e_init = e_init - datetime.timedelta(days=1)
                r_idx = r_map.get(e_init)
            if r_idx is None:
                continue
            offset_hrs = int(round((init_dt - e_init).total_seconds() / 3600.0))
            v_start, v_end = offset_hrs + fhrs[0], offset_hrs + fhrs[-1]
            pos_list = [pos for lh, pos in l_map.items() if (v_start - 1) <= lh <= (v_end + 1)]
            if not pos_list:
                continue
            sl = t_stats[r_idx, uid, pos_list, :].astype(np.float64)
            if np.any(np.isfinite(sl[:, 0])):
                ext_idx = int(np.nanargmin(sl[:, 0])) if kind == "min" else int(np.nanargmax(sl[:, 0]))
                m_ext[i] = sl[ext_idx, 0]
                c_ext[i] = float(np.nanmin(sl[:, 1])) if kind == "min" else float(np.nanmax(sl[:, 1]))
                sd_t[i] = float(np.nanmean(sl[:, 2]))
                p10_e[i] = sl[ext_idx, 3]
                p90_e[i] = sl[ext_idx, 5]
            if h_stats is not None:
                hsl = h_stats[r_idx, uid, pos_list, :].astype(np.float64)
                if np.any(np.isfinite(hsl[:, 0])):
                    h5_m[i] = float(np.nanmean(hsl[:, 0]))
                    h5_sd[i] = float(np.nanmean(hsl[:, 1]))
        return m_ext, c_ext, sd_t, p10_e, p90_e, h5_m, h5_sd

    ifs_m, ifs_c, ifs_sd, ifs_p10, ifs_p90, ifs_h5m, ifs_h5sd = extract_00z_ens(ifs_cache, has_h500=True)
    gefs_m, gefs_c, gefs_sd, gefs_p10, gefs_p90, _, _ = extract_00z_ens(gefs_cache, has_h500=False)

    has_gfs = np.isfinite(gfs_ext)
    has_ifs = np.isfinite(ifs_m)
    has_gefs = np.isfinite(gefs_m)

    gfs_bias = _fit_eval_harmonic_bias(doy_all, gfs_ext - hrrr_ext, has_gfs, split_idx)
    gfs_bc = np.where(has_gfs, gfs_ext - gfs_bias, hrrr_ext)

    ifs_m_bias = _fit_eval_harmonic_bias(doy_all, ifs_m - hrrr_ext, has_ifs, split_idx)
    ifs_c_bias = _fit_eval_harmonic_bias(doy_all, ifs_c - hrrr_ext, np.isfinite(ifs_c), split_idx)
    ifs_mean_bc = np.where(has_ifs, ifs_m - ifs_m_bias, hrrr_ext)
    ifs_ctrl_bc = np.where(np.isfinite(ifs_c), ifs_c - ifs_c_bias, hrrr_ext)
    ifs_p10_bc = np.where(np.isfinite(ifs_p10), ifs_p10 - ifs_m_bias, hrrr_ext - 2.5)
    ifs_p90_bc = np.where(np.isfinite(ifs_p90), ifs_p90 - ifs_m_bias, hrrr_ext + 2.5)

    gefs_m_bias = _fit_eval_harmonic_bias(doy_all, gefs_m - hrrr_ext, has_gefs, split_idx)
    gefs_c_bias = _fit_eval_harmonic_bias(doy_all, gefs_c - hrrr_ext, np.isfinite(gefs_c), split_idx)
    gefs_mean_bc = np.where(has_gefs, gefs_m - gefs_m_bias, hrrr_ext)
    gefs_ctrl_bc = np.where(np.isfinite(gefs_c), gefs_c - gefs_c_bias, hrrr_ext)
    gefs_p10_bc = np.where(np.isfinite(gefs_p10), gefs_p10 - gefs_m_bias, hrrr_ext - 2.5)
    gefs_p90_bc = np.where(np.isfinite(gefs_p90), gefs_p90 - gefs_m_bias, hrrr_ext + 2.5)

    med_ifs_sd = float(np.nanmedian(ifs_sd[:split_idx])) if np.any(np.isfinite(ifs_sd[:split_idx])) else 2.0
    ifs_sd_c = np.where(np.isfinite(ifs_sd), np.clip(ifs_sd, 0.1, 20.0), med_ifs_sd)
    med_gefs_sd = float(np.nanmedian(gefs_sd[:split_idx])) if np.any(np.isfinite(gefs_sd[:split_idx])) else 2.2
    gefs_sd_c = np.where(np.isfinite(gefs_sd), np.clip(gefs_sd, 0.1, 20.0), med_gefs_sd)

    # 82-Member Trans-Atlantic Super-Ensemble Moments (51 IFS + 31 GEFS)
    w_ifs, w_gefs = 51.0 / 82.0, 31.0 / 82.0
    super82_mean = w_ifs * ifs_mean_bc + w_gefs * gefs_mean_bc
    # Exact pooled variance across two sub-ensembles (within-ensemble variance + between-center variance!)
    super82_var = (
        w_ifs * (ifs_sd_c ** 2 + (ifs_mean_bc - super82_mean) ** 2)
        + w_gefs * (gefs_sd_c ** 2 + (gefs_mean_bc - super82_mean) ** 2)
    )
    super82_sd = np.sqrt(np.maximum(0.04, super82_var))
    super82_p10 = w_ifs * ifs_p10_bc + w_gefs * gefs_p10_bc
    super82_p90 = w_ifs * ifs_p90_bc + w_gefs * gefs_p90_bc

    out = df_p.copy()
    out["gfs_bc_t"] = gfs_bc
    out["ifs_mean_bc_t"] = ifs_mean_bc
    out["ifs_ctrl_bc_t"] = ifs_ctrl_bc
    out["gefs_mean_bc_t"] = gefs_mean_bc
    out["super82_mean_bc_t"] = super82_mean
    out["gfs_rh_clean"] = np.where(np.isfinite(gfs_rh), gfs_rh, hrrr_rh)
    out["gfs_tcc_clean"] = np.where(np.isfinite(gfs_tcc), gfs_tcc, hrrr_tcdc)
    out["ifs_h500_m_clean"] = np.where(np.isfinite(ifs_h5m), ifs_h5m, hrrr_h500)

    # Iter 2 columns
    out["gfs_bc_diff_hrrr"] = np.clip(gfs_bc - hrrr_ext, -25.0, 25.0)
    out["gfs_win_rh_diff"] = np.where(np.isfinite(gfs_rh), np.clip(gfs_rh - hrrr_rh, -80.0, 80.0), 0.0)
    out["gfs_tcdc_diff"] = np.where(np.isfinite(gfs_tcc), np.clip(gfs_tcc - hrrr_tcdc, -100.0, 100.0), 0.0)
    out["gfs_t_swing"] = np.where(has_gfs, gfs_swing, df_p["hrrr_t_swing"].values)

    out["ifs_mean_bc_diff_hrrr"] = np.clip(ifs_mean_bc - hrrr_ext, -25.0, 25.0)
    out["ifs_ctrl_bc_diff_hrrr"] = np.clip(ifs_ctrl_bc - hrrr_ext, -25.0, 25.0)
    out["ifs_ens_std_t"] = ifs_sd_c
    out["ifs_ens_iqr_t"] = np.clip(ifs_p90_bc - ifs_p10_bc, 0.2, 35.0)
    out["ifs_ens_skew_t"] = np.clip(ifs_p90_bc + ifs_p10_bc - 2.0 * ifs_mean_bc, -15.0, 15.0)
    out["ifs_p10_bc_diff_hrrr"] = np.clip(ifs_p10_bc - hrrr_ext, -30.0, 30.0)
    out["ifs_p90_bc_diff_hrrr"] = np.clip(ifs_p90_bc - hrrr_ext, -30.0, 30.0)
    out["ifs_h500_diff"] = np.where(np.isfinite(ifs_h5m), np.clip(ifs_h5m - hrrr_h500, -250.0, 250.0), 0.0)
    out["ifs_h500_std"] = np.where(np.isfinite(ifs_h5sd), np.clip(ifs_h5sd, 0.0, 180.0), 15.0)

    cons3 = (hrrr_ext + gfs_bc + ifs_mean_bc) / 3.0
    out["mm_consensus_diff_hrrr"] = np.clip(cons3 - hrrr_ext, -20.0, 20.0)
    out["mm_3way_spread"] = np.std(np.vstack([hrrr_ext, gfs_bc, ifs_mean_bc]), axis=0)
    out["mm_has_gfs"] = has_gfs.astype(np.float64)
    out["mm_has_ifs"] = has_ifs.astype(np.float64)

    # Iter 3 82-Member Super-Ensemble columns
    out["gefs_mean_bc_diff_hrrr"] = np.clip(gefs_mean_bc - hrrr_ext, -25.0, 25.0)
    out["gefs_ctrl_bc_diff_hrrr"] = np.clip(gefs_ctrl_bc - hrrr_ext, -25.0, 25.0)
    out["gefs_ens_std_t"] = gefs_sd_c
    out["gefs_p10_bc_diff_hrrr"] = np.clip(gefs_p10_bc - hrrr_ext, -30.0, 30.0)
    out["gefs_p90_bc_diff_hrrr"] = np.clip(gefs_p90_bc - hrrr_ext, -30.0, 30.0)
    out["ifs_minus_gefs_diff"] = np.clip(ifs_mean_bc - gefs_mean_bc, -20.0, 20.0)
    out["super82_mean_diff_hrrr"] = np.clip(super82_mean - hrrr_ext, -25.0, 25.0)
    out["super82_spread_t"] = super82_sd
    out["super82_skew_t"] = np.clip(super82_p90 + super82_p10 - 2.0 * super82_mean, -15.0, 15.0)
    out["super82_sig_to_spread"] = np.clip((super82_mean - hrrr_ext) / (super82_sd + 0.75), -10.0, 10.0)
    out["mm_4way_spread"] = np.std(np.vstack([hrrr_ext, gfs_bc, ifs_mean_bc, gefs_mean_bc]), axis=0)
    out["mm_has_gefs"] = has_gefs.astype(np.float64)
    return out


def attach_causal_error_memory_features(df_p: pd.DataFrame, split_idx: int) -> pd.DataFrame:
    """
    Computes strictly causal (verify_date <= target_date - 2 days) rolling error-memory & model-skill
    features directly for tree consumption (zero lookahead on both train and test).
    """
    n = len(df_p)
    dt_arr = df_p["verify_date"].values.astype("datetime64[D]").astype(np.int64)
    y = df_p["target"].values.astype(np.float64)
    hrrr_ext = df_p["hrrr_ext_t"].values.astype(np.float64)
    glob_ext = df_p["super82_mean_bc_t"].values.astype(np.float64)
    norm_t = df_p["norm_t"].values.astype(np.float64)

    # Fit static baseline slope on train only so raw bias tracks true station residual
    med_hrrr_off = float(np.median(y[:split_idx] - hrrr_ext[:split_idx]))
    med_glob_off = float(np.median(y[:split_idx] - glob_ext[:split_idx]))
    err_hrrr = np.clip(y - (hrrr_ext + med_hrrr_off), -14.0, 14.0)
    err_glob = np.clip(y - (glob_ext + med_glob_off), -14.0, 14.0)
    obs_anom = np.clip(y - norm_t, -30.0, 30.0)

    reg_raw = np.nan_to_num(df_p[REGIME_KERNEL_COLS].values.astype(np.float64), nan=0.0)
    r_mu = np.mean(reg_raw[:split_idx], axis=0)
    r_sd = np.where(np.std(reg_raw[:split_idx], axis=0) < 1e-6, 1.0, np.std(reg_raw[:split_idx], axis=0))
    z_reg = (reg_raw - r_mu) / r_sd

    lag_h7 = np.zeros(n, dtype=np.float64)
    lag_ha14 = np.zeros(n, dtype=np.float64)
    lag_g10 = np.zeros(n, dtype=np.float64)
    lag_skill10 = np.zeros(n, dtype=np.float64)
    lag_obs2 = np.zeros(n, dtype=np.float64)

    dec7 = math.log(2.0) / 7.0
    dec10 = math.log(2.0) / 10.0
    dec14 = math.log(2.0) / 14.0
    inv_2s = 1.0 / (2.0 * 1.75 * 1.75 * z_reg.shape[1])

    for i in range(n):
        c = dt_arr[i] - 2
        m = (dt_arr <= c) & (dt_arr >= c - 35)
        if not np.any(m):
            continue
        idx_m = np.flatnonzero(m)
        age = (c - dt_arr[idx_m]).astype(np.float64)
        w7 = np.exp(-dec7 * age)
        w10 = np.exp(-dec10 * age)
        w14 = np.exp(-dec14 * age)
        d2 = np.sum((z_reg[idx_m] - z_reg[i]) ** 2, axis=1)
        wa = w14 * np.exp(-d2 * inv_2s)

        eh = err_hrrr[idx_m]
        eg = err_glob[idx_m]
        lag_h7[i] = float(np.sum(w7 * eh) / (np.sum(w7) + 2.5))
        lag_ha14[i] = float(np.sum(wa * eh) / (np.sum(wa) + 2.0))
        lag_g10[i] = float(np.sum(w10 * eg) / (np.sum(w10) + 2.5))
        # Positive means Global Super-Ensemble has been more accurate than HRRR over past 10d
        skill_d = np.clip(np.abs(eh) - np.abs(eg), -8.0, 8.0)
        lag_skill10[i] = float(np.sum(w10 * skill_d) / (np.sum(w10) + 2.5))
        # Most recent verified observation anomaly (>= 2 days prior)
        j_last = idx_m[-1]
        if (dt_arr[i] - dt_arr[j_last]) <= 5:
            lag_obs2[i] = float(obs_anom[j_last])

    out = df_p.copy()
    out["lag_hrrr_bias_7d"] = lag_h7
    out["lag_hrrr_analog_bias_14d"] = lag_ha14
    out["lag_global_bias_10d"] = lag_g10
    out["lag_global_vs_hrrr_skill_10d"] = lag_skill10
    out["lag_obs_anom_2d"] = lag_obs2
    return out


# ==============================================================================
# SPATIAL TOPOLOGY, ANALOG TWINS, LEAK-FREE REGIONAL OOF & LEARNERS
# ==============================================================================
def build_neighbor_topology(all_meta: dict, target_ids: list, max_radius_km: float = 95.0) -> tuple:
    sids = sorted(all_meta.keys())
    topo = {}
    needed_context = set(target_ids)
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

        els_local = [c[1] for c in cands[:10]] + [el0]
        topo[sid] = {
            "nearest": nearest,
            "higher": higher,
            "reg_mean_elev": float(np.mean([c[1] for c in nearest] + [el0])) if nearest else el0,
            "relief_span_ft": float(max(els_local) - min(els_local)),
        }
        if sid in target_ids:
            for _, _, oid in nearest + higher:
                needed_context.add(oid)

    return topo, sorted(needed_context)


def attach_mesoscale_features(df_p: pd.DataFrame, sid: str, meta: dict, slot_key: str, topo_info: dict, extracted_store: dict) -> pd.DataFrame:
    el0 = float(meta.get("elev_ft", 5000))
    idx = pd.Index(df_p["init_dt"])
    local_ext = df_p["hrrr_ext_t"].values.astype(np.float64)

    near_exts, near_tcdcs, near_qpfs = [], [], []
    for dist_km, el_n, nid in topo_info["nearest"]:
        g_df = extracted_store.get(nid, {}).get("grid_summaries", {}).get(slot_key)
        if g_df is None:
            continue
        sub = g_df.reindex(idx)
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

        reg_anom = np.where(np.isnan(reg_mean_ext), 0.0, np.clip(local_ext - reg_mean_ext, -30.0, 30.0))
        reg_spread = np.where(np.isnan(reg_std_ext), 0.0, np.clip(reg_std_ext, 0.0, 25.0))
        reg_tcdc = np.where(np.isnan(reg_tcdc), df_p["hrrr_tcdc"].values, np.clip(reg_tcdc, 0.0, 100.0))
        reg_qpf = np.where(np.isnan(reg_qpf), df_p["hrrr_qpf_in"].values, np.clip(reg_qpf, 0.0, 10.0))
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
        pot_diff = (sub["ext_t"].values.astype(np.float64) + (el_h - el0) * 0.0054) - local_ext
        high_diffs.append(pot_diff)
        high_snows.append(sub["snow"].values.astype(np.float64))

    if high_diffs:
        ridge_diff = np.nanmean(np.vstack(high_diffs), axis=0)
        ridge_diff = np.where(np.isnan(ridge_diff), 0.0, np.clip(ridge_diff, -40.0, 40.0))
        upwind_snow = np.nanmax(np.vstack(high_snows), axis=0)
        upwind_snow = np.where(np.isnan(upwind_snow), df_p["hrrr_snow_in"].values, np.clip(upwind_snow, 0.0, 120.0))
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
    mat = np.nan_to_num(df_p[ANALOG_MATCH_COLS].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tr_mat = mat[:split_idx]
    mu = np.mean(tr_mat, axis=0)
    sd = np.where(np.std(tr_mat, axis=0) < 1e-6, 1.0, np.std(tr_mat, axis=0))

    col_w = np.array([1.0, 1.5, 1.0, 1.2, 1.4, 1.2, 1.0, 1.3], dtype=np.float64)
    zw_all = ((mat - mu) / sd) * col_w
    zw_tr = zw_all[:split_idx]
    res_tr = (df_p["target"].values[:split_idx] - df_p["hrrr_ext_t"].values[:split_idx]).astype(np.float64)

    doy_all = df_p["verify_date"].dt.dayofyear.values.astype(np.float64)
    doy_tr = doy_all[:split_idx]
    dt_days = df_p["verify_date"].values.astype("datetime64[D]").astype(np.int64)
    dt_tr = dt_days[:split_idx]

    n = len(df_p)
    med_out = np.zeros(n, dtype=np.float64)
    iqr_out = np.full(n, float(np.percentile(res_tr, 75) - np.percentile(res_tr, 25)), dtype=np.float64)

    for i in range(n):
        raw_doy_diff = np.abs(doy_tr - doy_all[i])
        valid = np.minimum(raw_doy_diff, 365.25 - raw_doy_diff) <= 45.0
        if i < split_idx:
            valid = valid & (np.abs(dt_tr - dt_days[i]) > 5)
        cand_idx = np.flatnonzero(valid)
        if len(cand_idx) < 8:
            cand_idx = np.flatnonzero(np.abs(dt_tr - dt_days[i]) > 5) if i < split_idx else np.arange(split_idx)

        diff = zw_tr[cand_idx] - zw_all[i]
        dists = np.sqrt(np.sum(diff * diff, axis=1))
        k_use = min(k_neighbors, len(cand_idx))
        top_local = np.argpartition(dists, k_use - 1)[:k_use]
        chosen_res = res_tr[cand_idx[top_local]]
        wts = 1.0 / (dists[top_local] + 0.35)
        order = np.argsort(chosen_res)
        s_res = chosen_res[order]
        cdf = np.cumsum(wts[order]) / np.sum(wts)
        q25 = float(np.interp(0.25, cdf, s_res))
        q50 = float(np.interp(0.50, cdf, s_res))
        q75 = float(np.interp(0.75, cdf, s_res))
        med_out[i] = q50
        iqr_out[i] = q75 - q25

    out = df_p.copy()
    out["anen_med_res"] = med_out
    out["anen_iqr_res"] = iqr_out
    return out


def add_static_pooled_cols(df_p: pd.DataFrame, meta: dict, topo_info: dict) -> pd.DataFrame:
    out = df_p.copy()
    el = float(meta.get("elev_ft", 5000))
    c_min = meta.get("clim_min_w", [40.0, 0.0, 0.0])[0]
    c_max = meta.get("clim_max_w", [70.0, 0.0, 0.0])[0]
    out["stn_elev_kft"] = el / 1000.0
    out["stn_lat"] = float(meta.get("lat", 35.2))
    out["stn_lon"] = float(meta.get("lon", -111.6))
    out["stn_elev_rel_reg"] = (el - topo_info["reg_mean_elev"]) / 1000.0
    out["stn_relief_span_kft"] = topo_info["relief_span_ft"] / 1000.0
    out["stn_clim_amp"] = float(c_max - c_min)
    out["stn_is_coop"] = 1.0 if meta.get("network") == "AZCLIMATE" else 0.0
    return out


def clean_and_winsorize_xy(df: pd.DataFrame, cols: list, stats: dict = None) -> tuple:
    raw = df[cols].values.astype(np.float64)
    if stats is None:
        med = np.nanmedian(raw, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        inds = np.where(np.isnan(raw))
        if len(inds[0]) > 0:
            raw = raw.copy()
            raw[inds] = np.take(med, inds[1])
        lo = np.percentile(raw, 0.2, axis=0)
        hi = np.percentile(raw, 99.8, axis=0)
        span = np.maximum(1e-3, hi - lo)
        stats = {"med": med, "lo": lo - 0.25 * span, "hi": hi + 0.25 * span}
    else:
        inds = np.where(np.isnan(raw))
        if len(inds[0]) > 0:
            raw = raw.copy()
            raw[inds] = np.take(stats["med"], inds[1])
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    raw = np.clip(raw, stats["lo"], stats["hi"])
    return raw, stats


def fit_regional_pooled_with_oof(slot_dict: dict, cols: list, eval_ids: list, global_cutoff: pd.Timestamp, workers: int) -> tuple:
    """
    FIX FOR ITERATION 2 OOF BIAS:
    Generates genuinely out-of-fold regional pooled predictions on the 3 forward-chaining OOF date blocks
    (trained strictly on verify_date < fold_cutoff) AND full-train predictions (verify_date < global_cutoff)
    for blind holdout evaluation!
    """
    sample_dates = pd.concat([slot_dict[s]["verify_date"].iloc[: int(len(slot_dict[s]) * 0.75)] for s in eval_ids if s in slot_dict])
    s_sorted = np.sort(sample_dates.unique())
    fold_cutoffs = [
        pd.Timestamp(s_sorted[int(len(s_sorted) * 0.35)]),
        pd.Timestamp(s_sorted[int(len(s_sorted) * 0.55)]),
        pd.Timestamp(s_sorted[int(len(s_sorted) * 0.78)]),
        global_cutoff,
    ]

    def _fit_reg_before(cut_dt: pd.Timestamp):
        frames = [df_x[df_x["verify_date"] < cut_dt] for df_x in slot_dict.values() if len(df_x[df_x["verify_date"] < cut_dt]) >= 80]
        if not frames:
            return None, None
        big_tr = pd.concat(frames, ignore_index=True)
        X_p, st_p = clean_and_winsorize_xy(big_tr, cols)
        res_p = (big_tr["target"].values - big_tr["hrrr_ext_t"].values).astype(np.float64)
        mdl = LGBMRegressor(
            objective="mae", n_estimators=240, learning_rate=0.04,
            num_leaves=31, max_depth=6, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_lambda=3.0, n_jobs=workers, random_state=42, verbose=-1,
        )
        mdl.fit(X_p, res_p)
        return mdl, st_p

    # Full-train regional model (strictly < global_cutoff)
    full_mdl, full_st = _fit_reg_before(global_cutoff)
    reg_full_by_sid = {}
    nb_errs = {}
    for s, df_x in slot_dict.items():
        if full_mdl is None:
            rp = np.zeros(len(df_x), dtype=np.float64)
        else:
            X_s, _ = clean_and_winsorize_xy(df_x, cols, full_st)
            rp = full_mdl.predict(X_s)
        reg_full_by_sid[s] = rp
        if s not in eval_ids:
            dt_int = df_x["verify_date"].values.astype("datetime64[D]").astype(np.int64)
            nb_errs[s] = (dt_int, df_x["target"].values.astype(np.float64) - (df_x["hrrr_ext_t"].values.astype(np.float64) + rp))

    # Leak-free OOF regional series for eval stations across [fold_cutoffs[0] .. global_cutoff)
    reg_oof_by_sid = {s: reg_full_by_sid[s].copy() for s in eval_ids if s in slot_dict}
    for k in range(3):
        c_start, c_end = fold_cutoffs[k], fold_cutoffs[k + 1]
        f_mdl, f_st = _fit_reg_before(c_start)
        if f_mdl is None:
            continue
        for s in reg_oof_by_sid:
            df_x = slot_dict[s]
            mask = (df_x["verify_date"] >= c_start) & (df_x["verify_date"] < c_end)
            if np.any(mask):
                X_sub, _ = clean_and_winsorize_xy(df_x.loc[mask], cols, f_st)
                reg_oof_by_sid[s][mask.values] = f_mdl.predict(X_sub)

    return reg_full_by_sid, reg_oof_by_sid, fold_cutoffs, nb_errs


def fit_l1_simplex_weights(pred_mat_oof: np.ndarray, y_oof: np.ndarray, prior: np.ndarray, l2_shrink: float = 0.06, max_single: float = 0.55) -> np.ndarray:
    m = pred_mat_oof.shape[1]

    def loss_fn(w):
        return float(np.mean(np.abs(y_oof - pred_mat_oof @ w)) + l2_shrink * np.sum((w - prior) ** 2))

    res = minimize(
        loss_fn,
        x0=prior.copy(),
        bounds=[(0.0, max_single)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
        options={"maxiter": 120, "ftol": 1e-5},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / max(1e-9, np.sum(w_opt))


def _fit_core_learners(X_tr: np.ndarray, res_tr: np.ndarray, X_eval: np.ndarray, include_tukey_quantiles: bool = False) -> tuple:
    """Fits Robust Linear (Ridge + Huber), L1 LightGBM, L1 CatBoost, and optional Tukey Trimean Quantile GBDT."""
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 22)))
    ridge.fit(X_tr, res_tr)
    p_ridge = ridge.predict(X_eval)
    try:
        huber = make_pipeline(StandardScaler(), HuberRegressor(alpha=18.0, epsilon=1.35, max_iter=250))
        huber.fit(X_tr, res_tr)
        p_lin = 0.55 * p_ridge + 0.45 * huber.predict(X_eval)
    except Exception:
        p_lin = p_ridge

    lgbm = LGBMRegressor(
        objective="mae", n_estimators=230, learning_rate=0.035,
        num_leaves=15, max_depth=5, min_child_samples=25,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
        reg_alpha=0.5, reg_lambda=2.5, n_jobs=1, random_state=42, verbose=-1,
    )
    lgbm.fit(X_tr, res_tr)
    p_lgb = lgbm.predict(X_eval)

    cat = CatBoostRegressor(
        loss_function="MAE", iterations=270, learning_rate=0.04,
        depth=5, l2_leaf_reg=4.0, random_seed=42, thread_count=1, verbose=0,
    )
    cat.fit(X_tr, res_tr)
    p_cat = cat.predict(X_eval)

    p_tukey = None
    if include_tukey_quantiles:
        q25_m = LGBMRegressor(
            objective="quantile", alpha=0.25, n_estimators=180, learning_rate=0.04,
            num_leaves=15, max_depth=5, min_child_samples=28,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_lambda=3.0, n_jobs=1, random_state=101, verbose=-1,
        )
        q75_m = LGBMRegressor(
            objective="quantile", alpha=0.75, n_estimators=180, learning_rate=0.04,
            num_leaves=15, max_depth=5, min_child_samples=28,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_lambda=3.0, n_jobs=1, random_state=202, verbose=-1,
        )
        q25_m.fit(X_tr, res_tr)
        q75_m.fit(X_tr, res_tr)
        # Tukey Trimean: 0.20*Q25 + 0.60*Q50(L1) + 0.20*Q75 stabilizes skewed cold-pool & cloud-out tails
        p_tukey = 0.20 * q25_m.predict(X_eval) + 0.60 * p_lgb + 0.20 * q75_m.predict(X_eval)

    imp = lgbm.booster_.feature_importance(importance_type="gain").astype(np.float64)
    imp_norm = imp / max(1e-9, np.sum(imp))
    return p_lin, p_lgb, p_cat, p_tukey, imp_norm


def _fit_global_peer_mos(Xg_tr: np.ndarray, y_tr: np.ndarray, glob_anchor_tr: np.ndarray, Xg_eval: np.ndarray, glob_anchor_eval: np.ndarray) -> np.ndarray:
    """Fits a dedicated station-calibrated Global Peer MOS (55% Ridge + 45% L1-LGBM on IFS+GEFS+GFS residuals)."""
    res_g = y_tr - glob_anchor_tr
    rg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 18)))
    rg.fit(Xg_tr, res_g)
    lg = LGBMRegressor(
        objective="mae", n_estimators=150, learning_rate=0.04,
        num_leaves=11, max_depth=4, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=4.0, n_jobs=1, random_state=77, verbose=-1,
    )
    lg.fit(Xg_tr, res_g)
    return glob_anchor_eval + 0.55 * rg.predict(Xg_eval) + 0.45 * lg.predict(Xg_eval)


def run_leakfree_stack_engine(
    df_p: pd.DataFrame,
    cols: list,
    split_idx: int,
    fold_cutoffs: list,
    reg_full: np.ndarray,
    reg_oof: np.ndarray,
    include_tukey_and_global_peer: bool = False,
    in_sample_reg_bug_ref: bool = False,
) -> tuple:
    """
    Runs date-aligned chronological OOF stacking across local learners, leak-free regional pooled,
    historical analog twin, and optional Tukey Quantile + Calibrated Global Peer MOS.
    Also returns true OOF combined predictions & indices for per-station EWMA & Regime-Switch tuning!
    """
    y_all = df_p["target"].values.astype(np.float64)
    raw_all = df_p["hrrr_ext_t"].values.astype(np.float64)
    anen_res_all = df_p["anen_med_res"].values.astype(np.float64)
    v_dates = df_p["verify_date"]
    res_tr_full = y_all[:split_idx] - raw_all[:split_idx]

    X_tr_full, st_x = clean_and_winsorize_xy(df_p.iloc[:split_idx], cols)
    X_all, _ = clean_and_winsorize_xy(df_p, cols, st_x)

    if include_tukey_and_global_peer:
        Xg_tr_full, st_g = clean_and_winsorize_xy(df_p.iloc[:split_idx], GLOBAL_PEER_COLS)
        Xg_all, _ = clean_and_winsorize_xy(df_p, GLOBAL_PEER_COLS, st_g)
        g_anch = df_p["super82_mean_bc_t"].values.astype(np.float64)

    oof_mats, oof_ys, oof_idx_blocks = [], [], []
    reg_for_oof = reg_full if in_sample_reg_bug_ref else reg_oof

    for k in range(3):
        c_start, c_end = fold_cutoffs[k], fold_cutoffs[k + 1]
        tr_mask = (v_dates < c_start).values & (np.arange(len(df_p)) < split_idx)
        va_mask = (v_dates >= c_start).values & (v_dates < c_end).values & (np.arange(len(df_p)) < split_idx)
        if np.sum(tr_mask) < 120 or np.sum(va_mask) < 25:
            continue

        p_lin_v, p_lgb_v, p_cat_v, p_tuk_v, _ = _fit_core_learners(
            X_all[tr_mask], y_all[tr_mask] - raw_all[tr_mask], X_all[va_mask],
            include_tukey_quantiles=include_tukey_and_global_peer,
        )
        raw_v = raw_all[va_mask]
        cols_v = [
            raw_v + p_lin_v,
            raw_v + p_lgb_v,
            raw_v + p_cat_v,
            raw_v + reg_for_oof[va_mask],
            raw_v + anen_res_all[va_mask],
        ]
        if include_tukey_and_global_peer:
            p_gpeer_v = _fit_global_peer_mos(Xg_all[tr_mask], y_all[tr_mask], g_anch[tr_mask], Xg_all[va_mask], g_anch[va_mask])
            cols_v.extend([raw_v + p_tuk_v, p_gpeer_v])

        oof_mats.append(np.column_stack(cols_v))
        oof_ys.append(y_all[va_mask])
        oof_idx_blocks.append(np.flatnonzero(va_mask))

    p_lin_a, p_lgb_a, p_cat_a, p_tuk_a, imp_norm = _fit_core_learners(
        X_tr_full, res_tr_full, X_all, include_tukey_quantiles=include_tukey_and_global_peer
    )
    cols_a = [
        raw_all + p_lin_a,
        raw_all + p_lgb_a,
        raw_all + p_cat_a,
        raw_all + reg_full,
        raw_all + anen_res_all,
    ]
    gpeer_all = None
    if include_tukey_and_global_peer:
        gpeer_all = _fit_global_peer_mos(Xg_tr_full, y_all[:split_idx], g_anch[:split_idx], Xg_all, g_anch)
        cols_a.extend([raw_all + p_tuk_a, gpeer_all])

    cand_all = np.column_stack(cols_a)
    m_cnt = cand_all.shape[1]
    if include_tukey_and_global_peer:
        prior = np.array([0.16, 0.20, 0.22, 0.16, 0.03, 0.15, 0.08], dtype=np.float64)
    else:
        prior = np.array([0.22, 0.28, 0.28, 0.18, 0.04], dtype=np.float64)

    if oof_mats:
        M_oof = np.vstack(oof_mats)
        Y_oof = np.concatenate(oof_ys)
        I_oof = np.concatenate(oof_idx_blocks)
        w_opt = fit_l1_simplex_weights(
            M_oof, Y_oof, prior=prior,
            l2_shrink=0.08 if in_sample_reg_bug_ref else 0.06,
            max_single=0.65 if in_sample_reg_bug_ref else 0.50,
        )
        oof_pred_vec = M_oof @ w_opt
        oof_gpeer_vec = M_oof[:, -1] if include_tukey_and_global_peer else None
    else:
        w_opt = prior
        I_oof, oof_pred_vec, oof_gpeer_vec = np.array([], dtype=int), np.array([]), None

    pred_full = cand_all @ w_opt
    # Construct composite series using genuine OOF predictions on I_oof so downstream EWMA/Gate tuning has zero in-sample bias!
    pred_oof_safe = pred_full.copy()
    if len(I_oof) > 0:
        pred_oof_safe[I_oof] = oof_pred_vec

    gpeer_oof_safe = gpeer_all.copy() if gpeer_all is not None else None
    if gpeer_oof_safe is not None and oof_gpeer_vec is not None and len(I_oof) > 0:
        gpeer_oof_safe[I_oof] = oof_gpeer_vec

    return pred_full, pred_oof_safe, I_oof, w_opt, imp_norm, gpeer_all, gpeer_oof_safe


def compute_pattern_change_index(df_p: pd.DataFrame) -> np.ndarray:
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


def fit_station_iter3_worker(task: tuple) -> dict:
    """Fits M0, R5, I3_ref, J1, J2, J3, J4, and J5 base models for one (station, slot_key)."""
    (
        sid, slot_key, df_full, split_idx, fold_cutoffs,
        reg_i2_full, reg_i2_oof,
        reg_s82_full, reg_s82_oof,
        reg_j4_full, reg_j4_oof,
    ) = task

    tr_df = df_full.iloc[:split_idx]
    te_df = df_full.iloc[split_idx:]
    y_all = df_full["target"].values.astype(np.float64)
    raw_all = df_full["hrrr_ext_t"].values.astype(np.float64)
    res_tr = y_all[:split_idx] - raw_all[:split_idx]

    # M0: Original OLS
    sel0, wts0 = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)
    pred_m0_te = np.column_stack([np.ones(len(te_df)), te_df[sel0].values]) @ wts0

    # R5: Current Production Super MOS Base
    X_tr_v2, st_v2 = clean_and_winsorize_xy(tr_df, PHYSICS_V2_COLS)
    X_all_v2, _ = clean_and_winsorize_xy(df_full, PHYSICS_V2_COLS, st_v2)
    ridge_v2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_v2.fit(X_tr_v2, res_tr)
    gbdt_v2 = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.04, max_iter=160,
        max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
    )
    gbdt_v2.fit(X_tr_v2, res_tr)
    pred_r5_all = raw_all + 0.5 * ridge_v2.predict(X_all_v2) + 0.5 * gbdt_v2.predict(X_all_v2)

    # I3_ref: Iteration 2 Winner reference (with in-sample reg_i2_full during OOF)
    pred_i3_base, _, _, _, _, _, _ = run_leakfree_stack_engine(
        df_full, ITER2_MM_COLS, split_idx, fold_cutoffs, reg_i2_full, reg_i2_oof,
        include_tukey_and_global_peer=False, in_sample_reg_bug_ref=True,
    )

    # J1: Leak-Free Chronological OOF Regional/Local Stack on GFS + IFS + HRRR
    pred_j1_base, _, _, w_j1, _, _, _ = run_leakfree_stack_engine(
        df_full, ITER2_MM_COLS, split_idx, fold_cutoffs, reg_i2_full, reg_i2_oof,
        include_tukey_and_global_peer=False, in_sample_reg_bug_ref=False,
    )

    # J2: 82-Member Super-Ensemble (adds 31-Member NOAA GEFS + Cross-Center Bifurcation)
    pred_j2_base, _, _, _, _, _, _ = run_leakfree_stack_engine(
        df_full, SUPER82_COLS, split_idx, fold_cutoffs, reg_s82_full, reg_s82_oof,
        include_tukey_and_global_peer=False, in_sample_reg_bug_ref=False,
    )

    # J3: Adds Tukey Trimean Quantile GBDT + Dedicated Calibrated Global Peer MOS into Leak-Free Stack
    pred_j3_base, _, _, w_j3, _, _, _ = run_leakfree_stack_engine(
        df_full, SUPER82_COLS, split_idx, fold_cutoffs, reg_s82_full, reg_s82_oof,
        include_tukey_and_global_peer=True, in_sample_reg_bug_ref=False,
    )

    # J4: Causal (t-2d) Error-Memory & Skill-Differential Trees + Tukey Quantile + Global Peer MOS
    pred_j4_base, pred_j4_oof_safe, idx_oof, w_j4, imp_j4, gpeer_full, gpeer_oof_safe = run_leakfree_stack_engine(
        df_full, FULL_J4_COLS, split_idx, fold_cutoffs, reg_j4_full, reg_j4_oof,
        include_tukey_and_global_peer=True, in_sample_reg_bug_ref=False,
    )

    # J5: State-Space Regime-Switched Combiner (learns strictly on genuine OOF predictions idx_oof!)
    pci_all = compute_pattern_change_index(df_full)
    s82_sd = df_full["super82_spread_t"].values.astype(np.float64)
    skill_mem = df_full["lag_global_vs_hrrr_skill_10d"].values.astype(np.float64)
    rci = df_full["rci_clear_calm"].values.astype(np.float64)

    if len(idx_oof) >= 80 and gpeer_full is not None and gpeer_oof_safe is not None:
        diff_oof = gpeer_oof_safe - pred_j4_oof_safe
        diff_full = gpeer_full - pred_j4_base

        def build_gate_x(d_vec):
            return np.column_stack([
                d_vec * np.tanh(pci_all / 2.2),
                d_vec * np.tanh(s82_sd / 3.5),
                d_vec * np.tanh(np.maximum(0.0, skill_mem) / 1.5),
                -d_vec * rci,
            ])

        G_oof = build_gate_x(diff_oof)[idx_oof]
        G_full = build_gate_x(diff_full)
        try:
            gate_mdl = RidgeCV(alphas=np.logspace(2, 5, 12), fit_intercept=False)
            gate_mdl.fit(G_oof, y_all[idx_oof] - pred_j4_oof_safe[idx_oof])
            pred_j5_base = pred_j4_base + np.clip(gate_mdl.predict(G_full), -2.5, 2.5)
            pred_j5_oof_safe = pred_j4_oof_safe.copy()
            pred_j5_oof_safe[idx_oof] = pred_j4_oof_safe[idx_oof] + np.clip(gate_mdl.predict(G_oof), -2.5, 2.5)
        except Exception:
            pred_j5_base = pred_j4_base
            pred_j5_oof_safe = pred_j4_oof_safe
    else:
        pred_j5_base = pred_j4_base
        pred_j5_oof_safe = pred_j4_oof_safe

    reg_tr, st_reg = clean_and_winsorize_xy(tr_df, REGIME_KERNEL_COLS)
    reg_all, _ = clean_and_winsorize_xy(df_full, REGIME_KERNEL_COLS, st_reg)
    r_mu = np.mean(reg_tr, axis=0)
    r_sd = np.where(np.std(reg_tr, axis=0) < 1e-6, 1.0, np.std(reg_tr, axis=0))
    z_regime_all = (reg_all - r_mu) / r_sd

    return {
        "sid": sid,
        "slot_key": slot_key,
        "split_idx": split_idx,
        "idx_oof": idx_oof,
        "verify_dates": df_full["verify_date"],
        "y_all": y_all,
        "raw_all": raw_all,
        "pci_all": pci_all,
        "z_regime_all": z_regime_all,
        "pred_m0_te": pred_m0_te,
        "pred_r5_all": pred_r5_all,
        "pred_i3_base": pred_i3_base,
        "pred_j1_base": pred_j1_base,
        "pred_j2_base": pred_j2_base,
        "pred_j3_base": pred_j3_base,
        "pred_j4_base": pred_j4_base,
        "pred_j4_oof_safe": pred_j4_oof_safe,
        "pred_j5_base": pred_j5_base,
        "pred_j5_oof_safe": pred_j5_oof_safe,
        "oof_weights_j1": w_j1,
        "oof_weights_j4": w_j4,
        "lgbm_j4_gain_norm": imp_j4,
    }


def compute_causal_ewma_std(dates: pd.Series, errors: np.ndarray, lag_days: int = 2, halflife_days: float = 7.0, damp: float = 0.5, prior_k: float = 2.0) -> np.ndarray:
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


def compute_confidence_gated_analog_ewma(
    dates: pd.Series,
    errors: np.ndarray,
    z_regime: np.ndarray,
    meta: dict,
    topo_info: dict,
    neighbor_err_series: dict,
    halflife_days: float = 12.0,
    sigma: float = 1.75,
    damp: float = 0.62,
) -> np.ndarray:
    n = len(dates)
    adj = np.zeros(n, dtype=np.float64)
    w_eff = np.zeros(n, dtype=np.float64)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    decay = math.log(2.0) / halflife_days
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma * z_regime.shape[1])

    for i in range(n):
        cutoff = dt_arr[i] - 2
        mask = (dt_arr <= cutoff) & (dt_arr >= cutoff - 45)
        if np.any(mask):
            age = (cutoff - dt_arr[mask]).astype(np.float64)
            w = np.exp(-decay * age) * np.exp(-np.sum((z_regime[mask] - z_regime[i]) ** 2, axis=1) * inv_2sig2)
            w_sum = float(np.sum(w))
            w_eff[i] = w_sum
            if w_sum > 1e-6:
                ewma = float(np.sum(w * np.clip(errors[mask], -9.0, 9.0)) / (w_sum + 2.0))
                adj[i] = damp * np.clip(ewma, -5.5, 5.5)

    near_list = [(d, el, nid) for d, el, nid in topo_info["nearest"][:5] if nid in neighbor_err_series]
    if not near_list:
        return adj

    el0 = float(meta.get("elev_ft", 5000))
    dec_nb = math.log(2.0) / 10.0
    out = adj.copy()
    for i in range(n):
        if w_eff[i] >= 2.8:
            continue
        alpha_nb = 0.40 * max(0.0, 1.0 - (w_eff[i] / 2.8))
        cutoff = dt_arr[i] - 2
        num, den = 0.0, 0.0
        for dist_km, el_n, nid in near_list:
            n_dt, n_err = neighbor_err_series[nid]
            mask = (n_dt <= cutoff) & (n_dt >= cutoff - 18)
            if not np.any(mask):
                continue
            wt = np.exp(-dec_nb * (cutoff - n_dt[mask]).astype(np.float64))
            n_ew = float(np.sum(wt * np.clip(n_err[mask], -7.0, 7.0)) / (np.sum(wt) + 2.5))
            ws = math.exp(-dist_km / 45.0) * math.exp(-abs(el_n - el0) / 1600.0)
            num += ws * n_ew
            den += ws
        if den > 1e-4:
            out[i] = (1.0 - alpha_nb) * adj[i] + alpha_nb * (0.50 * np.clip(num / den, -4.5, 4.5))
    return out


def compute_oof_tuned_multiscale_ewma(
    dates: pd.Series,
    y_all: np.ndarray,
    pred_full: np.ndarray,
    pred_oof_safe: np.ndarray,
    idx_oof: np.ndarray,
    z_regime: np.ndarray,
    meta: dict,
    topo_info: dict,
    neighbor_err_series: dict,
) -> np.ndarray:
    """
    Learns station-specific EWMA damping & timescale blend strictly on genuine OOF residuals (idx_oof),
    preventing over-damping at persistent valleys or over-chasing noise when Causal Memory Trees already captured drift!
    """
    err_oof_safe = y_all - pred_oof_safe
    err_eval = y_all - pred_full
    # Before holdout, use OOF-safe errors; in holdout, use actual live model errors (100% causal!)
    err_stream = err_eval.copy()
    if len(idx_oof) > 0:
        err_stream[idx_oof] = err_oof_safe[idx_oof]

    b_fast = compute_confidence_gated_analog_ewma(dates, err_stream, z_regime, meta, topo_info, neighbor_err_series, halflife_days=7.0, sigma=1.45, damp=1.0)
    b_med = compute_confidence_gated_analog_ewma(dates, err_stream, z_regime, meta, topo_info, neighbor_err_series, halflife_days=14.0, sigma=1.85, damp=1.0)
    b_slow = compute_confidence_gated_analog_ewma(dates, err_stream, z_regime, meta, topo_info, neighbor_err_series, halflife_days=28.0, sigma=2.50, damp=1.0)
    B = np.column_stack([b_fast, b_med, b_slow])

    prior_w = np.array([0.15, 0.35, 0.05], dtype=np.float64)
    if len(idx_oof) >= 80:
        target_r = err_oof_safe[idx_oof]
        B_sub = B[idx_oof]
        res = minimize(
            lambda w: float(np.mean(np.abs(target_r - B_sub @ w)) + 0.08 * np.sum((w - prior_w) ** 2)),
            x0=prior_w,
            bounds=[(0.0, 0.55)] * 3,
            constraints={"type": "ineq", "fun": lambda w: 0.75 - np.sum(w)},
            method="SLSQP",
        )
        w_use = np.clip(res.x, 0.0, 0.55)
    else:
        w_use = prior_w

    return np.clip(B @ w_use, -5.5, 5.5)


def build_kind_report(station_slots: dict, eval_ids: list, all_meta: dict, kind: str, imp_accum: list, w_j1_accum: list, w_j4_accum: list) -> dict:
    stn_records = []
    for sid in eval_ids:
        slots = [v for v in station_slots.get(sid, {}).values() if v["kind"] == kind]
        if not slots:
            continue
        obs_l, raw_l, cool_l, pci_l, day2_l = [], [], [], [], []
        m_preds = {m: [] for m in METHOD_NAMES}
        for sl in slots:
            obs_l.append(sl["y_te"])
            raw_l.append(sl["raw_te"])
            cool_l.append(sl["cool_te"])
            pci_l.append(sl["pci_te"])
            day2_l.append(np.full(len(sl["y_te"]), sl["is_day2"], dtype=bool))
            for m in METHOD_NAMES:
                m_preds[m].append(sl["preds_te"][m])

        y = np.concatenate(obs_l)
        raw = np.concatenate(raw_l)
        cool = np.concatenate(cool_l)
        pci = np.concatenate(pci_l)
        day2 = np.concatenate(day2_l)
        change_mask = pci >= np.percentile(pci, 75)
        err_map = {m: (np.concatenate(m_preds[m]) - y) for m in METHOD_NAMES}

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
        })

    if not stn_records:
        return {}

    g_raw = np.concatenate([r["raw_err"] for r in stn_records])
    g_cool = np.concatenate([r["cool"] for r in stn_records])
    g_change = np.concatenate([r["change"] for r in stn_records])
    g_day2 = np.concatenate([r["day2"] for r in stn_records])

    r6_mae = float(np.mean(np.abs(np.concatenate([r["err_map"]["R6_super_mos_current"] for r in stn_records]))))
    i3_mae = float(np.mean(np.abs(np.concatenate([r["err_map"]["I3_iter2_winner_ref"] for r in stn_records]))))

    leaderboard = []
    for m in METHOD_NAMES:
        ge = np.concatenate([r["err_map"][m] for r in stn_records])
        mae = float(np.mean(np.abs(ge)))
        wins_r6 = sum(1 for r in stn_records if np.mean(np.abs(r["err_map"][m])) < np.mean(np.abs(r["err_map"]["R6_super_mos_current"])))
        wins_i3 = sum(1 for r in stn_records if np.mean(np.abs(r["err_map"][m])) < np.mean(np.abs(r["err_map"]["I3_iter2_winner_ref"])))
        leaderboard.append({
            "method": m,
            "mae": round(mae, 3),
            "delta_vs_R6": round(mae - r6_mae, 3),
            "delta_vs_I3": round(mae - i3_mae, 3),
            "persist_mae": round(float(np.mean(np.abs(ge[~g_change]))), 3),
            "change_mae": round(float(np.mean(np.abs(ge[g_change]))), 3),
            "day1_mae": round(float(np.mean(np.abs(ge[~g_day2]))), 3) if np.any(~g_day2) else None,
            "day2_mae": round(float(np.mean(np.abs(ge[g_day2]))), 3) if np.any(g_day2) else None,
            "cool_mae": round(float(np.mean(np.abs(ge[g_cool]))), 3),
            "warm_mae": round(float(np.mean(np.abs(ge[~g_cool]))), 3),
            "rmse": round(float(np.sqrt(np.mean(ge ** 2))), 3),
            "p95_abs_err": round(float(np.percentile(np.abs(ge), 95)), 2),
            "win_rate_vs_R6_pct": round(100.0 * wins_r6 / len(stn_records), 1),
            "win_rate_vs_I3_pct": round(100.0 * wins_i3 / len(stn_records), 1),
        })
    leaderboard.sort(key=lambda x: x["mae"])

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
            "R6": round(m_r6, 3),
            "I3_ref": round(float(np.mean(np.abs(r["err_map"]["I3_iter2_winner_ref"]))), 3),
            "J1_oof": round(float(np.mean(np.abs(r["err_map"]["J1_leakfree_oof_mm"]))), 3),
            "J2_s82": round(float(np.mean(np.abs(r["err_map"]["J2_super82_gefs_ifs"]))), 3),
            "J3_tuk": round(float(np.mean(np.abs(r["err_map"]["J3_tukey_quantile_peers"]))), 3),
            "J4_mem": round(float(np.mean(np.abs(r["err_map"]["J4_causal_memory_trees"]))), 3),
            "J5_sw": round(float(np.mean(np.abs(r["err_map"]["J5_regime_switched_hyper"]))), 3),
            "best_delta_vs_R6": round(m_best - m_r6, 3),
        })
    stn_rows.sort(key=lambda x: x["best_delta_vs_R6"])

    top_features = []
    if imp_accum:
        mean_imp = np.mean(np.vstack(imp_accum), axis=0)
        order = np.argsort(mean_imp)[::-1][:24]
        top_features = [{"feature": FULL_J4_COLS[idx], "gain_pct": round(float(100.0 * mean_imp[idx]), 2)} for idx in order]

    w_j1_mean, w_j4_mean = {}, {}
    if w_j1_accum:
        for lbl, v in zip(["robust_linear", "lightgbm_l1", "catboost_l1", "regional_pooled_leakfree", "analog_twin"], np.mean(np.vstack(w_j1_accum), axis=0)):
            w_j1_mean[lbl] = round(float(v), 3)
    if w_j4_accum:
        for lbl, v in zip(["robust_linear", "lightgbm_l1", "catboost_l1", "regional_pooled_leakfree", "analog_twin", "tukey_quantile_gbdt", "global_peer_mos"], np.mean(np.vstack(w_j4_accum), axis=0)):
            w_j4_mean[lbl] = round(float(v), 3)

    return {
        "stations_evaluated": len(stn_records),
        "total_holdout_forecasts": int(len(g_raw)),
        "raw_hrrr_pooled_mae": round(float(np.mean(np.abs(g_raw))), 3),
        "best_method": best_method,
        "leakfree_oof_weights_J1": w_j1_mean,
        "leakfree_oof_weights_J4": w_j4_mean,
        "leaderboard": leaderboard,
        "top_24_j4_features_lgbm_gain": top_features,
        "stations_detail": stn_rows,
    }


def main():
    t_start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-stations", action="store_true", help="Evaluate all 180 stations.")
    parser.add_argument("--stations", default="", help="Optional comma-separated station IDs.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    args = parser.parse_args()

    os.makedirs(MM_CACHE_DIR, exist_ok=True)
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
    print(f"Hyper MOS Iteration 3: {len(eval_ids)} target stations ({len(context_ids)} context stations, 0 Synoptic/IEM API calls)")

    print("1/4 Loading Cached GFS + IFS ENS & Caching 31-Member NOAA GEFS 0.25° (82-Member Super-Ensemble)...")
    gfs_cache = ensure_gfs_archive_cache(all_meta)
    ifs_cache = ensure_ifs_ens_archive_cache(all_meta)
    gefs_cache = ensure_gefs_ens_archive_cache(all_meta)
    print(
        f"  GFS runs: {gfs_cache.get('runs_cached', 0)} | "
        f"IFS 51-mem runs: {ifs_cache.get('runs_cached', 0)} | "
        f"GEFS 31-mem runs: {gefs_cache.get('runs_cached', 0)}"
    )

    extracted_store = {}
    extract_tasks = [(sid, all_meta[sid]) for sid in context_ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(extract_station_data_worker, t): t[0] for t in extract_tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="2/4 Restoring Bounded HRRR v3 Caches", unit="stn"):
            res = fut.result()
            if res:
                extracted_store[res["sid"]] = res

    eval_ids = [sid for sid in eval_ids if sid in extracted_store]
    station_slots = {sid: {} for sid in eval_ids}
    imp_by_kind = {"min": [], "max": []}
    wj1_by_kind = {"min": [], "max": []}
    wj4_by_kind = {"min": [], "max": []}

    all_slot_specs = [(cyc, period, f"{cyc}_{period['key']}") for cyc, periods in CYCLE_PERIODS.items() for period in periods]

    pbar_slots = tqdm(all_slot_specs, desc="3/4 Fitting Leak-Free 82-Member Super-Ensemble & Memory Stacks", unit="slot")
    for cyc, period, slot_key in pbar_slots:
        pbar_slots.set_postfix_str(slot_key)
        kind = period["kind"]
        is_day2 = period["key"].endswith("_2")

        slot_dfs, split_indices, holdout_start_dates = {}, {}, []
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
            df_s = add_static_pooled_cols(df_s, bundle["meta"], topo[sid])
            df_s = attach_multimodel_super82_features(df_s, sid, period, sp_idx, gfs_cache, ifs_cache, gefs_cache)
            df_s = attach_causal_error_memory_features(df_s, sp_idx)
            slot_dfs[sid] = df_s
            split_indices[sid] = sp_idx

        eval_in_slot = [sid for sid in eval_ids if sid in slot_dfs]
        if not eval_in_slot:
            continue

        global_cutoff = min(holdout_start_dates)
        reg_i2_full, reg_i2_oof, fold_cutoffs, _ = fit_regional_pooled_with_oof(slot_dfs, ITER2_MM_COLS + STATIC_POOLED_COLS, eval_in_slot, global_cutoff, args.workers)
        reg_s82_full, reg_s82_oof, _, _ = fit_regional_pooled_with_oof(slot_dfs, SUPER82_COLS + STATIC_POOLED_COLS, eval_in_slot, global_cutoff, args.workers)
        reg_j4_full, reg_j4_oof, _, nb_err_j4 = fit_regional_pooled_with_oof(slot_dfs, FULL_J4_COLS + STATIC_POOLED_COLS, eval_in_slot, global_cutoff, args.workers)

        fit_tasks = [
            (
                sid, slot_key, slot_dfs[sid], split_indices[sid], fold_cutoffs,
                reg_i2_full[sid], reg_i2_oof[sid],
                reg_s82_full[sid], reg_s82_oof[sid],
                reg_j4_full[sid], reg_j4_oof[sid],
            )
            for sid in eval_in_slot
        ]
        slot_results = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(fit_station_iter3_worker, fit_tasks):
                slot_results[res["sid"]] = res
                imp_by_kind[kind].append(res["lgbm_j4_gain_norm"])
                wj1_by_kind[kind].append(res["oof_weights_j1"])
                wj4_by_kind[kind].append(res["oof_weights_j4"])
                dt_int = res["verify_dates"].values.astype("datetime64[D]").astype(np.int64)
                nb_err_j4[res["sid"]] = (dt_int, res["y_all"] - res["pred_j4_base"])

        for sid, res in slot_results.items():
            sp = res["split_idx"]
            v_dates = res["verify_dates"]
            y_all = res["y_all"]
            z_reg = res["z_regime_all"]
            meta_s = all_meta[sid]
            topo_s = topo[sid]

            adj_r6 = compute_causal_ewma_std(v_dates, y_all - res["pred_r5_all"])
            adj_i3 = compute_confidence_gated_analog_ewma(v_dates, y_all - res["pred_i3_base"], z_reg, meta_s, topo_s, nb_err_j4)
            adj_j1 = compute_confidence_gated_analog_ewma(v_dates, y_all - res["pred_j1_base"], z_reg, meta_s, topo_s, nb_err_j4)
            adj_j2 = compute_confidence_gated_analog_ewma(v_dates, y_all - res["pred_j2_base"], z_reg, meta_s, topo_s, nb_err_j4)
            adj_j3 = compute_confidence_gated_analog_ewma(v_dates, y_all - res["pred_j3_base"], z_reg, meta_s, topo_s, nb_err_j4)
            adj_j4 = compute_oof_tuned_multiscale_ewma(v_dates, y_all, res["pred_j4_base"], res["pred_j4_oof_safe"], res["idx_oof"], z_reg, meta_s, topo_s, nb_err_j4)
            adj_j5 = compute_oof_tuned_multiscale_ewma(v_dates, y_all, res["pred_j5_base"], res["pred_j5_oof_safe"], res["idx_oof"], z_reg, meta_s, topo_s, nb_err_j4)

            preds_te = {
                "M0_original_ols": res["pred_m0_te"],
                "R6_super_mos_current": (res["pred_r5_all"] + adj_r6)[sp:],
                "I3_iter2_winner_ref": (res["pred_i3_base"] + adj_i3)[sp:],
                "J1_leakfree_oof_mm": (res["pred_j1_base"] + adj_j1)[sp:],
                "J2_super82_gefs_ifs": (res["pred_j2_base"] + adj_j2)[sp:],
                "J3_tukey_quantile_peers": (res["pred_j3_base"] + adj_j3)[sp:],
                "J4_causal_memory_trees": (res["pred_j4_base"] + adj_j4)[sp:],
                "J5_regime_switched_hyper": (res["pred_j5_base"] + adj_j5)[sp:],
            }

            station_slots[sid][slot_key] = {
                "kind": kind,
                "is_day2": is_day2,
                "y_te": y_all[sp:],
                "raw_te": res["raw_all"][sp:],
                "cool_te": v_dates.iloc[sp:].dt.month.isin([10, 11, 12, 1, 2, 3]).values,
                "pci_te": res["pci_all"][sp:],
                "preds_te": preds_te,
            }

    print("4/4 Building Iteration 3 82-Member Super-Ensemble Verification Report...")
    min_report = build_kind_report(station_slots, eval_ids, all_meta, "min", imp_by_kind["min"], wj1_by_kind["min"], wj4_by_kind["min"])
    max_report = build_kind_report(station_slots, eval_ids, all_meta, "max", imp_by_kind["max"], wj1_by_kind["max"], wj4_by_kind["max"])

    for label, rep in (("MIN T (MORNING LOWS)", min_report), ("MAX T (AFTERNOON HIGHS)", max_report)):
        if not rep:
            continue
        print(f"\n=== HYPER MOS ITERATION 3: {label} ({rep['stations_evaluated']} stns | Raw: {rep['raw_hrrr_pooled_mae']:.3f}°) ===")
        print(f"{'Method':25s} | {'MAE':6s} | {'ΔvsR6':6s} | {'ΔvsI3':6s} | {'Persist':7s} | {'Change':7s} | {'Day1':6s} | {'Day2':6s} | {'RMSE':6s} | {'WinI3%':6s}")
        print("-" * 114)
        for row in rep["leaderboard"]:
            d1 = f"{row['day1_mae']:5.3f}°" if row["day1_mae"] is not None else "  --  "
            d2 = f"{row['day2_mae']:5.3f}°" if row["day2_mae"] is not None else "  --  "
            print(
                f"{row['method']:25s} | {row['mae']:5.3f}° | {row['delta_vs_R6']:+5.3f}° | {row['delta_vs_I3']:+5.3f}° | "
                f"{row['persist_mae']:6.3f}° | {row['change_mae']:6.3f}° | {d1} | {d2} | "
                f"{row['rmse']:5.3f}° | {row['win_rate_vs_I3_pct']:5.1f}%"
            )

    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "iteration": "hyper_mos_iter_3_super82_memory",
        "runtime_seconds": round(time.time() - t_start, 1),
        "multimodel_cache_summary": {
            "gfs_025": {"available": gfs_cache.get("available"), "runs_cached": gfs_cache.get("runs_cached")},
            "ifs_ens_025": {"available": ifs_cache.get("available"), "runs_cached": ifs_cache.get("runs_cached")},
            "gefs_ens_025": {"available": gefs_cache.get("available"), "runs_cached": gefs_cache.get("runs_cached")},
        },
        "min_t": min_report,
        "max_t": max_report,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Hyper MOS Iteration 3 report to {RESULTS_FILE} in {out['runtime_seconds']}s.")


if __name__ == "__main__":
    main()
