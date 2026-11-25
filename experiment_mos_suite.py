"""
experiment_mos_suite.py — Hyper MOS Iteration 2: Multi-Model (HRRR + GFS 0.25 + 51-Member ECMWF IFS ENS)
& Operational Timing Benchmark (T+1:45 vs T+4:15)

Fixes all 4 Iteration 1 diagnostics:
  1. Strict physical bounds + [P0.2, P99.8] winsorization on linear inputs (eliminates Max T RMSE spikes).
  2. Per-station Out-of-Fold (OOF) L1-Simplex Stacking (protects canyon microclimates like Phantom Ranch).
  3. Confidence-Gated Spatial Neighbor EWMA (only borrows neighbor bias when local obs are sparse/lagging).
  4. Caches extracted HRRR features + year-chunked GFS & ECMWF IFS Ensemble arrays in multimodel_cache/.

Zero Synoptic/IEM API calls. Outputs mos_experiment_results.json.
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

# Northern Arizona bounding box (covers all 180 stations with margin)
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

MM_EXTRA_COLS = [
    "gfs_bc_diff_hrrr",
    "gfs_win_rh_diff",
    "gfs_tcdc_diff",
    "gfs_h500_diff",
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
FULL_MM_COLS = HRRR_HYPER_COLS + MM_EXTRA_COLS

STATIC_POOLED_COLS = [
    "stn_elev_kft",
    "stn_lat",
    "stn_lon",
    "stn_elev_rel_reg",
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
    "H5_iter1_winner_ref",
    "I1_hrrr_v3_oof_clean",
    "I2_multimodel_T145",
    "I3_multimodel_T415",
    "I4_spread_gated_meta",
    "I5_hyper_dual_ewma",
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
    """Strict physical range filter preventing corrupt GRIB/Zarr fill pixels from contaminating features."""
    if arr is None:
        return default
    idx = fh - 1
    if 0 <= idx < len(arr):
        v = float(arr[idx])
        if not np.isnan(v) and lo <= v <= hi:
            return v
    return default


def sanitize_base_feats(feats: dict) -> dict:
    """Clamps base HRRR predictors to physical atmospheric bounds to prevent corrupt-pixel linear blowups."""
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
    """Physically bounded intra-window trajectory, extreme-hour conditions, synoptic tendencies, & pre-window state."""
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
    """Loads or builds cached per-station bounded HRRR v3 DataFrames + gap-free grid summaries."""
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
# MULTI-MODEL CLOUD ARCHIVE INGESTION & INCREMENTAL CACHING (GFS + ECMWF IFS ENS)
# ==============================================================================
def _resolve_az_spatial_slice(ds, all_meta: dict) -> tuple:
    """Resolves Northern AZ bounding-box integer indices and maps every station to its nearest 0.25-deg pixel."""
    lats = np.asarray(ds["latitude"].values, dtype=np.float64)
    lons_raw = np.asarray(ds["longitude"].values, dtype=np.float64)
    lons_180 = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)

    lat_idx = np.flatnonzero((lats >= AZ_LAT_MIN) & (lats <= AZ_LAT_MAX))
    lon_idx = np.flatnonzero((lons_180 >= AZ_LON_MIN) & (lons_180 <= AZ_LON_MAX))

    sub_lats = lats[lat_idx]
    sub_lons = lons_180[lon_idx]

    # Map each station to (local_iy, local_ix) and deduplicate unique grid cells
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
    """Incrementally caches NOAA GFS 0.25-deg forecasts (2021-05-01..present) by calendar year in multimodel_cache/."""
    gfs_dir = os.path.join(MM_CACHE_DIR, "gfs_025_v1")
    os.makedirs(gfs_dir, exist_ok=True)
    meta_status = {"available": False, "runs_cached": 0, "vars": []}

    try:
        ds = dynamical_catalog.open("noaa-gfs-forecast", chunks=None)
    except Exception as exc:
        print(f"  [!] Could not open noaa-gfs-forecast catalog ({exc}); checking local cache only.")
        ds = None

    if ds is not None:
        lat_idx, lon_idx, cy, cx, stn_to_uid = _resolve_az_spatial_slice(ds, all_meta)
        with open(os.path.join(gfs_dir, "stn_map.json"), "w") as f:
            json.dump(stn_to_uid, f)

        lead_hrs_all = np.round(pd.to_timedelta(ds["lead_time"].values).total_seconds() / 3600.0).astype(int)
        lead_sel = np.flatnonzero((lead_hrs_all >= 0) & (lead_hrs_all <= 42))
        sel_lead_hrs = lead_hrs_all[lead_sel]

        init_pd = pd.to_datetime(ds["init_time"].values)
        init_pd = init_pd[init_pd <= pd.Timestamp(max_date_str + "T23:59:59")]
        n_valid_inits = len(init_pd)

        cand_vars = {
            "t2m": "temperature_2m",
            "rh2m": "relative_humidity_2m",
            "tcc": "total_cloud_cover_atmosphere",
            "h500": "geopotential_height_500hpa",
        }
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
                    if yr < cur_year or len(existing["init_ns"]) >= len(yr_mask) - 8:
                        continue
                except Exception:
                    pass

            print(f"  [GFS Cache] Fetching Northern AZ GFS 0.25° year {yr} ({len(yr_mask)} runs across {len(avail_vars)} vars)...")
            n_yr = len(yr_mask)
            n_cells = len(cy)
            n_leads = len(lead_sel)
            yr_arrays = {short: np.full((n_yr, n_cells, n_leads), np.nan, dtype=np.float16) for short in avail_vars}

            batch_sz = 160
            for b0 in tqdm(range(0, n_yr, batch_sz), desc=f"GFS {yr}", leave=False):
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
                    elif short == "h500":
                        pts = np.where((pts < 4500.0) | (pts > 6300.0), np.nan, pts)
                    yr_arrays[short][b0 : b0 + len(b_idx)] = pts.astype(np.float16)

            np.savez_compressed(
                yr_file,
                init_ns=init_pd[yr_mask].values.astype("datetime64[ns]").astype(np.int64),
                lead_hrs=sel_lead_hrs.astype(np.int16),
                **yr_arrays,
            )

    map_path = os.path.join(gfs_dir, "stn_map.json")
    yr_files = sorted(f for f in os.listdir(gfs_dir) if f.startswith("gfs_") and f.endswith(".npz"))
    if not os.path.exists(map_path) or not yr_files:
        return meta_status

    with open(map_path, "r") as f:
        stn_to_uid = json.load(f)

    init_list, arrays_by_k = [], {}
    lead_hrs = None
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
    """Incrementally caches 51-Member ECMWF IFS Ensemble 0.25° (2020-12-01..present) by year in multimodel_cache/."""
    ifs_dir = os.path.join(MM_CACHE_DIR, "ifs_ens_025_v1")
    os.makedirs(ifs_dir, exist_ok=True)
    meta_status = {"available": False, "runs_cached": 0, "vars": []}

    try:
        ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree", chunks=None)
    except Exception as exc:
        print(f"  [!] Could not open ecmwf-ifs-ens catalog ({exc}); checking local cache only.")
        ds = None

    if ds is not None:
        lat_idx, lon_idx, cy, cx, stn_to_uid = _resolve_az_spatial_slice(ds, all_meta)
        with open(os.path.join(ifs_dir, "stn_map.json"), "w") as f:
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

        # Determine dimension order of temperature_2m (init_time, lead_time, ensemble_member, lat, lon)
        t_dims = list(ds["temperature_2m"].dims)
        mem_axis_3d = t_dims.index("ensemble_member")  # after slicing lat/lon -> (init, lead, member, cell) or (init, member, lead, cell)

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
                    if yr < cur_year or len(existing["init_ns"]) >= len(yr_global_idx) - 3:
                        continue
                except Exception:
                    pass

            print(f"  [ECMWF IFS ENS Cache] Fetching 51-member IFS 0.25° year {yr} ({len(yr_global_idx)} daily 00Z runs)...")
            n_yr = len(yr_global_idx)
            n_cells = len(cy)
            n_leads = len(lead_sel)

            # Store 3-hourly ensemble quantile & spread summaries + all 51 members reduced per step
            # Saving [mean, ctrl, std, p10, p50, p90] at each 3h step keeps cache tiny (~8 MB/yr) & fast!
            t_stats = np.full((n_yr, n_cells, n_leads, 6), np.nan, dtype=np.float16)
            h500_stats = np.full((n_yr, n_cells, n_leads, 2), np.nan, dtype=np.float16)

            batch_sz = 45
            sl_lat = slice(int(lat_idx[0]), int(lat_idx[-1]) + 1)
            sl_lon = slice(int(lon_idx[0]), int(lon_idx[-1]) + 1)
            sl_lead = slice(int(lead_sel[0]), int(lead_sel[-1]) + 1)

            for b0 in tqdm(range(0, n_yr, batch_sz), desc=f"IFS ENS {yr}", leave=False):
                b_idx = yr_global_idx[b0 : b0 + batch_sz]
                sl_init = slice(int(b_idx[0]), int(b_idx[-1]) + 1)

                da_t = ds["temperature_2m"].isel(init_time=sl_init, lead_time=sl_lead, latitude=sl_lat, longitude=sl_lon)
                # Ensure explicit dimension order: (init_time, lead_time, ensemble_member, latitude, longitude)
                arr_t = da_t.transpose("init_time", "lead_time", "ensemble_member", "latitude", "longitude").to_numpy()
                pts_t = _to_fahrenheit_auto(arr_t[:, :, :, cy, cx].astype(np.float32), t_units)  # (B, L, M, C)
                pts_t = np.transpose(pts_t, (0, 3, 1, 2))  # (B, C, L, M)

                t_mean = np.nanmean(pts_t, axis=-1)
                t_ctrl = pts_t[:, :, :, 0]
                t_std = np.nanstd(pts_t, axis=-1)
                q10, q50, q90 = np.nanpercentile(pts_t, [10, 50, 90], axis=-1)
                t_stats[b0 : b0 + len(b_idx)] = np.stack([t_mean, t_ctrl, t_std, q10, q50, q90], axis=-1).astype(np.float16)

                if has_h500:
                    da_h = ds["geopotential_height_500hpa"].isel(init_time=sl_init, lead_time=sl_lead, latitude=sl_lat, longitude=sl_lon)
                    arr_h = da_h.transpose("init_time", "lead_time", "ensemble_member", "latitude", "longitude").to_numpy()
                    pts_h = arr_h[:, :, :, cy, cx].astype(np.float32)
                    pts_h = np.where((pts_h < 4500.0) | (pts_h > 6300.0), np.nan, pts_h)
                    pts_h = np.transpose(pts_h, (0, 3, 1, 2))
                    h500_stats[b0 : b0 + len(b_idx)] = np.stack([np.nanmean(pts_h, axis=-1), np.nanstd(pts_h, axis=-1)], axis=-1).astype(np.float16)

            np.savez_compressed(
                yr_file,
                init_ns=init_pd_full[yr_global_idx].values.astype("datetime64[ns]").astype(np.int64),
                lead_hrs=sel_lead_hrs.astype(np.int16),
                t_stats=t_stats,
                h500_stats=h500_stats,
            )

    map_path = os.path.join(ifs_dir, "stn_map.json")
    yr_files = sorted(f for f in os.listdir(ifs_dir) if f.startswith("ifs_ens_") and f.endswith(".npz"))
    if not os.path.exists(map_path) or not yr_files:
        return meta_status

    with open(map_path, "r") as f:
        stn_to_uid = json.load(f)

    init_list, t_list, h_list = [], [], []
    lead_hrs = None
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


# ==============================================================================
# MULTI-MODEL FEATURE EXTRACTION & HARMONIC TERRAIN DEBIASING (T+1:45 vs T+4:15)
# ==============================================================================
def _fit_eval_harmonic_bias(doy_all: np.ndarray, raw_diff_all: np.ndarray, valid_mask: np.ndarray, split_idx: int) -> np.ndarray:
    """Fits seasonal terrain/sampling offset (model - HRRR) strictly on [:split_idx] so differences measure pure synoptic anomaly."""
    tr_ok = valid_mask.copy()
    tr_ok[split_idx:] = False
    if np.sum(tr_ok) < 60:
        med = float(np.nanmedian(raw_diff_all[tr_ok])) if np.any(tr_ok) else 0.0
        return np.full(len(doy_all), med, dtype=np.float64)

    ang = 2.0 * math.pi * doy_all / 365.25
    X = np.column_stack([np.ones(len(doy_all)), np.sin(ang), np.cos(ang)])
    w, _, _, _ = np.linalg.lstsq(X[tr_ok], raw_diff_all[tr_ok], rcond=None)
    return X @ w


def attach_multimodel_schedule_features(
    df_p: pd.DataFrame,
    sid: str,
    period: dict,
    split_idx: int,
    gfs_cache: dict,
    ifs_cache: dict,
    schedule_mode: str,
) -> pd.DataFrame:
    """
    Attaches GFS 0.25° and 51-member ECMWF IFS ENS features strictly causally for:
      - schedule_mode == 'T145': GFS from (init_dt - 6h); IFS 00Z from D-1 for 00Z/06Z, D for 12Z/18Z.
      - schedule_mode == 'T415': Same-cycle GFS (init_dt); IFS 00Z from D-1 for 00Z, D for 06Z/12Z/18Z.
    """
    n = len(df_p)
    fhrs = period["fhrs"]
    kind = period["kind"]
    inits = df_p["init_dt"].tolist()
    hrrr_ext = df_p["hrrr_ext_t"].values.astype(np.float64)
    hrrr_rh = df_p["hrrr_win_rh"].values.astype(np.float64)
    hrrr_tcdc = df_p["hrrr_tcdc"].values.astype(np.float64)
    hrrr_h500 = df_p["hrrr_hgt_500"].values.astype(np.float64)
    doy_all = df_p["verify_date"].dt.dayofyear.values.astype(np.float64)

    # 1. Extract NOAA GFS 0.25° across exact valid UTC hours
    gfs_ext = np.full(n, np.nan, dtype=np.float64)
    gfs_swing = np.zeros(n, dtype=np.float64)
    gfs_rh = np.full(n, np.nan, dtype=np.float64)
    gfs_tcc = np.full(n, np.nan, dtype=np.float64)
    gfs_h500 = np.full(n, np.nan, dtype=np.float64)

    if gfs_cache.get("available") and sid in gfs_cache["stn_to_uid"]:
        uid = int(gfs_cache["stn_to_uid"][sid])
        r_map = gfs_cache["run_to_idx"]
        l_map = gfs_cache["lead_to_pos"]
        arr_t = gfs_cache["arrays"].get("t2m")
        arr_rh = gfs_cache["arrays"].get("rh2m")
        arr_tcc = gfs_cache["arrays"].get("tcc")
        arr_h5 = gfs_cache["arrays"].get("h500")

        gfs_lag_hrs = 0 if schedule_mode == "T415" else 6

        for i, init_dt in enumerate(inits):
            g_init = init_dt - datetime.timedelta(hours=gfs_lag_hrs)
            r_idx = r_map.get(g_init)
            # Fallback to prior GFS cycle if same-cycle missing
            if r_idx is None and gfs_lag_hrs == 0:
                g_init = init_dt - datetime.timedelta(hours=6)
                r_idx = r_map.get(g_init)
                lag_use = 6
            else:
                lag_use = gfs_lag_hrs
            if r_idx is None:
                continue

            pos_list = [l_map[fh + lag_use] for fh in fhrs if (fh + lag_use) in l_map]
            if not pos_list or arr_t is None:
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
            if arr_h5 is not None:
                v = arr_h5[r_idx, uid, pos_list].astype(np.float64)
                if np.any(np.isfinite(v)):
                    gfs_h500[i] = float(np.nanmean(v))

    # 2. Extract 51-Member ECMWF IFS Ensemble across valid UTC window
    ifs_mean_ext = np.full(n, np.nan, dtype=np.float64)
    ifs_ctrl_ext = np.full(n, np.nan, dtype=np.float64)
    ifs_std_t = np.full(n, np.nan, dtype=np.float64)
    ifs_p10_ext = np.full(n, np.nan, dtype=np.float64)
    ifs_p90_ext = np.full(n, np.nan, dtype=np.float64)
    ifs_h500_m = np.full(n, np.nan, dtype=np.float64)
    ifs_h500_sd = np.full(n, np.nan, dtype=np.float64)

    if ifs_cache.get("available") and sid in ifs_cache["stn_to_uid"]:
        uid = int(ifs_cache["stn_to_uid"][sid])
        r_map = ifs_cache["run_to_idx"]
        l_map = ifs_cache["lead_to_pos"]
        t_stats = ifs_cache["t_stats"]
        h_stats = ifs_cache["h500_stats"]

        for i, init_dt in enumerate(inits):
            hr = init_dt.hour
            # Operational arrival causality: 00Z IFS ENS arrives ~07:45-08:00 UTC
            if schedule_mode == "T145":
                day_back = 1 if hr in (0, 6) else 0
            else:  # T415: 06Z cycle runs at 10:15 UTC -> 00Z Day D IFS ENS is ready!
                day_back = 1 if hr == 0 else 0

            ifs_init = datetime.datetime(init_dt.year, init_dt.month, init_dt.day, 0) - datetime.timedelta(days=day_back)
            r_idx = r_map.get(ifs_init)
            if r_idx is None and day_back == 0:
                ifs_init = ifs_init - datetime.timedelta(days=1)
                r_idx = r_map.get(ifs_init)
            if r_idx is None:
                continue

            offset_hrs = int(round((init_dt - ifs_init).total_seconds() / 3600.0))
            v_start, v_end = offset_hrs + fhrs[0], offset_hrs + fhrs[-1]
            # Include all 3-hourly IFS steps inside [v_start - 1, v_end + 1]
            pos_list = [pos for lh, pos in l_map.items() if (v_start - 1) <= lh <= (v_end + 1)]
            if not pos_list:
                continue

            # t_stats channels: [0:mean, 1:ctrl, 2:std, 3:p10, 4:p50, 5:p90]
            sl = t_stats[r_idx, uid, pos_list, :].astype(np.float64)  # (K, 6)
            if np.any(np.isfinite(sl[:, 0])):
                ext_idx = int(np.nanargmin(sl[:, 0])) if kind == "min" else int(np.nanargmax(sl[:, 0]))
                ifs_mean_ext[i] = sl[ext_idx, 0]
                ifs_ctrl_ext[i] = float(np.nanmin(sl[:, 1])) if kind == "min" else float(np.nanmax(sl[:, 1]))
                ifs_std_t[i] = float(np.nanmean(sl[:, 2]))
                ifs_p10_ext[i] = sl[ext_idx, 3]
                ifs_p90_ext[i] = sl[ext_idx, 5]

            hsl = h_stats[r_idx, uid, pos_list, :].astype(np.float64)
            if np.any(np.isfinite(hsl[:, 0])):
                ifs_h500_m[i] = float(np.nanmean(hsl[:, 0]))
                ifs_h500_sd[i] = float(np.nanmean(hsl[:, 1]))

    # Harmonic seasonal terrain debiasing (strictly fitted on [:split_idx])
    has_gfs = np.isfinite(gfs_ext)
    has_ifs = np.isfinite(ifs_mean_ext)

    gfs_bias = _fit_eval_harmonic_bias(doy_all, gfs_ext - hrrr_ext, has_gfs, split_idx)
    gfs_bc = np.where(has_gfs, gfs_ext - gfs_bias, hrrr_ext)

    ifs_m_bias = _fit_eval_harmonic_bias(doy_all, ifs_mean_ext - hrrr_ext, has_ifs, split_idx)
    ifs_c_bias = _fit_eval_harmonic_bias(doy_all, ifs_ctrl_ext - hrrr_ext, np.isfinite(ifs_ctrl_ext), split_idx)
    ifs_mean_bc = np.where(has_ifs, ifs_mean_ext - ifs_m_bias, hrrr_ext)
    ifs_ctrl_bc = np.where(np.isfinite(ifs_ctrl_ext), ifs_ctrl_ext - ifs_c_bias, hrrr_ext)
    ifs_p10_bc = np.where(np.isfinite(ifs_p10_ext), ifs_p10_ext - ifs_m_bias, hrrr_ext - 2.5)
    ifs_p90_bc = np.where(np.isfinite(ifs_p90_ext), ifs_p90_ext - ifs_m_bias, hrrr_ext + 2.5)

    out = df_p.copy()
    out["gfs_bc_t"] = gfs_bc
    out["ifs_mean_bc_t"] = ifs_mean_bc
    out["gfs_bc_diff_hrrr"] = np.clip(gfs_bc - hrrr_ext, -25.0, 25.0)
    out["gfs_win_rh_diff"] = np.where(np.isfinite(gfs_rh), np.clip(gfs_rh - hrrr_rh, -80.0, 80.0), 0.0)
    out["gfs_tcdc_diff"] = np.where(np.isfinite(gfs_tcc), np.clip(gfs_tcc - hrrr_tcdc, -100.0, 100.0), 0.0)
    out["gfs_h500_diff"] = np.where(np.isfinite(gfs_h500), np.clip(gfs_h500 - hrrr_h500, -250.0, 250.0), 0.0)
    out["gfs_t_swing"] = np.where(has_gfs, gfs_swing, df_p["hrrr_t_swing"].values)

    out["ifs_mean_bc_diff_hrrr"] = np.clip(ifs_mean_bc - hrrr_ext, -25.0, 25.0)
    out["ifs_ctrl_bc_diff_hrrr"] = np.clip(ifs_ctrl_bc - hrrr_ext, -25.0, 25.0)
    med_std = float(np.nanmedian(ifs_std_t[:split_idx])) if np.any(np.isfinite(ifs_std_t[:split_idx])) else 2.0
    out["ifs_ens_std_t"] = np.where(np.isfinite(ifs_std_t), np.clip(ifs_std_t, 0.1, 20.0), med_std)
    iqr_t = np.clip(ifs_p90_bc - ifs_p10_bc, 0.2, 35.0)
    out["ifs_ens_iqr_t"] = iqr_t
    out["ifs_ens_skew_t"] = np.clip((ifs_p90_bc + ifs_p10_bc - 2.0 * ifs_mean_bc), -15.0, 15.0)
    out["ifs_p10_bc_diff_hrrr"] = np.clip(ifs_p10_bc - hrrr_ext, -30.0, 30.0)
    out["ifs_p90_bc_diff_hrrr"] = np.clip(ifs_p90_bc - hrrr_ext, -30.0, 30.0)
    out["ifs_h500_diff"] = np.where(np.isfinite(ifs_h500_m), np.clip(ifs_h500_m - hrrr_h500, -250.0, 250.0), 0.0)
    out["ifs_h500_std"] = np.where(np.isfinite(ifs_h500_sd), np.clip(ifs_h500_sd, 0.0, 180.0), 15.0)

    cons_t = (hrrr_ext + gfs_bc + ifs_mean_bc) / 3.0
    out["mm_consensus_diff_hrrr"] = np.clip(cons_t - hrrr_ext, -20.0, 20.0)
    out["mm_3way_spread"] = np.std(np.vstack([hrrr_ext, gfs_bc, ifs_mean_bc]), axis=0)
    out["mm_has_gfs"] = has_gfs.astype(np.float64)
    out["mm_has_ifs"] = has_ifs.astype(np.float64)
    return out


# ==============================================================================
# SPATIAL TOPOLOGY, HISTORICAL ANALOG TWINS, OOF SIMPLEX STACKING & EWMA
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


def clean_and_winsorize_xy(df: pd.DataFrame, cols: list, stats: dict = None) -> tuple:
    """Imputes NaNs and clips extreme feature tails to training [P0.2, P99.8] so linear models never spike RMSE."""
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
        # Allow 25% extrapolation headroom on physical extremes while blocking corrupt outliers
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


def fit_l1_simplex_weights(pred_mat_oof: np.ndarray, y_oof: np.ndarray, l2_shrink: float = 0.08) -> np.ndarray:
    """Finds MAE-optimal convex weights (w >= 0, sum(w) = 1) with gentle L2 prior toward core local learners."""
    m = pred_mat_oof.shape[1]
    prior = np.zeros(m, dtype=np.float64)
    prior[: min(3, m)] = 1.0 / min(3, m)

    def loss_fn(w):
        pred = pred_mat_oof @ w
        return float(np.mean(np.abs(y_oof - pred)) + l2_shrink * np.sum((w - prior) ** 2))

    res = minimize(
        loss_fn,
        x0=np.full(m, 1.0 / m),
        bounds=[(0.0, 0.65)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
        options={"maxiter": 120, "ftol": 1e-5},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / max(1e-9, np.sum(w_opt))


def _fit_fast_learners_block(X_tr: np.ndarray, res_tr: np.ndarray, X_eval: np.ndarray) -> tuple:
    """Fits Robust Linear (50/50 Ridge + Huber), L1 LightGBM, and Symmetric L1 CatBoost."""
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
        objective="mae", n_estimators=220, learning_rate=0.035,
        num_leaves=15, max_depth=5, min_child_samples=25,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.72,
        reg_alpha=0.5, reg_lambda=2.5, n_jobs=1, random_state=42, verbose=-1,
    )
    lgbm.fit(X_tr, res_tr)
    p_lgb = lgbm.predict(X_eval)

    cat = CatBoostRegressor(
        loss_function="MAE", iterations=260, learning_rate=0.04,
        depth=5, l2_leaf_reg=4.0, random_seed=42, thread_count=1, verbose=0,
    )
    cat.fit(X_tr, res_tr)
    p_cat = cat.predict(X_eval)

    imp = lgbm.booster_.feature_importance(importance_type="gain").astype(np.float64)
    imp_norm = imp / max(1e-9, np.sum(imp))
    return p_lin, p_lgb, p_cat, imp_norm


def build_oof_stacked_predictions(X_all: np.ndarray, raw_all: np.ndarray, y_all: np.ndarray, reg_res_all: np.ndarray, anen_res_all: np.ndarray, split_idx: int) -> tuple:
    """
    Computes chronological 3-block Out-of-Fold predictions inside [:split_idx] to learn station-specific
    L1-Simplex weights across [RobustLinear, LightGBM, CatBoost, RegionalPooled, AnalogTwin], then fits on full [:split_idx].
    """
    res_tr = y_all[:split_idx] - raw_all[:split_idx]

    # 3 forward-chaining validation blocks inside the second half of training [25%..75%]
    b_edges = [
        int(split_idx * 0.35),
        int(split_idx * 0.55),
        int(split_idx * 0.78),
        split_idx,
    ]
    oof_rows, oof_y = [], []
    for k in range(len(b_edges) - 1):
        tr_end, va_end = b_edges[k], b_edges[k + 1]
        if va_end - tr_end < 30 or tr_end < 120:
            continue
        p_lin_v, p_lgb_v, p_cat_v, _ = _fit_fast_learners_block(X_all[:tr_end], res_tr[:tr_end], X_all[tr_end:va_end])
        raw_v = raw_all[tr_end:va_end]
        cand_v = np.column_stack([
            raw_v + p_lin_v,
            raw_v + p_lgb_v,
            raw_v + p_cat_v,
            raw_v + reg_res_all[tr_end:va_end],
            raw_v + anen_res_all[tr_end:va_end],
        ])
        oof_rows.append(cand_v)
        oof_y.append(y_all[tr_end:va_end])

    p_lin_all, p_lgb_all, p_cat_all, imp_norm = _fit_fast_learners_block(X_all[:split_idx], res_tr, X_all)
    cand_all = np.column_stack([
        raw_all + p_lin_all,
        raw_all + p_lgb_all,
        raw_all + p_cat_all,
        raw_all + reg_res_all,
        raw_all + anen_res_all,
    ])

    if oof_rows:
        w_opt = fit_l1_simplex_weights(np.vstack(oof_rows), np.concatenate(oof_y))
    else:
        w_opt = np.array([0.25, 0.35, 0.35, 0.05, 0.0], dtype=np.float64)

    pred_stacked = cand_all @ w_opt
    return pred_stacked, cand_all, w_opt, imp_norm, np.vstack(oof_rows) if oof_rows else None, b_edges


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


def fit_station_all_variants_worker(task: tuple) -> dict:
    """Worker fitting M0, R5, Iter1-H4, I1 (HRRR OOF), I2 (MM T+1:45), I3 (MM T+4:15), and I4 (Spread-Gated Meta)."""
    sid, slot_key, df_hrrr, df_mm145, df_mm415, split_idx, reg_hrrr_all, reg_mm145_all, reg_mm415_all = task

    tr_df = df_hrrr.iloc[:split_idx]
    te_df = df_hrrr.iloc[split_idx:]
    y_all = df_hrrr["target"].values.astype(np.float64)
    raw_all = df_hrrr["hrrr_ext_t"].values.astype(np.float64)
    res_tr = y_all[:split_idx] - raw_all[:split_idx]
    anen_res_all = df_hrrr["anen_med_res"].values.astype(np.float64)

    # M0: Original OLS
    sel0, wts0 = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)
    pred_m0_te = np.column_stack([np.ones(len(te_df)), te_df[sel0].values]) @ wts0

    # R5: Current Production Super MOS Base (exact reference)
    X_tr_v2, st_v2 = clean_and_winsorize_xy(tr_df, PHYSICS_V2_COLS)
    X_all_v2, _ = clean_and_winsorize_xy(df_hrrr, PHYSICS_V2_COLS, st_v2)
    ridge_v2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25)))
    ridge_v2.fit(X_tr_v2, res_tr)
    gbdt_v2 = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.04, max_iter=160,
        max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
    )
    gbdt_v2.fit(X_tr_v2, res_tr)
    pred_r5_all = raw_all + 0.5 * ridge_v2.predict(X_all_v2) + 0.5 * gbdt_v2.predict(X_all_v2)

    # I1: Clean Bounded HRRR v3 + Spatial + AnEn with Per-Station OOF L1-Simplex Stacking
    X_tr_i1, st_i1 = clean_and_winsorize_xy(tr_df, HRRR_HYPER_COLS)
    X_all_i1, _ = clean_and_winsorize_xy(df_hrrr, HRRR_HYPER_COLS, st_i1)
    pred_i1_base, cand_i1_all, w_i1, _, _, _ = build_oof_stacked_predictions(
        X_all_i1, raw_all, y_all, reg_hrrr_all, anen_res_all, split_idx
    )
    # Fixed Iter-1 style reference (78% local + 22% regional) for apples-to-apples H5 comparison
    pred_h4_ref = 0.78 * (0.30 * cand_i1_all[:, 0] + 0.35 * cand_i1_all[:, 1] + 0.35 * cand_i1_all[:, 2]) + 0.22 * cand_i1_all[:, 3]

    # I2: Multi-Model (HRRR + GFS + 51-Member IFS ENS) under T+1:45 Schedule
    X_tr_145, st_145 = clean_and_winsorize_xy(df_mm145.iloc[:split_idx], FULL_MM_COLS)
    X_all_145, _ = clean_and_winsorize_xy(df_mm145, FULL_MM_COLS, st_145)
    pred_i2_base, _, _, _, _, _ = build_oof_stacked_predictions(
        X_all_145, raw_all, y_all, reg_mm145_all, anen_res_all, split_idx
    )

    # I3: Multi-Model under T+4:15 Synced Schedule
    X_tr_415, st_415 = clean_and_winsorize_xy(df_mm415.iloc[:split_idx], FULL_MM_COLS)
    X_all_415, _ = clean_and_winsorize_xy(df_mm415, FULL_MM_COLS, st_415)
    pred_i3_base, cand_415_all, w_415, imp_mm_norm, oof_415, b_edges = build_oof_stacked_predictions(
        X_all_415, raw_all, y_all, reg_mm415_all, anen_res_all, split_idx
    )

    # I4: Spread & Disagreement Gated Meta-Learner on T+4:15
    # Learns a second-stage Huber meta-adjustment combining I1 (pure 3km HRRR stack), I3 (multi-model stack),
    # and bias-corrected IFS/GFS consensus gated by ensemble spread & synoptic PCI!
    pci_all = compute_pattern_change_index(df_hrrr)
    ifs_bc = df_mm415["ifs_mean_bc_t"].values.astype(np.float64)
    gfs_bc = df_mm415["gfs_bc_t"].values.astype(np.float64)
    mm_spread = df_mm415["mm_3way_spread"].values.astype(np.float64)
    ifs_std = df_mm415["ifs_ens_std_t"].values.astype(np.float64)

    # Calibrate direct GFS & IFS MOS baselines on [:split_idx]
    meta_X_cols = np.column_stack([
        pred_i3_base - pred_i1_base,
        (ifs_bc - pred_i3_base) * np.tanh(pci_all / 2.5),
        (gfs_bc - pred_i3_base) * np.tanh(mm_spread / 4.0),
        (pred_i1_base - pred_i3_base) * df_hrrr["rci_clear_calm"].values.astype(np.float64) * np.exp(-ifs_std / 3.0),
    ])
    # Fit conservative regularized Ridge meta-gate on the last 45% of training where I3 base was out-of-sample-like
    cal_s = int(split_idx * 0.45)
    try:
        meta_gate = RidgeCV(alphas=np.logspace(1, 5, 15))
        meta_gate.fit(meta_X_cols[cal_s:split_idx], y_all[cal_s:split_idx] - pred_i3_base[cal_s:split_idx])
        gate_adj = np.clip(meta_gate.predict(meta_X_cols), -3.5, 3.5)
        pred_i4_base = pred_i3_base + 0.5 * gate_adj
    except Exception:
        pred_i4_base = 0.75 * pred_i3_base + 0.25 * pred_i1_base

    # Standardized regime vector for Analog-EWMA
    reg_tr, st_reg = clean_and_winsorize_xy(tr_df, REGIME_KERNEL_COLS)
    reg_all, _ = clean_and_winsorize_xy(df_hrrr, REGIME_KERNEL_COLS, st_reg)
    r_mu = np.mean(reg_tr, axis=0)
    r_sd = np.where(np.std(reg_tr, axis=0) < 1e-6, 1.0, np.std(reg_tr, axis=0))
    z_regime_all = (reg_all - r_mu) / r_sd

    return {
        "sid": sid,
        "slot_key": slot_key,
        "split_idx": split_idx,
        "verify_dates": df_hrrr["verify_date"],
        "y_all": y_all,
        "raw_all": raw_all,
        "pci_all": pci_all,
        "z_regime_all": z_regime_all,
        "pred_m0_te": pred_m0_te,
        "pred_r5_all": pred_r5_all,
        "pred_h4_ref": pred_h4_ref,
        "pred_i1_base": pred_i1_base,
        "pred_i2_base": pred_i2_base,
        "pred_i3_base": pred_i3_base,
        "pred_i4_base": pred_i4_base,
        "oof_weights_mm": w_415,
        "lgbm_mm_gain_norm": imp_mm_norm,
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


def compute_analog_regime_ewma(dates: pd.Series, errors: np.ndarray, z_regime: np.ndarray, lag_days: int = 2, halflife_days: float = 12.0, sigma: float = 1.75, damp: float = 0.62, prior_k: float = 2.0) -> tuple:
    """Returns (analog_ewma_adj, effective_local_weight_sum) for confidence gating."""
    n = len(dates)
    adj = np.zeros(n, dtype=np.float64)
    w_eff = np.zeros(n, dtype=np.float64)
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
            w = w_time * np.exp(-d2 * inv_2sig2)
            w_sum = float(np.sum(w))
            w_eff[i] = w_sum
            if w_sum > 1e-6:
                ewma = float(np.sum(w * np.clip(errors[mask], -9.0, 9.0)) / (w_sum + prior_k))
                adj[i] = damp * np.clip(ewma, -5.5, 5.5)
    return adj, w_eff


def compute_dual_confidence_gated_ewma(
    dates: pd.Series,
    errors: np.ndarray,
    z_regime: np.ndarray,
    meta: dict,
    topo_info: dict,
    neighbor_err_series: dict,
    include_slow_drift: bool = False,
) -> np.ndarray:
    """
    Combines Analog-Regime EWMA with Confidence-Gated Neighbor Fallback (activates ONLY when local w_eff is sparse,
    protecting airports like KGCN/KPRC while helping lagging COOP sites) + optional 35-day slow seasonal drift.
    """
    fast_adj, w_eff = compute_analog_regime_ewma(dates, errors, z_regime, halflife_days=12.0, sigma=1.75, damp=0.62, prior_k=2.0)

    if include_slow_drift:
        slow_adj, _ = compute_analog_regime_ewma(dates, errors, z_regime, halflife_days=32.0, sigma=2.4, damp=0.22, prior_k=4.0)
        own_adj = np.clip(0.82 * fast_adj + 0.30 * slow_adj, -5.8, 5.8)
    else:
        own_adj = fast_adj

    near_list = [(d, el, nid) for d, el, nid in topo_info["nearest"][:5] if nid in neighbor_err_series]
    if not near_list:
        return own_adj

    n = len(dates)
    dt_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    el0 = float(meta.get("elev_ft", 5000))
    decay = math.log(2.0) / 10.0
    out = own_adj.copy()

    for i in range(n):
        # Strictly confidence-gated: if station already has strong recent analog obs (w_eff >= 2.8), neighbor weight = 0!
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
            age = (cutoff - n_dt[mask]).astype(np.float64)
            wt = np.exp(-decay * age)
            n_ew = float(np.sum(wt * np.clip(n_err[mask], -7.0, 7.0)) / (np.sum(wt) + 2.5))
            ws = math.exp(-dist_km / 45.0) * math.exp(-abs(el_n - el0) / 1600.0)
            num += ws * n_ew
            den += ws
        if den > 1e-4:
            nb_val = 0.50 * np.clip(num / den, -4.5, 4.5)
            out[i] = (1.0 - alpha_nb) * own_adj[i] + alpha_nb * nb_val
    return out


def build_kind_report(station_slots: dict, eval_ids: list, all_meta: dict, kind: str, imp_accum: list, wt_accum: list) -> dict:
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
    h5_mae = float(np.mean(np.abs(np.concatenate([r["err_map"]["H5_iter1_winner_ref"] for r in stn_records]))))

    leaderboard = []
    for m in METHOD_NAMES:
        ge = np.concatenate([r["err_map"][m] for r in stn_records])
        mae = float(np.mean(np.abs(ge)))
        wins_r6 = sum(1 for r in stn_records if np.mean(np.abs(r["err_map"][m])) < np.mean(np.abs(r["err_map"]["R6_super_mos_current"])))
        leaderboard.append({
            "method": m,
            "mae": round(mae, 3),
            "delta_vs_R6": round(mae - r6_mae, 3),
            "delta_vs_H5": round(mae - h5_mae, 3),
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
            "H5_ref": round(float(np.mean(np.abs(r["err_map"]["H5_iter1_winner_ref"]))), 3),
            "I1_hrrr": round(float(np.mean(np.abs(r["err_map"]["I1_hrrr_v3_oof_clean"]))), 3),
            "I2_T145": round(float(np.mean(np.abs(r["err_map"]["I2_multimodel_T145"]))), 3),
            "I3_T415": round(float(np.mean(np.abs(r["err_map"]["I3_multimodel_T415"]))), 3),
            "I4_meta": round(float(np.mean(np.abs(r["err_map"]["I4_spread_gated_meta"]))), 3),
            "I5_dual": round(float(np.mean(np.abs(r["err_map"]["I5_hyper_dual_ewma"]))), 3),
            "best_delta_vs_R6": round(m_best - m_r6, 3),
        })
    stn_rows.sort(key=lambda x: x["best_delta_vs_R6"])

    top_features = []
    if imp_accum:
        mean_imp = np.mean(np.vstack(imp_accum), axis=0)
        order = np.argsort(mean_imp)[::-1][:22]
        top_features = [
            {"feature": FULL_MM_COLS[idx], "gain_pct": round(float(100.0 * mean_imp[idx]), 2)}
            for idx in order
        ]

    mean_oof_w = {}
    if wt_accum:
        mw = np.mean(np.vstack(wt_accum), axis=0)
        for lbl, v in zip(["robust_linear", "lightgbm_l1", "catboost_l1", "regional_pooled", "analog_twin"], mw):
            mean_oof_w[lbl] = round(float(v), 3)

    return {
        "stations_evaluated": len(stn_records),
        "total_holdout_forecasts": int(len(g_raw)),
        "raw_hrrr_pooled_mae": round(float(np.mean(np.abs(g_raw))), 3),
        "best_method": best_method,
        "mean_learned_oof_stack_weights": mean_oof_w,
        "leaderboard": leaderboard,
        "top_22_multimodel_features_lgbm_gain": top_features,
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
    print(f"Hyper MOS Iteration 2: {len(eval_ids)} target stations ({len(context_ids)} context stations, 0 Synoptic/IEM API calls)")

    print("1/4 Building/Loading Multi-Model Cloud Caches (NOAA GFS 0.25° + 51-Member ECMWF IFS ENS 0.25°)...")
    gfs_cache = ensure_gfs_archive_cache(all_meta)
    ifs_cache = ensure_ifs_ens_archive_cache(all_meta)
    print(f"  GFS cached runs: {gfs_cache.get('runs_cached', 0)} | IFS ENS cached runs: {ifs_cache.get('runs_cached', 0)}")

    extracted_store = {}
    extract_tasks = [(sid, all_meta[sid]) for sid in context_ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(extract_station_data_worker, t): t[0] for t in extract_tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="2/4 Loading Bounded HRRR v3 Station Caches", unit="stn"):
            res = fut.result()
            if res:
                extracted_store[res["sid"]] = res

    eval_ids = [sid for sid in eval_ids if sid in extracted_store]
    station_slots = {sid: {} for sid in eval_ids}
    imp_by_kind = {"min": [], "max": []}
    wt_by_kind = {"min": [], "max": []}

    all_slot_specs = [(cyc, period, f"{cyc}_{period['key']}") for cyc, periods in CYCLE_PERIODS.items() for period in periods]
    pooled_hrrr_cols = HRRR_HYPER_COLS + STATIC_POOLED_COLS
    pooled_mm_cols = FULL_MM_COLS + STATIC_POOLED_COLS

    pbar_slots = tqdm(all_slot_specs, desc="3/4 Fitting HRRR vs T+1:45 & T+4:15 Multi-Model Stacks", unit="slot")
    for cyc, period, slot_key in pbar_slots:
        pbar_slots.set_postfix_str(slot_key)
        kind = period["kind"]
        is_day2 = period["key"].endswith("_2")

        slot_hrrr, slot_mm145, slot_mm415, split_indices = {}, {}, {}, {}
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

            slot_hrrr[sid] = df_s
            slot_mm145[sid] = attach_multimodel_schedule_features(df_s, sid, period, sp_idx, gfs_cache, ifs_cache, "T145")
            slot_mm415[sid] = attach_multimodel_schedule_features(df_s, sid, period, sp_idx, gfs_cache, ifs_cache, "T415")
            split_indices[sid] = sp_idx

        eval_in_slot = [sid for sid in eval_ids if sid in slot_hrrr]
        if not eval_in_slot:
            continue

        global_cutoff = min(holdout_start_dates)

        def fit_regional_pooled(slot_dict: dict, cols: list) -> tuple:
            frames = [df_x[df_x["verify_date"] < global_cutoff] for df_x in slot_dict.values() if len(df_x[df_x["verify_date"] < global_cutoff]) >= 100]
            if not frames:
                return {s: np.zeros(len(df_x), dtype=np.float64) for s, df_x in slot_dict.items()}, {}
            big_tr = pd.concat(frames, ignore_index=True)
            X_tr_p, st_p = clean_and_winsorize_xy(big_tr, cols)
            res_p = (big_tr["target"].values - big_tr["hrrr_ext_t"].values).astype(np.float64)
            mdl = LGBMRegressor(
                objective="mae", n_estimators=240, learning_rate=0.04,
                num_leaves=31, max_depth=6, min_child_samples=60,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_lambda=3.0, n_jobs=args.workers, random_state=42, verbose=-1,
            )
            mdl.fit(X_tr_p, res_p)
            preds_out, nb_errs = {}, {}
            for s, df_x in slot_dict.items():
                X_s, _ = clean_and_winsorize_xy(df_x, cols, st_p)
                rp = mdl.predict(X_s)
                preds_out[s] = rp
                if s not in eval_in_slot:
                    dt_int = df_x["verify_date"].values.astype("datetime64[D]").astype(np.int64)
                    nb_errs[s] = (dt_int, df_x["target"].values.astype(np.float64) - (df_x["hrrr_ext_t"].values.astype(np.float64) + rp))
            return preds_out, nb_errs

        reg_hrrr, nb_err_hrrr = fit_regional_pooled(slot_hrrr, pooled_hrrr_cols)
        reg_145, _ = fit_regional_pooled(slot_mm145, pooled_mm_cols)
        reg_415, nb_err_mm = fit_regional_pooled(slot_mm415, pooled_mm_cols)

        fit_tasks = [
            (sid, slot_key, slot_hrrr[sid], slot_mm145[sid], slot_mm415[sid], split_indices[sid], reg_hrrr[sid], reg_145[sid], reg_415[sid])
            for sid in eval_in_slot
        ]
        slot_results = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(fit_station_all_variants_worker, fit_tasks):
                slot_results[res["sid"]] = res
                imp_by_kind[kind].append(res["lgbm_mm_gain_norm"])
                wt_by_kind[kind].append(res["oof_weights_mm"])
                dt_int = res["verify_dates"].values.astype("datetime64[D]").astype(np.int64)
                nb_err_hrrr[res["sid"]] = (dt_int, res["y_all"] - res["pred_i1_base"])
                nb_err_mm[res["sid"]] = (dt_int, res["y_all"] - res["pred_i4_base"])

        for sid, res in slot_results.items():
            sp = res["split_idx"]
            v_dates = res["verify_dates"]
            y_all = res["y_all"]
            z_reg = res["z_regime_all"]
            meta_s = all_meta[sid]
            topo_s = topo[sid]

            adj_r6 = compute_causal_ewma_std(v_dates, y_all - res["pred_r5_all"])
            adj_h5_ref, _ = compute_analog_regime_ewma(v_dates, y_all - res["pred_h4_ref"], z_reg)
            adj_i1 = compute_dual_confidence_gated_ewma(v_dates, y_all - res["pred_i1_base"], z_reg, meta_s, topo_s, nb_err_hrrr, include_slow_drift=False)
            adj_i2 = compute_dual_confidence_gated_ewma(v_dates, y_all - res["pred_i2_base"], z_reg, meta_s, topo_s, nb_err_mm, include_slow_drift=False)
            adj_i3 = compute_dual_confidence_gated_ewma(v_dates, y_all - res["pred_i3_base"], z_reg, meta_s, topo_s, nb_err_mm, include_slow_drift=False)
            adj_i4 = compute_dual_confidence_gated_ewma(v_dates, y_all - res["pred_i4_base"], z_reg, meta_s, topo_s, nb_err_mm, include_slow_drift=False)
            adj_i5 = compute_dual_confidence_gated_ewma(v_dates, y_all - res["pred_i4_base"], z_reg, meta_s, topo_s, nb_err_mm, include_slow_drift=True)

            preds_te = {
                "M0_original_ols": res["pred_m0_te"],
                "R6_super_mos_current": (res["pred_r5_all"] + adj_r6)[sp:],
                "H5_iter1_winner_ref": (res["pred_h4_ref"] + adj_h5_ref)[sp:],
                "I1_hrrr_v3_oof_clean": (res["pred_i1_base"] + adj_i1)[sp:],
                "I2_multimodel_T145": (res["pred_i2_base"] + adj_i2)[sp:],
                "I3_multimodel_T415": (res["pred_i3_base"] + adj_i3)[sp:],
                "I4_spread_gated_meta": (res["pred_i4_base"] + adj_i4)[sp:],
                "I5_hyper_dual_ewma": (res["pred_i4_base"] + adj_i5)[sp:],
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

    print("4/4 Building Multi-Model & Schedule Comparison Report...")
    min_report = build_kind_report(station_slots, eval_ids, all_meta, "min", imp_by_kind["min"], wt_by_kind["min"])
    max_report = build_kind_report(station_slots, eval_ids, all_meta, "max", imp_by_kind["max"], wt_by_kind["max"])

    for label, rep in (("MIN T (MORNING LOWS)", min_report), ("MAX T (AFTERNOON HIGHS)", max_report)):
        if not rep:
            continue
        print(f"\n=== HYPER MOS ITERATION 2: {label} ({rep['stations_evaluated']} stns | Raw: {rep['raw_hrrr_pooled_mae']:.3f}°) ===")
        print(f"{'Method':24s} | {'MAE':6s} | {'ΔvsR6':6s} | {'ΔvsH5':6s} | {'Persist':7s} | {'Change':7s} | {'Day1':6s} | {'Day2':6s} | {'RMSE':6s} | {'WinR6%':6s}")
        print("-" * 112)
        for row in rep["leaderboard"]:
            d1 = f"{row['day1_mae']:5.3f}°" if row["day1_mae"] is not None else "  --  "
            d2 = f"{row['day2_mae']:5.3f}°" if row["day2_mae"] is not None else "  --  "
            print(
                f"{row['method']:24s} | {row['mae']:5.3f}° | {row['delta_vs_R6']:+5.3f}° | {row['delta_vs_H5']:+5.3f}° | "
                f"{row['persist_mae']:6.3f}° | {row['change_mae']:6.3f}° | {d1} | {d2} | "
                f"{row['rmse']:5.3f}° | {row['win_rate_vs_R6_pct']:5.1f}%"
            )

    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "iteration": "hyper_mos_iter_2_multimodel",
        "runtime_seconds": round(time.time() - t_start, 1),
        "multimodel_cache_summary": {
            "gfs_025": {"available": gfs_cache.get("available"), "runs_cached": gfs_cache.get("runs_cached"), "vars": gfs_cache.get("vars")},
            "ifs_ens_025": {"available": ifs_cache.get("available"), "runs_cached": ifs_cache.get("runs_cached"), "vars": ifs_cache.get("vars")},
        },
        "min_t": min_report,
        "max_t": max_report,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Hyper MOS Iteration 2 report to {RESULTS_FILE} in {out['runtime_seconds']}s.")


if __name__ == "__main__":
    main()
