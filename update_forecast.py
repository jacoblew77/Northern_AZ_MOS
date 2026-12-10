"""
update_forecast.py — Operational 6-Hourly Runner: Original + Super + Hyper MOS (J2 Min / J4 Max)
1. Fetches the latest complete synoptic HRRR run (00Z, 06Z, 12Z, 18Z) from AWS S3.
2. Fetches time-matched NBM CONUS 2.5km guidance (+1h cycle: 01Z, 07Z, 13Z, 19Z on AWS S3)
   and official NWS CONUS NDFD MaxT/MinT grids (with hourly Temp fallback only if needed) from
   `s3://noaa-ndfd-pds/wmo/{maxt,mint,temp}/YYYY/MM/DD/` (with live NOAA TGFTP fallback),
   explicitly unflipping GRIB2 boustrophedon row scanning (`alternativeRowScanning=1`, scan mode 80).
3. Anchors NDFD verification to WFO Flagstaff's two daily finalized forecast packages:
     - 12Z & 18Z HRRR-MOS runs -> paired with the finalized ~21:00Z NDFD package (post ~18:30Z update).
     - 00Z & 06Z HRRR-MOS runs -> paired with the finalized ~09:00Z NDFD package (post ~06:30Z update).
   Strictly enforces `cutoff = min(anchor_utc, now_utc)` on live runs so zero future leakage occurs,
   and automatically locks in finalized 09Z/21Z NDFD grids once their anchor timestamps pass.
4. Exports `docs/ndfd_fgz_grid.json`: the exact native 2.5397 km NDFD Lambert Conformal grid cells
   clipped to the official WFO Flagstaff (FGZ) CWA polygon from the most recent completed 09Z/21Z
   NDFD package, complete with exact cell corner coordinates for distortion-free Leaflet rendering.
5. Fetches the matching Northern AZ bounding-box slice of GFS 0.25°, 51-mem IFS ENS,
   and 31-mem GEFS ENS from dynamical.org Icechunk (gracefully degrades if any feed lags).
6. Evaluates Original MOS (OLS), Super MOS (Ridge + L1-GBDT + EWMA), and Hyper MOS
   (J2 82-Member Super-Ensemble on Min T; J4 Causal Error-Memory Stack on Max T).
7. Retains 60 days of verification history and backfills ALL missing systems chronologically
   with a built-in run/time checkpoint so GitHub Actions commits progress cleanly without timeouts.
"""
import argparse
import datetime as _dt
import json
import math as _math
import os

HISTORY_RETENTION_DAYS = 60
BEST_SCHEMA_HALFLIFE_DAYS = 6.0
BEST_SCHEMA_MIN_OBS = 3
BEST_SCHEMA_FLIP_MARGIN_F = 0.15


def _extract_full_rows_for_cycle_kind(cyc_v: dict, kind: str) -> list:
    """Returns deduplicated chronological daily verification rows across the full 60-day history."""
    if not isinstance(cyc_v, dict):
        return []
    full_hist = cyc_v.get(f"{kind}_history_60d")
    if isinstance(full_hist, list) and full_hist:
        return full_hist

    by_date = {}
    pages = cyc_v.get("pages")
    if isinstance(pages, list) and pages:
        for pg in pages:
            if isinstance(pg, dict):
                for r in pg.get(kind, []) or []:
                    if isinstance(r, dict) and r.get("date"):
                        by_date[r["date"]] = r
    else:
        for r in cyc_v.get(kind, []) or []:
            if isinstance(r, dict) and r.get("date"):
                by_date[r["date"]] = r

    return [by_date[d] for d in sorted(by_date)]


def _compute_recency_weighted_mae(rows: list, field: str, ref_date: _dt.date, halflife_days: float = BEST_SCHEMA_HALFLIFE_DAYS) -> tuple:
    """Computes exponentially recency-weighted MAE across completed observations; returns (w_mae, obs_count)."""
    decay = _math.log(2.0) / max(0.5, float(halflife_days))
    w_sum = 0.0
    we_sum = 0.0
    n_obs = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        obs_v = r.get("obs_f")
        fcst_v = r.get(field)
        d_iso = r.get("date")
        if obs_v is None or fcst_v is None or not d_iso:
            continue
        try:
            dt = _dt.date.fromisoformat(str(d_iso))
        except ValueError:
            continue
        age_days = max(0, (ref_date - dt).days)
        w = _math.exp(-decay * float(age_days))
        w_sum += w
        we_sum += w * abs(float(fcst_v) - float(obs_v))
        n_obs += 1

    if n_obs == 0 or w_sum <= 0.0:
        return (None, 0)
    return (we_sum / w_sum, n_obs)


def _infer_ref_date_from_p7d(p7d: dict) -> _dt.date:
    max_dt = None
    for cyc_v in (p7d or {}).values():
        if not isinstance(cyc_v, dict):
            continue
        for kind in ("min", "max"):
            for r in _extract_full_rows_for_cycle_kind(cyc_v, kind):
                d_iso = r.get("date") if isinstance(r, dict) else None
                if d_iso:
                    try:
                        dt = _dt.date.fromisoformat(str(d_iso))
                        if max_dt is None or dt > max_dt:
                            max_dt = dt
                    except ValueError:
                        continue
    return max_dt or _dt.date.today()


def _select_schema_with_margin(scores: dict, incumbent: str = "hyper", margin: float = BEST_SCHEMA_FLIP_MARGIN_F) -> str:
    """Selects lowest-MAE schema while requiring challengers to beat the incumbent ('hyper') by `margin` °F."""
    if not scores:
        return incumbent
    best_sch = min(scores, key=lambda k: scores[k])
    best_val = scores[best_sch]
    if incumbent in scores and best_sch != incumbent:
        if (scores[incumbent] - best_val) < margin:
            return incumbent
    return best_sch


def _pick_best_7d_schema_for_kind(stn_src: dict, synoptic_cycle: str, kind: str, ref_date: _dt.date = None) -> str:
    """
    Returns 'hyper', 'super', or 'original' using recency-weighted MAE (~6d half-life) across
    completed observations in the 60-day history, with minimum-observation fallback across cycles
    and a ~0.15°F flip margin against noisy switching.
    """
    p7d = stn_src.get("past_7d_verification", {}) or {}
    cyc_v = p7d.get(synoptic_cycle, {}) or {}
    if ref_date is None:
        ref_date = _infer_ref_date_from_p7d(p7d)

    schema_specs = (
        ("hyper", "hyper_mos_f", f"{kind}_hyper_wmae", f"{kind}_hyper_mae"),
        ("super", "super_mos_f", f"{kind}_super_wmae", f"{kind}_super_mae"),
        ("original", "mos_f", f"{kind}_mos_wmae", f"{kind}_mos_mae"),
    )

    cyc_rows = _extract_full_rows_for_cycle_kind(cyc_v, kind)
    cyc_scores = {}
    for sch, field, wmae_key, _ in schema_specs:
        pre_w = cyc_v.get(wmae_key)
        pre_n = cyc_v.get(f"{wmae_key}_n")
        if pre_w is not None and pre_n is not None:
            if int(pre_n) >= BEST_SCHEMA_MIN_OBS:
                cyc_scores[sch] = float(pre_w)
        elif cyc_rows:
            w_mae, n_obs = _compute_recency_weighted_mae(cyc_rows, field, ref_date)
            if w_mae is not None and n_obs >= BEST_SCHEMA_MIN_OBS:
                cyc_scores[sch] = float(w_mae)

    if cyc_scores:
        return _select_schema_with_margin(cyc_scores, incumbent="hyper")

    decay = _math.log(2.0) / BEST_SCHEMA_HALFLIFE_DAYS
    pooled_scores = {}
    for sch, field, _, _ in schema_specs:
        w_tot, we_tot, n_tot = 0.0, 0.0, 0
        for cv in p7d.values():
            if not isinstance(cv, dict):
                continue
            for r in _extract_full_rows_for_cycle_kind(cv, kind):
                obs_v = r.get("obs_f")
                fcst_v = r.get(field)
                d_iso = r.get("date")
                if obs_v is None or fcst_v is None or not d_iso:
                    continue
                try:
                    dt = _dt.date.fromisoformat(str(d_iso))
                except ValueError:
                    continue
                age_days = max(0, (ref_date - dt).days)
                w = _math.exp(-decay * float(age_days))
                w_tot += w
                we_tot += w * abs(float(fcst_v) - float(obs_v))
                n_tot += 1
        if n_tot >= BEST_SCHEMA_MIN_OBS and w_tot > 0.0:
            pooled_scores[sch] = we_tot / w_tot

    if pooled_scores:
        return _select_schema_with_margin(pooled_scores, incumbent="hyper")

    fallback_scores = {}
    for sch, _, _, mae_key in schema_specs:
        val = cyc_v.get(mae_key)
        if val is not None:
            fallback_scores[sch] = float(val)
        else:
            vals = [float(cv[mae_key]) for cv in p7d.values() if isinstance(cv, dict) and cv.get(mae_key) is not None]
            if vals:
                fallback_scores[sch] = sum(vals) / len(vals)

    if fallback_scores:
        return _select_schema_with_margin(fallback_scores, incumbent="hyper")

    return "hyper"


def _select_periods_for_schema(stn_src: dict, schema: str, synoptic_cycle: str) -> list:
    models = stn_src.get("models", {}) or {}
    if schema != "best_7d":
        return models.get(schema, {}).get("periods") or stn_src.get("periods", [])

    base_periods = models.get("hyper", {}).get("periods") or stn_src.get("periods", [])
    by_schema_key = {
        sch: {p["key"]: p for p in models.get(sch, {}).get("periods", [])}
        for sch in ("original", "super", "hyper")
    }
    ref_dt = _infer_ref_date_from_p7d(stn_src.get("past_7d_verification", {}) or {})
    best_by_kind = {
        kind: _pick_best_7d_schema_for_kind(stn_src, synoptic_cycle, kind, ref_date=ref_dt)
        for kind in ("min", "max")
    }
    selected = []
    for p in base_periods:
        win_sch = best_by_kind.get(p["kind"], "hyper")
        selected.append(by_schema_key.get(win_sch, {}).get(p["key"], p))
    return selected


def _fast_rebuild_latest(
    all_out_path: str = "docs/all_forecasts.json",
    out_path: str = "docs/latest_forecasts.json",
    control_path: str = "control_stations.json",
) -> None:
    """Rebuilds docs/latest_forecasts.json from docs/all_forecasts.json + control_stations.json without ML/API imports."""
    if not os.path.exists(all_out_path):
        raise FileNotFoundError(f"{all_out_path} not found; run a full forecast update first.")
    with open(all_out_path, "r") as f:
        all_bundle = json.load(f)

    ctrl = {}
    if os.path.exists(control_path):
        with open(control_path, "r") as f:
            ctrl = json.load(f)

    schema = str(ctrl.get("_output_mos_schema", "hyper")).strip().lower()
    if schema not in ("original", "super", "hyper", "best_7d"):
        schema = "hyper"

    synoptic_cycle = str(all_bundle.get("synoptic_cycle", ""))
    all_stations_out = all_bundle.get("stations", {})
    curated = {}
    for city_label, raw_sid in ctrl.items():
        if city_label.startswith("_") or not raw_sid:
            continue
        sid = str(raw_sid).strip().upper()
        if sid not in all_stations_out or sid in curated:
            continue
        stn_src = all_stations_out[sid]
        chosen_periods = _select_periods_for_schema(stn_src, schema, synoptic_cycle)
        clean_periods = [
            {
                "key": p["key"], "kind": p["kind"], "label": p["label"], "fhrs": p["fhrs"],
                "window_desc": p["window_desc"], "verify_date": p["verify_date"],
                "raw_hrrr_f": p["raw_hrrr_f"], "mos_f": p["mos_f"], "mos_eq_f": p["mos_eq_f"],
                "used_raw_fallback": p["used_raw_fallback"], "delta_f": p["delta_f"],
                "holdout_mos_mae": p["holdout_mos_mae"], "holdout_raw_mae": p["holdout_raw_mae"],
                "breakdown": p["breakdown"],
            }
            for p in chosen_periods
        ]
        curated[sid] = {
            "id": stn_src["id"], "name": stn_src["name"], "network": stn_src["network"],
            "lat": stn_src["lat"], "lon": stn_src["lon"], "elev_ft": stn_src["elev_ft"],
            "obs_date_label": stn_src.get("obs_date_label"),
            "prev_obs_min": stn_src.get("prev_obs_min"), "prev_obs_max": stn_src.get("prev_obs_max"),
            "periods": clean_periods,
            "hourly_curve": stn_src.get("hourly_curve", []),
            "past_7d_verification": stn_src.get("past_7d_verification", {}),
            "control_city": city_label,
        }

    meta_keys = ("updated_utc", "updated_mst", "hrrr_init_utc", "synoptic_cycle")
    out_bundle = {k: all_bundle[k] for k in meta_keys if k in all_bundle}
    out_bundle["stations"] = curated

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_bundle, f, indent=2)

    print(f"Fast-rebuilt {len(curated)} control stations in {out_path} (schema='{schema}', 0 ML/API imports).")


def _early_latest_only_check() -> bool:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--latest-only", action="store_true")
    args, _ = parser.parse_known_args()
    if args.latest_only:
        _fast_rebuild_latest()
        return True
    return False


if __name__ == "__main__" and _early_latest_only_check():
    raise SystemExit(0)


import datetime
import logging
import math
import pickle
import re
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
import zoneinfo
from concurrent.futures import ThreadPoolExecutor

from catboost import CatBoostRegressor
import dynamical_catalog
import eccodes
import lightgbm as lgb
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

from mos_core import (
    ALL_CYCLES,
    AZ_LAT_MAX,
    AZ_LAT_MIN,
    AZ_LON_MAX,
    AZ_LON_MIN,
    GLOBAL_PEER_COLS,
    PHYSICS_V2_COLS,
    add_physics_features,
    add_static_pooled_features_single,
    add_v3_trajectory_features,
    attach_super82_single,
    build_neighbor_topology,
    compute_single_run_meso_features,
    create_sync_session,
    despike_cwop_series,
    eval_analog_single,
    extract_period_features,
    fetch_coop_obs_batch,
    get_synoptic_token,
    get_verify_date_mst,
    normalize_station_elev,
    synoptic_get_sequential,
)

warnings.filterwarnings("ignore")
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)

EQ_FILE = "mos_equations.json"
CONTROL_FILE = "control_stations.json"
SUPER_DIR = "super_models"
HYPER_DIR = "hyper_models"
ALL_OUT_JSON = "docs/all_forecasts.json"
OUT_JSON = "docs/latest_forecasts.json"
HIST_JSON = "docs/verification_history.json"
NDFD_GRID_OUT_JSON = "docs/ndfd_fgz_grid.json"
NBM_CACHE_DIR = "nbm_cache"

HIST_SCHEMA_VERSION = 4

DEFAULT_MAX_MOS_BACKFILL_RUNS = 60
DEFAULT_MAX_BACKFILL_MINUTES = 42.0

NDFD_CONUS_BASE = "https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus/VP.001-003"
NDFD_S3_BASE = "https://noaa-ndfd-pds.s3.amazonaws.com"

NDFD_S3_ELEMENTS = {
    "max":  {"folder": "maxt", "wmo_prefixes": ("YGUZ98_KWBN",), "tgftp": "ds.maxt.bin"},
    "min":  {"folder": "mint", "wmo_prefixes": ("YHUZ98_KWBN",), "tgftp": "ds.mint.bin"},
    "temp": {"folder": "temp", "wmo_prefixes": ("YEUZ98_KWBN",), "tgftp": "ds.temp.bin"},
}

# Exact fallback polygon for WFO Flagstaff (FGZ) CWA (Apache, Navajo, Coconino, Yavapai, N Gila counties)
# Used only if NOAA ArcGIS REST and api.weather.gov are both unreachable during an Action run.
FGZ_FALLBACK_RING = [
    [-113.33, 36.99], [-109.045, 36.999], [-109.045, 33.78], [-109.48, 33.78],
    [-109.85, 33.85], [-110.00, 34.02], [-110.45, 34.05], [-110.75, 33.88],
    [-111.05, 33.98], [-111.35, 34.22], [-111.52, 34.02], [-111.72, 33.99],
    [-112.20, 33.99], [-112.75, 33.88], [-113.33, 33.88], [-113.33, 35.15],
    [-113.18, 35.55], [-113.00, 36.05], [-112.55, 36.25], [-112.75, 36.60],
    [-113.33, 36.99],
]

_NBM_MEM_CACHE: dict = {}
_NBM_GRID_IDX_CACHE: dict = {}
_NDFD_S3_LIST_CACHE: dict = {}
_NDFD_S3_DECODED_CACHE: dict = {}
_NDFD_ANCHOR_RESULT_CACHE: dict = {}
_DYNAMICAL_DS_CACHE: dict = {}

HRRR_IDX_PATTERNS = {
    "tmp_2m":   ":TMP:2 m above ground:",
    "dpt_2m":   ":DPT:2 m above ground:",
    "rh_2m":    ":RH:2 m above ground:",
    "u_10m":    ":UGRD:10 m above ground:",
    "v_10m":    ":VGRD:10 m above ground:",
    "lcdc":     ":LCDC:low cloud layer:",
    "mcdc":     ":MCDC:middle cloud layer:",
    "hcdc":     ":HCDC:high cloud layer:",
    "tcdc":     ":TCDC:entire atmosphere:",
    "tmp_500":  ":TMP:500 mb:",
    "tmp_700":  ":TMP:700 mb:",
    "hgt_500":  ":HGT:500 mb:",
    "hgt_1000": ":HGT:1000 mb:",
    "u_700":    ":UGRD:700 mb:",
    "v_700":    ":VGRD:700 mb:",
    "pwat":     ":PWAT:entire atmosphere",
    "apcp":     ":APCP:surface:0-",
    "snod":     ":SNOD:surface:",
    "dlwrf":    ":DLWRF:surface:",
    "dswrf":    ":DSWRF:surface:",
}


def _open_dynamical_dataset_cached(cat_id: str):
    """Opens each dynamical.org Icechunk catalog once per process instead of re-opening on every backfill cycle."""
    if cat_id not in _DYNAMICAL_DS_CACHE:
        _DYNAMICAL_DS_CACHE[cat_id] = dynamical_catalog.open(cat_id, chunks=None)
    return _DYNAMICAL_DS_CACHE[cat_id]


def _eccodes_get_aligned_values(gid) -> np.ndarray:
    """
    Returns GRIB2 `values` aligned 1-to-1 with `eccodes.codes_get_array(gid, 'latitudes')`.
    NBM CONUS (`.co.grib2`, 2345x1597) and NWS NDFD CONUS (`AR.conus`, 2145x1377) use GRIB2
    `scanningMode = 80` (`alternativeRowScanning = 1`, boustrophedon/serpentine), where odd rows
    (`j = 1, 3, 5, ...`) are packed East-to-West in `values`, while ecCodes' Lambert geoiterator
    emits `latitudes`/`longitudes` West-to-East on every row. Reversing odd rows aligns all grid points!
    """
    vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
    try:
        alt_scan = int(eccodes.codes_get(gid, "alternativeRowScanning"))
    except Exception:
        alt_scan = 0

    if alt_scan:
        ni = int(eccodes.codes_get(gid, "Nx"))
        nj = int(eccodes.codes_get(gid, "Ny"))
        try:
            j_consec = int(eccodes.codes_get(gid, "jPointsAreConsecutive"))
        except Exception:
            j_consec = 0
        if not j_consec and ni * nj == vals.size:
            arr2d = vals.copy().reshape((nj, ni))
            arr2d[1::2, :] = arr2d[1::2, ::-1]
            return arr2d.ravel()
        if j_consec and ni * nj == vals.size:
            arr2d = vals.copy().reshape((ni, nj))
            arr2d[1::2, :] = arr2d[1::2, ::-1]
            return arr2d.ravel()
    return vals


def apply_winsor_vec(feats: dict, cols: list, stats: dict) -> np.ndarray:
    arr = np.array([feats.get(c, np.nan) for c in cols], dtype=np.float64)
    nan_m = ~np.isfinite(arr)
    if np.any(nan_m):
        arr[nan_m] = stats["med"][nan_m]
    return np.clip(arr, stats["lo"], stats["hi"])


def lgb_predict_from_str(model_str: str, x_row: np.ndarray) -> float:
    bst = lgb.Booster(model_str=model_str)
    return float(bst.predict(x_row.reshape(1, -1))[0])


def cb_predict_from_bytes(cb_bytes: bytes, x_row: np.ndarray) -> float:
    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as tf:
        tf.write(cb_bytes)
        tpath = tf.name
    try:
        cb = CatBoostRegressor()
        cb.load_model(tpath, format="cbm")
        return float(cb.predict(x_row.reshape(1, -1))[0])
    finally:
        if os.path.exists(tpath):
            os.remove(tpath)


def _to_f(arr: np.ndarray, units_attr: str = "") -> np.ndarray:
    u = str(units_attr).lower()
    if "kelvin" in u or u == "k" or (np.any(np.isfinite(arr)) and float(np.nanmedian(arr)) > 150.0):
        return (arr - 273.15) * 9.0 / 5.0 + 32.0
    return arr * 9.0 / 5.0 + 32.0


# ==============================================================================
# NBM (AWS S3 CONUS 2.5km) & NWS NDFD (09Z / 21Z ANCHORED S3 + TGFTP FALLBACK)
# ==============================================================================
def _nbm_fetch_single_fhr_tmp(nbm_init: datetime.datetime, fhr: int, stations: dict) -> dict:
    """Byte-range fetches NBM deterministic 2m temperature with boustrophedon unflip + disk/memory cache."""
    cache_key = f"v2_{nbm_init.strftime('%Y%m%d_%H')}_f{fhr:03d}"
    if cache_key in _NBM_MEM_CACHE:
        return _NBM_MEM_CACHE[cache_key]

    os.makedirs(NBM_CACHE_DIR, exist_ok=True)
    disk_path = os.path.join(NBM_CACHE_DIR, f"{cache_key}.json")
    if os.path.exists(disk_path):
        try:
            with open(disk_path, "r") as f:
                cached = {str(k).upper(): float(v) for k, v in json.load(f).items() if v is not None}
            if len(cached) >= max(1, int(0.8 * len(stations))):
                _NBM_MEM_CACHE[cache_key] = cached
                return cached
        except Exception:
            pass

    session = create_sync_session()
    d_str, c_str, f_str = nbm_init.strftime("%Y%m%d"), f"{nbm_init.hour:02d}", f"{fhr:03d}"
    base_url = f"https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{d_str}/{c_str}/core/blend.t{c_str}z.core.f{f_str}.co.grib2"
    try:
        idx_resp = session.get(base_url + ".idx", timeout=12)
        if idx_resp.status_code != 200:
            return {}
    except Exception:
        return {}

    records = []
    for line in idx_resp.text.strip().splitlines():
        parts = line.split(":")
        if len(parts) >= 6:
            try:
                records.append((int(parts[1]), line))
            except ValueError:
                continue
    records.sort(key=lambda x: x[0])

    target_range = None
    for i, (start_b, line) in enumerate(records):
        if ":TMP:2 m above ground:" in line:
            low = line.lower()
            if any(x in low for x in ("std dev", "spread", "% level", "prob", "ens")):
                continue
            end_b = (records[i + 1][0] - 1) if (i + 1 < len(records)) else None
            target_range = (start_b, end_b)
            break
    if target_range is None:
        return {}

    r_start, r_end = target_range
    hdr = {"Range": f"bytes={r_start}-{r_end}" if r_end is not None else f"bytes={r_start}-"}
    try:
        r = session.get(base_url, headers=hdr, timeout=18)
        if r.status_code not in (200, 206):
            return {}
        gid = eccodes.codes_new_from_message(r.content)
        if gid is None:
            return {}
        try:
            vals = _eccodes_get_aligned_values(gid)
            g_shape_key = (int(eccodes.codes_get(gid, "Nx")), int(eccodes.codes_get(gid, "Ny")), len(stations))
            idx_map = _NBM_GRID_IDX_CACHE.get(g_shape_key)
            if idx_map is None:
                lats = eccodes.codes_get_array(gid, "latitudes")
                lons = eccodes.codes_get_array(gid, "longitudes")
                lons_180 = np.where(lons > 180.0, lons - 360.0, lons)
                idx_map = {
                    sid: int(np.argmin((lats - float(s["meta"]["lat"])) ** 2 + ((lons_180 - float(s["meta"]["lon"])) * math.cos(math.radians(float(s["meta"]["lat"])))) ** 2))
                    for sid, s in stations.items()
                }
                _NBM_GRID_IDX_CACHE[g_shape_key] = idx_map

            out = {}
            for sid, g_idx in idx_map.items():
                kv = float(vals[g_idx])
                if 180.0 <= kv <= 340.0:
                    out[sid] = round((kv - 273.15) * 9.0 / 5.0 + 32.0, 2)

            if out:
                _NBM_MEM_CACHE[cache_key] = out
                try:
                    with open(disk_path, "w") as f:
                        json.dump(out, f, separators=(",", ":"))
                except Exception:
                    pass
            return out
        finally:
            eccodes.codes_release(gid)
    except Exception:
        return {}


def fetch_nbm_for_hrrr_run(hrrr_init: datetime.datetime, hrrr_cyc: str, stations: dict, primary_only: bool = False) -> dict:
    """
    Fetches the NBM run corresponding to the same operational window as the HRRR-MOS cycle:
      - Primary: NBM +1h cycle (01Z for 00Z HRRR, 07Z for 06Z, 13Z for 12Z, 19Z for 18Z).
      - Fallback: Same-hour NBM cycle (00Z, 06Z, 12Z, 18Z).
    """
    sample_eqs = next(iter(stations.values()))["cycles"][hrrr_cyc]
    target_periods = (
        {pk: sample_eqs[pk] for pk in ("min_1", "max_1") if pk in sample_eqs}
        if primary_only
        else dict(sample_eqs)
    )
    if not target_periods:
        return {}

    chosen_nbm_init, chosen_offset = None, None
    for off_h in (1, 0):
        cand_nbm = hrrr_init + datetime.timedelta(hours=off_h)
        probe = _nbm_fetch_single_fhr_tmp(cand_nbm, max(1, 12 - off_h), stations)
        if probe:
            chosen_nbm_init, chosen_offset = cand_nbm, off_h
            break

    if chosen_nbm_init is None:
        print(f"  [!] NBM guidance unavailable on AWS S3 for HRRR {hrrr_init.strftime('%Y-%m-%d %H:%MZ')}.")
        return {}

    needed_nbm_fhrs = sorted({
        fh - chosen_offset
        for eq in target_periods.values()
        for fh in eq["fhrs"]
        if (fh - chosen_offset) >= 1
    })

    with ThreadPoolExecutor(max_workers=12) as pool:
        fhr_map = dict(zip(needed_nbm_fhrs, pool.map(lambda nfh: _nbm_fetch_single_fhr_tmp(chosen_nbm_init, nfh, stations), needed_nbm_fhrs)))

    nbm_out = {sid: {} for sid in stations}
    for pk, eq in target_periods.items():
        kind = eq["kind"]
        nfhrs = [fh - chosen_offset for fh in eq["fhrs"] if (fh - chosen_offset) >= 1]
        for sid in stations:
            ts = [fhr_map.get(nfh, {}).get(sid) for nfh in nfhrs]
            ts_valid = [v for v in ts if v is not None and np.isfinite(v)]
            if len(ts_valid) >= max(3, len(nfhrs) // 2):
                nbm_out[sid][pk] = round(float(min(ts_valid) if kind == "min" else max(ts_valid)), 1)

    print(f"  [NBM] Matched NBM {chosen_nbm_init.strftime('%Y-%m-%d %H:%MZ')} (+{chosen_offset}h sync) for HRRR {hrrr_cyc}.")
    return nbm_out


def get_ndfd_anchor_utc_for_run(hrrr_init: datetime.datetime, hrrr_cyc: str) -> datetime.datetime:
    """
    Maps each HRRR-MOS synoptic run to WFO Flagstaff's corresponding finalized twice-daily NDFD package:
      - 12Z (05:00 AM MST) & 18Z (11:00 AM MST) -> same UTC day's 21:00Z (02:00 PM MST) finalized grid.
      - 00Z (05:00 PM MST) & 06Z (11:00 PM MST) -> same UTC day's 09:00Z (02:00 AM MST) finalized grid.
    """
    if hrrr_cyc in ("12Z", "18Z"):
        return datetime.datetime(hrrr_init.year, hrrr_init.month, hrrr_init.day, 21, 0)
    return datetime.datetime(hrrr_init.year, hrrr_init.month, hrrr_init.day, 9, 0)


def get_most_recent_completed_ndfd_anchor(now_utc: datetime.datetime) -> datetime.datetime:
    """Returns the most recent finalized 09:00Z or 21:00Z NDFD package timestamp <= `now_utc`."""
    d_cur = datetime.date(now_utc.year, now_utc.month, now_utc.day)
    a21 = datetime.datetime(d_cur.year, d_cur.month, d_cur.day, 21, 0)
    a09 = datetime.datetime(d_cur.year, d_cur.month, d_cur.day, 9, 0)
    if now_utc >= a21:
        return a21
    if now_utc >= a09:
        return a09
    prev_d = d_cur - datetime.timedelta(days=1)
    return datetime.datetime(prev_d.year, prev_d.month, prev_d.day, 21, 0)


def _parse_grib_valid_and_end_utc(gid) -> tuple:
    vdate = int(eccodes.codes_get(gid, "validityDate"))
    vtime = int(eccodes.codes_get(gid, "validityTime"))
    valid_utc = datetime.datetime.strptime(f"{vdate:08d}{vtime:04d}", "%Y%m%d%H%M")

    end_utc = None
    try:
        ey = int(eccodes.codes_get(gid, "yearOfEndOfOverallTimeInterval"))
        emo = int(eccodes.codes_get(gid, "monthOfEndOfOverallTimeInterval"))
        ed = int(eccodes.codes_get(gid, "dayOfEndOfOverallTimeInterval"))
        eh = int(eccodes.codes_get(gid, "hourOfEndOfOverallTimeInterval"))
        emn = int(eccodes.codes_get(gid, "minuteOfEndOfOverallTimeInterval"))
        if 2000 <= ey <= 2100 and 1 <= emo <= 12 and 1 <= ed <= 31:
            cand_end = datetime.datetime(ey, emo, ed, eh, emn)
            if cand_end >= valid_utc:
                end_utc = cand_end
    except Exception:
        end_utc = None

    if end_utc is None:
        try:
            len_tr = int(eccodes.codes_get(gid, "lengthOfTimeRange"))
            if 1 <= len_tr <= 36:
                end_utc = valid_utc + datetime.timedelta(hours=len_tr)
        except Exception:
            end_utc = None

    if end_utc is None:
        end_utc = valid_utc + datetime.timedelta(hours=12)

    return valid_utc, end_utc


def _decode_grib2_messages_for_stations(buf: bytes, stations: dict) -> list:
    """Iterates all GRIB2 messages inside an NDFD binary file, unflipping scan-mode-80 rows."""
    results = []
    grid_idx_map = None
    pos = 0
    n_len = len(buf)
    while True:
        idx = buf.find(b"GRIB", pos)
        if idx < 0 or idx + 16 > n_len:
            break
        msg_len = int.from_bytes(buf[idx + 8 : idx + 16], "big")
        if msg_len <= 16 or idx + msg_len > n_len:
            pos = idx + 4
            continue
        msg_bytes = buf[idx : idx + msg_len]
        pos = idx + msg_len

        gid = eccodes.codes_new_from_message(msg_bytes)
        if gid is None:
            continue
        try:
            if grid_idx_map is None:
                g_shape_key = (int(eccodes.codes_get(gid, "Nx")), int(eccodes.codes_get(gid, "Ny")), len(stations))
                grid_idx_map = _NBM_GRID_IDX_CACHE.get(g_shape_key)
                if grid_idx_map is None:
                    lats = eccodes.codes_get_array(gid, "latitudes")
                    lons = eccodes.codes_get_array(gid, "longitudes")
                    lons_180 = np.where(lons > 180.0, lons - 360.0, lons)
                    grid_idx_map = {
                        sid: int(np.argmin((lats - float(s["meta"]["lat"])) ** 2 + ((lons_180 - float(s["meta"]["lon"])) * math.cos(math.radians(float(s["meta"]["lat"])))) ** 2))
                        for sid, s in stations.items()
                    }
                    _NBM_GRID_IDX_CACHE[g_shape_key] = grid_idx_map

            valid_utc, end_utc = _parse_grib_valid_and_end_utc(gid)
            vals = _eccodes_get_aligned_values(gid)

            stn_temps = {}
            for sid, g_idx in grid_idx_map.items():
                kv = float(vals[g_idx])
                if 180.0 <= kv <= 340.0:
                    stn_temps[sid] = round((kv - 273.15) * 9.0 / 5.0 + 32.0, 2)
            if stn_temps:
                results.append((valid_utc, end_utc, stn_temps))
        except Exception:
            pass
        finally:
            eccodes.codes_release(gid)
    return results


def _list_ndfd_s3_day_files(session, elem_key: str, dt_date: datetime.date) -> list:
    """Lists archived CONUS Days 1-3 NDFD WMO files for `(elem_key, dt_date)` from `s3://noaa-ndfd-pds/wmo/`."""
    spec = NDFD_S3_ELEMENTS[elem_key]
    folder = spec["folder"]
    wmo_prefixes = tuple(p.upper() for p in spec["wmo_prefixes"])
    day_prefix = f"wmo/{folder}/{dt_date.strftime('%Y/%m/%d')}/"
    if day_prefix in _NDFD_S3_LIST_CACHE:
        return _NDFD_S3_LIST_CACHE[day_prefix]

    items = []
    cont_token = None
    s3_ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        params = {"list-type": "2", "prefix": day_prefix}
        if cont_token:
            params["continuation-token"] = cont_token
        try:
            resp = session.get(NDFD_S3_BASE, params=params, timeout=18)
            if resp.status_code != 200 or not resp.text:
                break
            root = ET.fromstring(resp.text)
        except Exception:
            break

        contents = root.findall("s3:Contents", s3_ns) or root.findall("Contents")
        for obj in contents:
            k_el = obj.find("s3:Key", s3_ns) if obj.find("s3:Key", s3_ns) is not None else obj.find("Key")
            lm_el = obj.find("s3:LastModified", s3_ns) if obj.find("s3:LastModified", s3_ns) is not None else obj.find("LastModified")
            if k_el is None or not k_el.text:
                continue
            s3_key = k_el.text.strip()
            fname = s3_key.rsplit("/", 1)[-1].upper()
            if not any(fname.startswith(wp) for wp in wmo_prefixes):
                continue

            issue_dt = None
            m12 = re.search(r"(\d{12})", fname)
            if m12:
                try:
                    issue_dt = datetime.datetime.strptime(m12.group(1), "%Y%m%d%H%M")
                except ValueError:
                    issue_dt = None
            if issue_dt is None:
                m6 = re.search(r"_(\d{6})(?:\D|$)", fname)
                if m6 and int(m6.group(1)[:2]) == dt_date.day:
                    try:
                        issue_dt = datetime.datetime(dt_date.year, dt_date.month, dt_date.day, int(m6.group(1)[2:4]), int(m6.group(1)[4:6]))
                    except ValueError:
                        issue_dt = None
            if issue_dt is None and lm_el is not None and lm_el.text:
                try:
                    lm_clean = lm_el.text.strip().rstrip("Z").split(".")[0]
                    issue_dt = datetime.datetime.strptime(lm_clean, "%Y-%m-%dT%H:%M:%S")
                except ValueError:
                    issue_dt = None

            if issue_dt is not None:
                items.append((issue_dt, s3_key))

        trunc_el = root.find("s3:IsTruncated", s3_ns) if root.find("s3:IsTruncated", s3_ns) is not None else root.find("IsTruncated")
        if trunc_el is not None and str(trunc_el.text).strip().lower() == "true":
            tok_el = root.find("s3:NextContinuationToken", s3_ns) if root.find("s3:NextContinuationToken", s3_ns) is not None else root.find("NextContinuationToken")
            if tok_el is not None and tok_el.text:
                cont_token = tok_el.text.strip()
                continue
        break

    items.sort(key=lambda x: x[0])
    _NDFD_S3_LIST_CACHE[day_prefix] = items
    return items


def _fetch_decoded_ndfd_s3_key(session, s3_key: str, stations: dict) -> list:
    """Downloads and decodes one archived NDFD WMO GRIB2 bulletin with memory + disk caching (`v3` stores valid+end UTC)."""
    if s3_key in _NDFD_S3_DECODED_CACHE:
        return _NDFD_S3_DECODED_CACHE[s3_key]

    os.makedirs(NBM_CACHE_DIR, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", s3_key)
    disk_path = os.path.join(NBM_CACHE_DIR, f"ndfd_v3_{safe_name}.json")
    if os.path.exists(disk_path):
        try:
            with open(disk_path, "r") as f:
                raw_list = json.load(f)
            decoded = [
                (
                    datetime.datetime.strptime(v_str, "%Y-%m-%dT%H:%M:%S"),
                    datetime.datetime.strptime(e_str, "%Y-%m-%dT%H:%M:%S"),
                    {str(k).upper(): float(v) for k, v in stn_t.items()},
                )
                for v_str, e_str, stn_t in raw_list
            ]
            if decoded:
                _NDFD_S3_DECODED_CACHE[s3_key] = decoded
                return decoded
        except Exception:
            pass

    try:
        resp = session.get(f"{NDFD_S3_BASE}/{s3_key.lstrip('/')}", timeout=25)
        if resp.status_code != 200 or len(resp.content) < 1000:
            return []
        decoded = _decode_grib2_messages_for_stations(resp.content, stations)
        if decoded:
            _NDFD_S3_DECODED_CACHE[s3_key] = decoded
            try:
                serializable = [
                    [v_u.strftime("%Y-%m-%dT%H:%M:%S"), e_u.strftime("%Y-%m-%dT%H:%M:%S"), stn_t]
                    for v_u, e_u, stn_t in decoded
                ]
                with open(disk_path, "w") as f:
                    json.dump(serializable, f, separators=(",", ":"))
            except Exception:
                pass
        return decoded
    except Exception:
        return []


def _load_ndfd_package_at_cutoff(
    cutoff_utc: datetime.datetime,
    stations: dict,
    allow_tgftp_fallback: bool = False,
) -> tuple:
    """Loads the single finalized NDFD MinT & MaxT package as of `cutoff_utc`."""
    cache_key = (cutoff_utc.strftime("%Y-%m-%dT%H:%M"), bool(allow_tgftp_fallback))
    if cache_key in _NDFD_ANCHOR_RESULT_CACHE:
        return _NDFD_ANCHOR_RESULT_CACHE[cache_key]

    earliest_utc = cutoff_utc - datetime.timedelta(hours=18)
    search_dates = sorted({earliest_utc.date(), cutoff_utc.date()})
    session = create_sync_session()

    decoded = {}
    chosen_issues = {}

    for elem_key in ("max", "min"):
        cands = []
        for dt_d in search_dates:
            cands.extend(_list_ndfd_s3_day_files(session, elem_key, dt_d))
        valid_cands = [x for x in cands if earliest_utc <= x[0] <= cutoff_utc]
        if valid_cands:
            issue_dt, best_key = valid_cands[-1]
            msgs = list(_fetch_decoded_ndfd_s3_key(session, best_key, stations))
            chosen_issues[elem_key] = issue_dt.strftime("%Y-%m-%d %H:%MZ")

            if elem_key == "min" and len(valid_cands) >= 2:
                existing_ends = {m[1] for m in msgs}
                window_floor = cutoff_utc - datetime.timedelta(hours=4)
                for prev_dt, prev_key in reversed(valid_cands[:-1]):
                    if prev_dt < window_floor:
                        break
                    prev_msgs = _fetch_decoded_ndfd_s3_key(session, prev_key, stations)
                    added = False
                    for pm in prev_msgs:
                        if pm[1] not in existing_ends:
                            msgs.append(pm)
                            existing_ends.add(pm[1])
                            added = True
                    if added:
                        msgs.sort(key=lambda x: x[0])
                        break

            if msgs:
                decoded[elem_key] = msgs

    if allow_tgftp_fallback and not decoded:
        for key in ("max", "min", "temp"):
            spec = NDFD_S3_ELEMENTS[key]
            try:
                resp = session.get(f"{NDFD_CONUS_BASE}/{spec['tgftp']}", timeout=25)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    decoded[key] = _decode_grib2_messages_for_stations(resp.content, stations)
                    chosen_issues[key] = "live-TGFTP"
            except Exception as exc:
                print(f"  [!] Live NDFD {spec['tgftp']} fallback skipped: {exc}")

    res = (decoded, chosen_issues)
    _NDFD_ANCHOR_RESULT_CACHE[cache_key] = res
    return res


def fetch_ndfd_for_hrrr_run(
    hrrr_init: datetime.datetime,
    hrrr_cyc: str,
    stations: dict,
    now_utc: datetime.datetime = None,
    allow_tgftp_fallback: bool = True,
    primary_only: bool = False,
) -> tuple:
    """
    Fetches official NWS NDFD MinT/MaxT guidance anchored to WFO Flagstaff's twice-daily finalized packages:
      - `12Z` & `18Z` runs -> paired with `YYYY-MM-DD 21:00Z` NDFD anchor (post ~18:30Z finalization).
      - `00Z` & `06Z` runs -> paired with `YYYY-MM-DD 09:00Z` NDFD anchor (post ~06:30Z finalization).
    """
    sample_eqs = next(iter(stations.values()))["cycles"][hrrr_cyc]
    target_periods = (
        {pk: sample_eqs[pk] for pk in ("min_1", "max_1") if pk in sample_eqs}
        if primary_only
        else dict(sample_eqs)
    )
    if not target_periods:
        return ({}, True, "")

    anchor_utc = get_ndfd_anchor_utc_for_run(hrrr_init, hrrr_cyc)
    anchor_tag = f"{anchor_utc.strftime('%Y-%m-%d %H:%MZ')}"
    if now_utc is not None and now_utc < anchor_utc:
        cutoff_utc = now_utc
        is_finalized = False
    else:
        cutoff_utc = anchor_utc
        is_finalized = True

    decoded, chosen_issues = _load_ndfd_package_at_cutoff(
        cutoff_utc, stations, allow_tgftp_fallback=(allow_tgftp_fallback and not is_finalized)
    )
    if not decoded and allow_tgftp_fallback:
        decoded, chosen_issues = _load_ndfd_package_at_cutoff(cutoff_utc, stations, allow_tgftp_fallback=True)

    az_tz = zoneinfo.ZoneInfo("America/Phoenix")

    def _match_periods(dec_dict: dict) -> tuple:
        out_map = {sid: {} for sid in stations}
        needs_temp_fb = False
        for pk, eq in target_periods.items():
            kind = eq["kind"]
            target_vdate = get_verify_date_mst(hrrr_init, eq["fhrs"])
            win_start_u = hrrr_init + datetime.timedelta(hours=eq["fhrs"][0] - 1)
            win_end_u = hrrr_init + datetime.timedelta(hours=eq["fhrs"][-1] + 2)
            target_mid_u = hrrr_init + datetime.timedelta(hours=0.5 * (eq["fhrs"][0] + eq["fhrs"][-1]))

            best_ext_msg = None
            best_score = 999.0
            for (v_utc, e_utc, stn_t) in dec_dict.get(kind, []):
                mid_u = v_utc + 0.5 * (e_utc - v_utc)
                diff_h = abs((mid_u - target_mid_u).total_seconds()) / 3600.0
                ref_u = (e_utc - datetime.timedelta(hours=2)) if kind == "min" else mid_u
                msg_mst_date = ref_u.replace(tzinfo=datetime.timezone.utc).astimezone(az_tz).date()

                if msg_mst_date == target_vdate and diff_h <= 14.0:
                    score = diff_h
                elif diff_h <= 8.5:
                    score = diff_h + 4.0
                else:
                    continue

                if score < best_score:
                    best_score = score
                    best_ext_msg = stn_t

            if best_ext_msg is None:
                needs_temp_fb = True

            matched_hr_msgs = [
                stn_t for (v_utc, _e_utc, stn_t) in dec_dict.get("temp", [])
                if win_start_u <= v_utc <= win_end_u
            ]

            for sid in stations:
                if best_ext_msg is not None and sid in best_ext_msg:
                    out_map[sid][pk] = round(float(best_ext_msg[sid]), 1)
                elif len(matched_hr_msgs) >= 2:
                    vals_hr = [m[sid] for m in matched_hr_msgs if sid in m]
                    if len(vals_hr) >= 2:
                        out_map[sid][pk] = round(float(min(vals_hr) if kind == "min" else max(vals_hr)), 1)
        return out_map, needs_temp_fb

    ndfd_out, needs_temp = _match_periods(decoded)

    if needs_temp and "temp" not in decoded:
        earliest_utc = cutoff_utc - datetime.timedelta(hours=18)
        search_dates = sorted({earliest_utc.date(), cutoff_utc.date()})
        session = create_sync_session()
        t_cands = []
        for dt_d in search_dates:
            t_cands.extend(_list_ndfd_s3_day_files(session, "temp", dt_d))
        valid_t = [x for x in t_cands if earliest_utc <= x[0] <= cutoff_utc]
        if valid_t:
            issue_dt, best_t_key = valid_t[-1]
            t_msgs = _fetch_decoded_ndfd_s3_key(session, best_t_key, stations)
            if t_msgs:
                decoded = dict(decoded)
                decoded["temp"] = t_msgs
                chosen_issues = dict(chosen_issues)
                chosen_issues["temp"] = issue_dt.strftime("%Y-%m-%d %H:%MZ")
                ndfd_out, _ = _match_periods(decoded)

    filled_cnt = sum(1 for s in ndfd_out.values() if s)
    src_desc = ", ".join(f"{k}={v}" for k, v in chosen_issues.items()) or "unavailable"
    status_str = f"anchor {anchor_tag} [FINAL]" if is_finalized else f"live pre-anchor ({cutoff_utc.strftime('%H:%MZ')} < {anchor_utc.strftime('%H:%MZ')}) [PROVISIONAL]"
    print(f"  [NDFD] Matched NWS NDFD ({src_desc}; {status_str}) for {filled_cnt}/{len(stations)} stations ({hrrr_cyc}).")
    return (ndfd_out, is_finalized, anchor_tag)


def refresh_newly_finalized_ndfd_anchors(
    chosen_init: datetime.datetime,
    now_utc: datetime.datetime,
    stations: dict,
    hist_records: dict,
    lookback_hours: int = 48,
) -> None:
    """Upgrades any recent (<48h) verification slots whose 09:00Z or 21:00Z NDFD anchor has now finalized."""
    cur = chosen_init - datetime.timedelta(hours=lookback_hours)
    while cur <= chosen_init:
        cyc = f"{cur.hour:02d}Z"
        anchor_u = get_ndfd_anchor_utc_for_run(cur, cyc)
        if now_utc >= anchor_u:
            sample_eqs = next(iter(stations.values()))["cycles"][cyc]
            checks = []
            for p_key in ("min_1", "max_1"):
                if p_key in sample_eqs:
                    v_iso = get_verify_date_mst(cur, sample_eqs[p_key]["fhrs"]).isoformat()
                    checks.append((p_key, v_iso, sample_eqs[p_key]["kind"]))
            need_lock = 0
            for sid in stations:
                stn_h = hist_records.get(sid, {})
                if any(
                    stn_h.get(v_iso, {}).get(cyc, {}).get(kind, {}).get("ndfd_f") is None
                    or not stn_h.get(v_iso, {}).get(cyc, {}).get(kind, {}).get("ndfd_final", False)
                    for _pk, v_iso, kind in checks
                ):
                    need_lock += 1
            if (need_lock / max(len(stations), 1)) > 0.05:
                ndfd_by_stn, is_fin, anchor_tag = fetch_ndfd_for_hrrr_run(
                    cur, cyc, stations, now_utc=now_utc, allow_tgftp_fallback=False, primary_only=True
                )
                if is_fin and any(ndfd_by_stn.values()):
                    for sid in stations:
                        stn_hist = hist_records.setdefault(sid, {})
                        for p_key, v_iso, kind in checks:
                            if p_key in ndfd_by_stn.get(sid, {}):
                                rec = stn_hist.setdefault(v_iso, {}).setdefault(cyc, {}).setdefault(
                                    kind, {"init_utc": cur.strftime("%Y-%m-%d %H:%MZ")}
                                )
                                rec["ndfd_f"] = ndfd_by_stn[sid][p_key]
                                rec["ndfd_final"] = True
                                rec["ndfd_anchor_utc"] = anchor_tag
        cur += datetime.timedelta(hours=6)


# ==============================================================================
# EXACT NATIVE 2.5KM NDFD GRID OVERLAY FOR WFO FLAGSTAFF (FGZ) DOMAIN
# ==============================================================================
def _extract_rings_from_geojson_geom(geom: dict) -> list:
    """Returns list of exterior `[lon, lat]` rings from a GeoJSON Polygon or MultiPolygon."""
    if not isinstance(geom, dict):
        return []
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    rings = []
    if gtype == "Polygon" and coords:
        rings.append(coords[0])
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly and poly[0]:
                rings.append(poly[0])
    return [r for r in rings if len(r) >= 4]


def fetch_fgz_cwa_boundary_rings(session) -> tuple:
    """
    Fetches official WFO Flagstaff (FGZ) CWA polygon rings `[[[lon, lat], ...], ...]`:
      1. Local disk cache (`nbm_cache/fgz_cwa_rings_v1.json`).
      2. Official NOAA NWS Reference MapServer (`NWS_Weather_Forecast_Offices`, `CWA='FGZ'`).
      3. Official NWS API (`api.weather.gov/zones?type=forecast&area=AZ` filtered to `cwa='FGZ'`).
      4. Built-in Northern AZ FGZ CWA boundary fallback.
    Returns `(mask_rings, outline_rings)` where `mask_rings` tests point-in-CWA and `outline_rings`
    draws the FGZ domain border on the Leaflet map.
    """
    os.makedirs(NBM_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(NBM_CACHE_DIR, "fgz_cwa_rings_v1.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                cached = json.load(f)
            if cached.get("mask_rings") and cached.get("outline_rings"):
                return cached["mask_rings"], cached["outline_rings"]
        except Exception:
            pass

    headers = {"User-Agent": "Northern_AZ_MOS/1.0 (github.com/jacoblew77/Northern_AZ_MOS)"}

    # Source 1: NOAA MapServices official WFO CWA single-polygon boundary
    arcgis_urls = (
        "https://mapservices.weather.noaa.gov/static/rest/services/nws_reference_maps/NWS_Weather_Forecast_Offices/MapServer/0/query",
        "https://mapservices.weather.noaa.gov/static/rest/services/nws_reference_maps/nws_reference_map/MapServer/1/query",
    )
    for url in arcgis_urls:
        try:
            r = session.get(
                url,
                params={"where": "CWA='FGZ'", "outFields": "CWA,WFO", "outSR": "4326", "f": "geojson"},
                headers=headers,
                timeout=15,
            )
            if r.status_code == 200:
                gj = r.json()
                rings = []
                for feat in gj.get("features", []):
                    rings.extend(_extract_rings_from_geojson_geom(feat.get("geometry", {})))
                if rings:
                    rounded = [[[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in ring[::max(1, len(ring)//600)]] for ring in rings]
                    for rg in rounded:
                        if rg[0] != rg[-1]:
                            rg.append(rg[0])
                    with open(cache_path, "w") as f:
                        json.dump({"source": "noaa_mapservices", "mask_rings": rings, "outline_rings": rounded}, f)
                    return rings, rounded
        except Exception:
            pass

    # Source 2: Official api.weather.gov forecast zones belonging to WFO FGZ
    try:
        r = session.get(
            "https://api.weather.gov/zones",
            params={"type": "forecast", "area": "AZ"},
            headers=headers,
            timeout=18,
        )
        if r.status_code == 200:
            gj = r.json()
            zone_rings = []
            for feat in gj.get("features", []):
                props = feat.get("properties") or {}
                cwas = props.get("cwa") or []
                if "FGZ" in cwas or props.get("gridIdentifier") == "FGZ":
                    geom = feat.get("geometry")
                    if not geom and feat.get("id"):
                        zr = session.get(feat["id"], headers=headers, timeout=10)
                        if zr.status_code == 200:
                            geom = zr.json().get("geometry")
                    if geom:
                        zone_rings.extend(_extract_rings_from_geojson_geom(geom))
            if zone_rings:
                outline = [[[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in ring[::max(1, len(ring)//250)]] for ring in zone_rings]
                for rg in outline:
                    if rg[0] != rg[-1]:
                        rg.append(rg[0])
                with open(cache_path, "w") as f:
                    json.dump({"source": "weather_gov_zones", "mask_rings": zone_rings, "outline_rings": outline}, f)
                return zone_rings, outline
    except Exception:
        pass

    return [FGZ_FALLBACK_RING], [FGZ_FALLBACK_RING]


def _compute_exact_cell_corners_2d(lat2d: np.ndarray, lon2d: np.ndarray) -> tuple:
    """
    Computes exact `(H+1, W+1)` cell corner latitudes and longitudes from `(H, W)` NDFD Lambert
    Conformal grid-point centers via bilinear midpoint interpolation + half-cell edge extrapolation.
    Every cell `(r, c)` has exact 4 corners:
      `(clat[r,c], clon[r,c])`, `(clat[r,c+1], clon[r,c+1])`,
      `(clat[r+1,c+1], clon[r+1,c+1])`, `(clat[r+1,c], clon[r+1,c])`!
    """
    h, w = lat2d.shape
    clat = np.empty((h + 1, w + 1), dtype=np.float64)
    clon = np.empty((h + 1, w + 1), dtype=np.float64)

    for arr_in, arr_out in ((lat2d, clat), (lon2d, clon)):
        # Interior corners: exact 4-center average
        arr_out[1:h, 1:w] = 0.25 * (
            arr_in[:-1, :-1] + arr_in[:-1, 1:] + arr_in[1:, :-1] + arr_in[1:, 1:]
        )
        # Top and bottom edges
        arr_out[0, 1:w] = 2.0 * (0.5 * (arr_in[0, :-1] + arr_in[0, 1:])) - arr_out[1, 1:w]
        arr_out[h, 1:w] = 2.0 * (0.5 * (arr_in[-1, :-1] + arr_in[-1, 1:])) - arr_out[h - 1, 1:w]
        # Left and right edges
        arr_out[1:h, 0] = 2.0 * (0.5 * (arr_in[:-1, 0] + arr_in[1:, 0])) - arr_out[1:h, 1]
        arr_out[1:h, w] = 2.0 * (0.5 * (arr_in[:-1, -1] + arr_in[1:, -1])) - arr_out[1:h, w - 1]
        # 4 outer corners
        arr_out[0, 0] = arr_out[0, 1] + arr_out[1, 0] - arr_out[1, 1]
        arr_out[0, w] = arr_out[0, w - 1] + arr_out[1, w] - arr_out[1, w - 1]
        arr_out[h, 0] = arr_out[h - 1, 0] + arr_out[h, 1] - arr_out[h - 1, 1]
        arr_out[h, w] = arr_out[h - 1, w] + arr_out[h, w - 1] - arr_out[h - 1, w - 1]

    return clat, clon


def build_and_write_fgz_ndfd_grid_json(
    chosen_init: datetime.datetime,
    chosen_cyc: str,
    now_utc: datetime.datetime,
    stations: dict,
    az_tz: zoneinfo.ZoneInfo,
    out_path: str = NDFD_GRID_OUT_JSON,
) -> None:
    """
    Builds `docs/ndfd_fgz_grid.json` containing the exact native NWS NDFD 2.5397 km grid cells
    across WFO Flagstaff's (FGZ) domain from the most recent completed 09:00Z or 21:00Z NDFD package.
    """
    session = create_sync_session()
    anchor_utc = get_most_recent_completed_ndfd_anchor(now_utc)
    earliest_utc = anchor_utc - datetime.timedelta(hours=18)
    search_dates = sorted({earliest_utc.date(), anchor_utc.date()})

    mask_rings, outline_rings = fetch_fgz_cwa_boundary_rings(session)
    mpl_paths = [MplPath(np.asarray(ring, dtype=np.float64)) for ring in mask_rings if len(ring) >= 4]

    raw_Element_bufs = {}
    issue_labels = {}
    for elem_key in ("min", "max"):
        cands = []
        for dt_d in search_dates:
            cands.extend(_list_ndfd_s3_day_files(session, elem_key, dt_d))
        valid_cands = [x for x in cands if earliest_utc <= x[0] <= anchor_utc]
        if valid_cands:
            issue_dt, best_key = valid_cands[-1]
            try:
                resp = session.get(f"{NDFD_S3_BASE}/{best_key.lstrip('/')}", timeout=28)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    raw_Element_bufs[elem_key] = [(issue_dt, resp.content)]
                    issue_labels[elem_key] = issue_dt.strftime("%Y-%m-%d %H:%MZ")
                    # Also grab prior ~06:30Z bulletin if 09Z MinT rolled off ongoing morning low
                    if elem_key == "min" and len(valid_cands) >= 2:
                        window_floor = anchor_utc - datetime.timedelta(hours=4)
                        for prev_dt, prev_key in reversed(valid_cands[:-1]):
                            if prev_dt < window_floor:
                                break
                            pr = session.get(f"{NDFD_S3_BASE}/{prev_key.lstrip('/')}", timeout=25)
                            if pr.status_code == 200 and len(pr.content) > 1000:
                                raw_Element_bufs[elem_key].append((prev_dt, pr.content))
                            break
            except Exception as exc:
                print(f"  [!] Failed S3 NDFD grid download for {elem_key}: {exc}")

        if elem_key not in raw_Element_bufs:
            try:
                spec = NDFD_S3_ELEMENTS[elem_key]
                resp = session.get(f"{NDFD_CONUS_BASE}/{spec['tgftp']}", timeout=25)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    raw_Element_bufs[elem_key] = [(anchor_utc, resp.content)]
                    issue_labels[elem_key] = "live-TGFTP"
            except Exception:
                pass

    if not raw_Element_bufs:
        print("  [!] Skipping docs/ndfd_fgz_grid.json: no NDFD MinT/MaxT binary available.")
        return

    # Decode native 2D FGZ subarray + exact grid metadata on first message
    grid_meta = None
    sub_slices = None
    fgz_mask_2d = None
    clat_sub, clon_sub = None, None
    decoded_2d = {"min": [], "max": []}

    for elem_key, buf_list in raw_Element_bufs.items():
        seen_ends = set()
        for _iss_dt, buf in buf_list:
            pos = 0
            n_len = len(buf)
            while True:
                idx = buf.find(b"GRIB", pos)
                if idx < 0 or idx + 16 > n_len:
                    break
                msg_len = int.from_bytes(buf[idx + 8 : idx + 16], "big")
                if msg_len <= 16 or idx + msg_len > n_len:
                    pos = idx + 4
                    continue
                msg_bytes = buf[idx : idx + msg_len]
                pos = idx + msg_len

                gid = eccodes.codes_new_from_message(msg_bytes)
                if gid is None:
                    continue
                try:
                    ni = int(eccodes.codes_get(gid, "Nx"))
                    nj = int(eccodes.codes_get(gid, "Ny"))
                    if sub_slices is None:
                        lats_all = eccodes.codes_get_array(gid, "latitudes").reshape((nj, ni))
                        lons_raw = eccodes.codes_get_array(gid, "longitudes").reshape((nj, ni))
                        lons_all = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)

                        # Bounding box around WFO Flagstaff CWA
                        in_box = (
                            (lats_all >= 33.55) & (lats_all <= 37.15)
                            & (lons_all >= -113.55) & (lons_all <= -108.90)
                        )
                        rows_hit, cols_hit = np.where(in_box)
                        if len(rows_hit) == 0:
                            continue
                        r0 = max(0, int(rows_hit.min()) - 1)
                        r1 = min(nj - 1, int(rows_hit.max()) + 1)
                        c0 = max(0, int(cols_hit.min()) - 1)
                        c1 = min(ni - 1, int(cols_hit.max()) + 1)
                        sub_slices = (r0, r1 + 1, c0, c1 + 1)

                        lat_sub = lats_all[r0 : r1 + 1, c0 : c1 + 1]
                        lon_sub = lons_all[r0 : r1 + 1, c0 : c1 + 1]
                        clat_sub, clon_sub = _compute_exact_cell_corners_2d(lat_sub, lon_sub)

                        pts = np.column_stack([lon_sub.ravel(), lat_sub.ravel()])
                        inside = np.zeros(len(pts), dtype=bool)
                        for mp in mpl_paths:
                            inside |= mp.contains_points(pts)
                        fgz_mask_2d = inside.reshape(lat_sub.shape)

                        try:
                            dx_m = float(eccodes.codes_get(gid, "DxInMetres"))
                            dy_m = float(eccodes.codes_get(gid, "DyInMetres"))
                        except Exception:
                            dx_m, dy_m = 2539.703, 2539.703

                        grid_meta = {
                            "conus_nx": ni,
                            "conus_ny": nj,
                            "dx_meters": round(dx_m, 3),
                            "dy_meters": round(dy_m, 3),
                            "fgz_j_start": r0,
                            "fgz_i_start": c0,
                            "ny": int(lat_sub.shape[0]),
                            "nx": int(lat_sub.shape[1]),
                            "active_fgz_cells": int(np.sum(fgz_mask_2d)),
                        }

                    valid_utc, end_utc = _parse_grib_valid_and_end_utc(gid)
                    if end_utc in seen_ends:
                        continue
                    seen_ends.add(end_utc)

                    vals_1d = _eccodes_get_aligned_values(gid)
                    if vals_1d.size != ni * nj:
                        continue
                    vals_2d = vals_1d.reshape((nj, ni))
                    r0, r1_ex, c0, c1_ex = sub_slices
                    sub_k = vals_2d[r0:r1_ex, c0:c1_ex]
                    valid_k = (sub_k >= 180.0) & (sub_k <= 340.0) & fgz_mask_2d
                    sub_f = np.where(valid_k, np.round((sub_k - 273.15) * 9.0 / 5.0 + 32.0, 1), np.nan)
                    if np.any(np.isfinite(sub_f)):
                        decoded_2d[elem_key].append((valid_utc, end_utc, sub_f))
                except Exception:
                    pass
                finally:
                    eccodes.codes_release(gid)

    if sub_slices is None or fgz_mask_2d is None:
        print("  [!] Could not extract FGZ subarray from NDFD GRIB2.")
        return

    for k in ("min", "max"):
        decoded_2d[k].sort(key=lambda x: x[0])

    # Match each active synoptic cycle period (`min_1`, `max_1`, `min_2`, `max_2`) to its NDFD grid
    sample_eqs = next(iter(stations.values()))["cycles"][chosen_cyc]
    periods_out = {}

    for pk, eq in sample_eqs.items():
        kind = eq["kind"]
        target_vdate = get_verify_date_mst(chosen_init, eq["fhrs"])
        target_mid_u = chosen_init + datetime.timedelta(hours=0.5 * (eq["fhrs"][0] + eq["fhrs"][-1]))

        best_item = None
        best_score = 999.0
        for (v_utc, e_utc, arr_f) in decoded_2d.get(kind, []):
            mid_u = v_utc + 0.5 * (e_utc - v_utc)
            diff_h = abs((mid_u - target_mid_u).total_seconds()) / 3600.0
            ref_u = (e_utc - datetime.timedelta(hours=2)) if kind == "min" else mid_u
            msg_mst_date = ref_u.replace(tzinfo=datetime.timezone.utc).astimezone(az_tz).date()

            if msg_mst_date == target_vdate and diff_h <= 14.0:
                score = diff_h
            elif diff_h <= 8.5:
                score = diff_h + 4.0
            else:
                continue

            if score < best_score:
                best_score = score
                best_item = (v_utc, e_utc, arr_f)

        if best_item is not None:
            v_utc, e_utc, arr_f = best_item
            finite_vals = arr_f[np.isfinite(arr_f)]
            if finite_vals.size > 0:
                flat_list = [round(float(x), 1) if np.isfinite(x) else None for x in arr_f.ravel()]
                periods_out[pk] = {
                    "key": pk,
                    "kind": kind,
                    "label": eq["label"],
                    "verify_date": target_vdate.strftime("%a, %b %d"),
                    "ndfd_valid_start_utc": v_utc.strftime("%Y-%m-%d %H:%MZ"),
                    "ndfd_valid_end_utc": e_utc.strftime("%Y-%m-%d %H:%MZ"),
                    "min_f": round(float(np.min(finite_vals)), 1),
                    "max_f": round(float(np.max(finite_vals)), 1),
                    "values": flat_list,
                }

    # Also expose chronological NDFD grids directly (`all_ndfd_slices`) in case a user wants raw NDFD periods
    anchor_az = anchor_utc.replace(tzinfo=datetime.timezone.utc).astimezone(az_tz)
    payload = {
        "anchor_utc": anchor_utc.strftime("%Y-%m-%d %H:%MZ"),
        "anchor_cycle": f"{anchor_utc.hour:02d}Z",
        "anchor_mst": anchor_az.strftime("%a %b %d, %I:%M %p MST"),
        "ndfd_issues_utc": issue_labels,
        "hrrr_synoptic_cycle": chosen_cyc,
        "grid": grid_meta,
        "corner_lats": [round(float(x), 4) for x in clat_sub.ravel()],
        "corner_lons": [round(float(x), 4) for x in clon_sub.ravel()],
        "cwa_outline_rings": outline_rings,
        "periods": periods_out,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(
        f"  [NDFD-GRID] Wrote exact {grid_meta['nx']}x{grid_meta['ny']} FGZ NDFD 2.5km mesh "
        f"({grid_meta['active_fgz_cells']:,} active CWA cells, anchor {payload['anchor_utc']}, "
        f"{len(periods_out)} periods) to {out_path}."
    )


# ==============================================================================
# GLOBAL ENSEMBLES, CAUSAL MEMORY, AND OBSERVATIONS
# ==============================================================================
def fetch_live_global_ensembles(chosen_init: datetime.datetime, all_meta: dict) -> dict:
    """Fetches single-run Northern AZ slices of GFS 0.25°, 51-mem IFS ENS, and 31-mem GEFS ENS."""
    live = {"gfs": None, "ifs": None, "gefs": None}

    def _spatial_idx(ds):
        lats = np.asarray(ds["latitude"].values, dtype=np.float64)
        lons_raw = np.asarray(ds["longitude"].values, dtype=np.float64)
        lons = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)
        la_i = np.flatnonzero((lats >= AZ_LAT_MIN) & (lats <= AZ_LAT_MAX))
        lo_i = np.flatnonzero((lons >= AZ_LON_MIN) & (lons <= AZ_LON_MAX))
        s_lats, s_lons = lats[la_i], lons[lo_i]
        stn_yx = {
            sid: (int(np.argmin(np.abs(s_lats - float(m["lat"])))), int(np.argmin(np.abs(s_lons - float(m["lon"])))))
            for sid, m in all_meta.items()
        }
        return slice(int(la_i[0]), int(la_i[-1]) + 1), slice(int(lo_i[0]), int(lo_i[-1]) + 1), stn_yx

    try:
        ds_g = _open_dynamical_dataset_cached("noaa-gfs-forecast")
        inits = pd.to_datetime(ds_g["init_time"].values)
        cand = inits[inits <= pd.Timestamp(chosen_init)]
        if len(cand) > 0 and (pd.Timestamp(chosen_init) - cand[-1]) <= pd.Timedelta(hours=12):
            r_idx = int(len(cand) - 1)
            offset_h = int(round((pd.Timestamp(chosen_init) - cand[-1]).total_seconds() / 3600.0))
            l_hrs = np.round(pd.to_timedelta(ds_g["lead_time"].values).total_seconds() / 3600.0).astype(int)
            l_sel = np.flatnonzero((l_hrs >= 0) & (l_hrs <= 54))
            sl_la, sl_lo, stn_yx = _spatial_idx(ds_g)
            sl_le = slice(int(l_sel[0]), int(l_sel[-1]) + 1)
            t2m = _to_f(ds_g["temperature_2m"].isel(init_time=r_idx, lead_time=sl_le, latitude=sl_la, longitude=sl_lo).to_numpy().astype(np.float32), ds_g["temperature_2m"].attrs.get("units", ""))
            rh = ds_g["relative_humidity_2m"].isel(init_time=r_idx, lead_time=sl_le, latitude=sl_la, longitude=sl_lo).to_numpy().astype(np.float32) if "relative_humidity_2m" in ds_g.data_vars else None
            tcc = ds_g["total_cloud_cover_atmosphere"].isel(init_time=r_idx, lead_time=sl_le, latitude=sl_la, longitude=sl_lo).to_numpy().astype(np.float32) if "total_cloud_cover_atmosphere" in ds_g.data_vars else None
            live["gfs"] = {"lead_hrs": l_hrs[l_sel] - offset_h, "stn_yx": stn_yx, "t2m": t2m, "rh": rh, "tcc": tcc}
    except Exception as exc:
        print(f"  [!] Live GFS slice skipped: {exc}")

    target_00z = pd.Timestamp(datetime.datetime(chosen_init.year, chosen_init.month, chosen_init.day, 0) - datetime.timedelta(days=(1 if chosen_init.hour == 0 else 0)))
    for key, cat_id, has_h5 in (("ifs", "ecmwf-ifs-ens-forecast-15-day-0-25-degree", True), ("gefs", "noaa-gefs-forecast-35-day", False)):
        try:
            ds_e = _open_dynamical_dataset_cached(cat_id)
            inits = pd.to_datetime(ds_e["init_time"].values)
            cand = inits[inits <= target_00z]
            if len(cand) > 0 and (pd.Timestamp(chosen_init) - cand[-1]) <= pd.Timedelta(hours=36):
                r_idx = int(len(cand) - 1)
                offset_h = int(round((pd.Timestamp(chosen_init) - cand[-1]).total_seconds() / 3600.0))
                l_hrs = np.round(pd.to_timedelta(ds_e["lead_time"].values).total_seconds() / 3600.0).astype(int)
                l_sel = np.flatnonzero((l_hrs >= 0) & (l_hrs <= 78))
                sl_la, sl_lo, stn_yx = _spatial_idx(ds_e)
                sl_le = slice(int(l_sel[0]), int(l_sel[-1]) + 1)
                arr_t = ds_e["temperature_2m"].isel(init_time=r_idx, lead_time=sl_le, latitude=sl_la, longitude=sl_lo).transpose("lead_time", "ensemble_member", "latitude", "longitude").to_numpy().astype(np.float32)
                arr_t = _to_f(arr_t, ds_e["temperature_2m"].attrs.get("units", ""))
                h5_arr = None
                if has_h5 and "geopotential_height_500hpa" in ds_e.data_vars:
                    h5_arr = ds_e["geopotential_height_500hpa"].isel(init_time=r_idx, lead_time=sl_le, latitude=sl_la, longitude=sl_lo).transpose("lead_time", "ensemble_member", "latitude", "longitude").to_numpy().astype(np.float32)
                live[key] = {"eff_fhrs": l_hrs[l_sel] - offset_h, "stn_yx": stn_yx, "t2m": arr_t, "h500": h5_arr}
        except Exception as exc:
            print(f"  [!] Live {key.upper()} ENS slice skipped: {exc}")

    return live


def extract_live_mm_window(sid: str, fhrs: list, kind: str, live_mm: dict) -> dict:
    out = {}
    g = live_mm.get("gfs")
    if g and sid in g["stn_yx"]:
        iy, ix = g["stn_yx"][sid]
        pos = np.flatnonzero(np.isin(g["lead_hrs"], fhrs))
        if len(pos) > 0:
            ts = g["t2m"][pos, iy, ix]
            if np.any(np.isfinite(ts)):
                ext = float(np.nanmin(ts) if kind == "min" else np.nanmax(ts))
                out["gfs_ext"] = ext
                out["gfs_swing"] = float(np.clip(ext - float(ts[0]), -45.0, 45.0))
            if g["rh"] is not None:
                out["gfs_rh"] = float(np.nanmean(g["rh"][pos, iy, ix]))
            if g["tcc"] is not None:
                out["gfs_tcc"] = float(np.nanmean(g["tcc"][pos, iy, ix]))

    f0, f1 = fhrs[0] - 1, fhrs[-1] + 1
    for key in ("ifs", "gefs"):
        e = live_mm.get(key)
        if not e or sid not in e["stn_yx"]:
            continue
        iy, ix = e["stn_yx"][sid]
        pos = np.flatnonzero((e["eff_fhrs"] >= f0) & (e["eff_fhrs"] <= f1))
        if len(pos) == 0:
            continue
        sub = e["t2m"][pos, :, iy, ix]
        means = np.nanmean(sub, axis=1)
        if not np.any(np.isfinite(means)):
            continue
        k_ext = int(np.nanargmin(means) if kind == "min" else np.nanargmax(means))
        out[f"{key}_m"] = float(means[k_ext])
        out[f"{key}_c"] = float(np.nanmin(sub[:, 0]) if kind == "min" else np.nanmax(sub[:, 0]))
        out[f"{key}_sd"] = float(np.nanmean(np.nanstd(sub, axis=1)))
        q10, q90 = np.nanpercentile(sub[k_ext], [10, 90])
        out[f"{key}_p10"] = float(q10)
        out[f"{key}_p90"] = float(q90)
        if key == "ifs" and e["h500"] is not None:
            hsub = e["h500"][pos, :, iy, ix]
            out["ifs_h5m"] = float(np.nanmean(hsub))
            out["ifs_h5sd"] = float(np.nanmean(np.nanstd(hsub, axis=1)))
    return out


def compute_live_j4_memory_features(feats: dict, stn_hist: dict, obs_map: dict, chosen_cyc: str, verify_dt: datetime.date, h_slot: dict) -> dict:
    """Computes strictly causal (>=2d lag) error memory features for J4 Max T from verification_history + obs_map."""
    cutoff_iso = (verify_dt - datetime.timedelta(days=2)).isoformat()
    min_iso = (verify_dt - datetime.timedelta(days=35)).isoformat()
    med_h_off = float(h_slot.get("med_hrrr_off", 0.0))
    med_g_off = float(h_slot.get("med_glob_off", 0.0))

    ages, eh_l, eg_l = [], [], []
    latest_anom, latest_gap = 0.0, 99
    for d_iso in sorted(obs_map.keys()):
        if d_iso > cutoff_iso or d_iso < min_iso:
            continue
        obs_mx = obs_map[d_iso].get("max")
        if obs_mx is None:
            continue
        dt_d = datetime.date.fromisoformat(d_iso)
        gap = (verify_dt - dt_d).days
        if gap <= 5 and gap < latest_gap:
            latest_gap = gap
            latest_anom = float(np.clip(float(obs_mx) - float(feats["norm_t"]), -30.0, 30.0))
        rec = stn_hist.get(d_iso, {}).get(chosen_cyc, {}).get("max")
        if rec and rec.get("raw_f") is not None:
            age = float((datetime.date.fromisoformat(cutoff_iso) - dt_d).days)
            eh = float(np.clip(float(obs_mx) - (float(rec["raw_f"]) + med_h_off), -14.0, 14.0))
            g_raw = rec.get("glob_f", rec["raw_f"])
            eg = float(np.clip(float(obs_mx) - (float(g_raw) + med_g_off), -14.0, 14.0))
            ages.append(age)
            eh_l.append(eh)
            eg_l.append(eg)

    if ages:
        age_a = np.array(ages, dtype=np.float64)
        eh_a, eg_a = np.array(eh_l, dtype=np.float64), np.array(eg_l, dtype=np.float64)
        w7 = np.exp(-(math.log(2.0) / 7.0) * age_a)
        w10 = np.exp(-(math.log(2.0) / 10.0) * age_a)
        w14 = np.exp(-(math.log(2.0) / 14.0) * age_a)
        feats["lag_hrrr_bias_7d"] = float(np.sum(w7 * eh_a) / (np.sum(w7) + 2.5))
        feats["lag_hrrr_analog_bias_14d"] = float(np.sum(w14 * eh_a) / (np.sum(w14) + 2.0))
        feats["lag_global_bias_10d"] = float(np.sum(w10 * eg_a) / (np.sum(w10) + 2.5))
        feats["lag_global_vs_hrrr_skill_10d"] = float(np.sum(w10 * np.clip(np.abs(eh_a) - np.abs(eg_a), -8.0, 8.0)) / (np.sum(w10) + 2.5))
    else:
        feats["lag_hrrr_bias_7d"] = 0.0
        feats["lag_hrrr_analog_bias_14d"] = 0.0
        feats["lag_global_bias_10d"] = 0.0
        feats["lag_global_vs_hrrr_skill_10d"] = 0.0

    feats["lag_obs_anom_2d"] = latest_anom
    return feats


def compute_live_ewma_drift(stn_hist: dict, obs_map: dict, cyc: str, kind: str, verify_dt: datetime.date, base_key: str, halflife: float = 7.0, damp: float = 0.5) -> tuple:
    cutoff_iso = (verify_dt - datetime.timedelta(days=2)).isoformat()
    min_iso = (verify_dt - datetime.timedelta(days=23)).isoformat()
    decay = math.log(2.0) / halflife
    w_sum, wy_sum, cnt = 0.0, 0.0, 0
    for d_iso, obs_vals in obs_map.items():
        if d_iso > cutoff_iso or d_iso < min_iso:
            continue
        obs_v = obs_vals.get(kind)
        fcst_slot = stn_hist.get(d_iso, {}).get(cyc, {}).get(kind)
        if obs_v is None or not fcst_slot or fcst_slot.get(base_key) is None:
            continue
        age = float((datetime.date.fromisoformat(cutoff_iso) - datetime.date.fromisoformat(d_iso)).days)
        w = math.exp(-decay * age)
        err = float(np.clip(float(obs_v) - float(fcst_slot[base_key]), -8.0, 8.0))
        w_sum += w
        wy_sum += w * err
        cnt += 1
    if cnt == 0:
        return 0.0, 0
    return float(np.clip(damp * (wy_sum / (w_sum + 2.0)), -5.0, 5.0)), cnt


def fetch_synoptic_recent_obs_batch(session, stations: dict, syn_ids: list, start_dt: datetime.date, today_mst: datetime.date, now_utc: datetime.datetime, token: str) -> dict:
    """Aggregates UTC diurnal windows and gates Today's incomplete diurnal windows."""
    obs_maps = {sid: {} for sid in syn_ids}
    start_str = start_dt.strftime("%Y%m%d") + "0000"
    end_str = (today_mst + datetime.timedelta(days=1)).strftime("%Y%m%d") + "0600"
    today_iso = today_mst.isoformat()
    allow_today_min = (now_utc.date() > today_mst) or (now_utc.date() == today_mst and now_utc.hour >= 15)
    allow_today_max = (now_utc.date() > today_mst) or (now_utc.date() == today_mst and now_utc.hour >= 23)

    total_hours = max(24, ((today_mst - start_dt).days + 1) * 24 + 6)
    chunk_size = max(1, min(150, int(60000 // total_hours)))

    for idx in range(0, len(syn_ids), chunk_size):
        chunk = syn_ids[idx : idx + chunk_size]
        payload = synoptic_get_sequential(
            session, "stations/timeseries",
            {"stid": ",".join(chunk), "vars": "air_temp", "start": start_str, "end": end_str, "obtimezone": "UTC", "units": "english", "hfmetars": "1", "qc_checks": "synopticlabs", "restricted": "false"},
            token=token, timeout=60,
        )
        for stn_obj in payload.get("STATION", []):
            if stn_obj.get("RESTRICTED"):
                continue
            sid = str(stn_obj.get("STID", "")).strip().upper()
            obs = stn_obj.get("OBSERVATIONS", {})
            dts = obs.get("date_time", [])
            t_key = "air_temp_set_1" if "air_temp_set_1" in obs else next((k for k in obs if k.startswith("air_temp")), None)
            if not sid or not dts or not t_key or len(dts) != len(obs.get(t_key, [])):
                continue

            df = pd.DataFrame({"ts": pd.to_datetime(dts, utc=True, errors="coerce"), "temp": pd.to_numeric(obs[t_key], errors="coerce")}).dropna()
            df = df[(df["temp"] >= -55.0) & (df["temp"] <= 135.0)].sort_values("ts").reset_index(drop=True)
            if df.empty:
                continue
            if stations.get(sid, {}).get("meta", {}).get("network") == "CWOP" and len(df) >= 3:
                df["temp"] = despike_cwop_series(df["temp"], threshold_f=4.0)

            s_map = obs_maps.setdefault(sid, {})
            in_min = (df["ts"].dt.hour < 18) | ((df["ts"].dt.hour == 18) & (df["ts"].dt.minute == 0))
            min_sub = df[in_min].copy()
            min_sub["d_iso"] = min_sub["ts"].dt.strftime("%Y-%m-%d")
            for d_iso, grp in min_sub.groupby("d_iso"):
                if d_iso > today_iso or (d_iso == today_iso and not allow_today_min):
                    continue
                if len(grp) >= 6:
                    s_map.setdefault(d_iso, {"min": None, "max": None})["min"] = round(float(grp["temp"].min()), 1)

            ts_shift = df["ts"] - pd.Timedelta(hours=12)
            in_max = (ts_shift.dt.hour < 18) | ((ts_shift.dt.hour == 18) & (ts_shift.dt.minute == 0))
            max_sub = df[in_max].copy()
            max_sub["d_iso"] = ts_shift[in_max].dt.strftime("%Y-%m-%d")
            for d_iso, grp in max_sub.groupby("d_iso"):
                if d_iso > today_iso or (d_iso == today_iso and not allow_today_max):
                    continue
                if len(grp) >= 6:
                    s_map.setdefault(d_iso, {"min": None, "max": None})["max"] = round(float(grp["temp"].max()), 1)

            for d_iso, vals in s_map.items():
                mn_v, mx_v = vals.get("min"), vals.get("max")
                if mn_v is not None and mx_v is not None and (mx_v < mn_v or (mx_v - mn_v) > 75.0):
                    vals["min"], vals["max"] = None, None
    return obs_maps


def fetch_fhr_all_stations(init_dt: datetime.datetime, fhr: int, stations: dict) -> dict:
    session = create_sync_session()
    d_str, c_str, f_str = init_dt.strftime("%Y%m%d"), f"{init_dt.hour:02d}", f"{fhr:02d}"
    base_url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d_str}/conus/hrrr.t{c_str}z.wrfsfcf{f_str}.grib2"
    idx_resp = session.get(base_url + ".idx", timeout=15)
    if idx_resp.status_code != 200:
        return {}

    records = []
    for line in idx_resp.text.strip().splitlines():
        parts = line.split(":")
        if len(parts) >= 6:
            try:
                records.append((int(parts[1]), line))
            except ValueError:
                continue
    records.sort(key=lambda x: x[0])

    matched = []
    for i, (start_b, line) in enumerate(records):
        end_b = (records[i + 1][0] - 1) if (i + 1 < len(records)) else None
        for key, pat in HRRR_IDX_PATTERNS.items():
            if pat in line:
                matched.append((key, start_b, end_b))
                break
    if not matched:
        return {}

    matched.sort(key=lambda x: x[1])
    ranges = []
    cur_s, cur_e, cur_items = matched[0][1], matched[0][2], [(matched[0][0], matched[0][1])]
    for key, s_b, e_b in matched[1:]:
        if cur_e is not None and (s_b - cur_e) <= 262144:
            cur_e = e_b
            cur_items.append((key, s_b))
        else:
            ranges.append((cur_s, cur_e, cur_items))
            cur_s, cur_e, cur_items = s_b, e_b, [(key, s_b)]
    ranges.append((cur_s, cur_e, cur_items))

    station_grid_indices = None
    stn_out = {stn_id: {} for stn_id in stations}
    for r_start, r_end, items in ranges:
        hdr = {"Range": f"bytes={r_start}-{r_end}" if r_end is not None else f"bytes={r_start}-"}
        r = session.get(base_url, headers=hdr, timeout=20)
        if r.status_code not in (200, 206):
            continue
        buf = r.content
        for key, rec_start in items:
            offset = rec_start - r_start
            if offset < 0 or offset >= len(buf):
                continue
            gid = eccodes.codes_new_from_message(buf[offset:])
            if gid is None:
                continue
            try:
                if station_grid_indices is None:
                    g_shape_key = ("HRRR", int(eccodes.codes_get(gid, "Nx")), int(eccodes.codes_get(gid, "Ny")), len(stations))
                    station_grid_indices = _NBM_GRID_IDX_CACHE.get(g_shape_key)
                    if station_grid_indices is None:
                        lats = eccodes.codes_get_array(gid, "latitudes")
                        lons = eccodes.codes_get_array(gid, "longitudes")
                        lons_180 = np.where(lons > 180.0, lons - 360.0, lons)
                        station_grid_indices = {
                            sid: int(np.argmin((lats - s["meta"]["lat"]) ** 2 + ((lons_180 - s["meta"]["lon"]) * math.cos(math.radians(s["meta"]["lat"]))) ** 2))
                            for sid, s in stations.items()
                        }
                        _NBM_GRID_IDX_CACHE[g_shape_key] = station_grid_indices
                vals = _eccodes_get_aligned_values(gid)
                for sid, g_idx in station_grid_indices.items():
                    stn_out[sid][key] = float(vals[g_idx])
            finally:
                eccodes.codes_release(gid)
    return stn_out


def format_fhr_window_desc(init_dt: datetime.datetime, fhrs: list, az_tz: zoneinfo.ZoneInfo) -> str:
    fh0, fh1 = fhrs[0], fhrs[-1]
    v0_u = (init_dt + datetime.timedelta(hours=fh0)).replace(tzinfo=datetime.timezone.utc)
    v1_u = (init_dt + datetime.timedelta(hours=fh1)).replace(tzinfo=datetime.timezone.utc)
    return f"f{fh0:02d}–f{fh1:02d} ({v0_u.strftime('%HZ')}–{v1_u.strftime('%HZ')} / {v0_u.astimezone(az_tz).strftime('%I:%M %p').lstrip('0')}–{v1_u.astimezone(az_tz).strftime('%I:%M %p').lstrip('0')} MST, {len(fhrs)} hourly steps)"


def get_latest_obs_display(obs_map: dict, before_date: datetime.date) -> tuple:
    valid = sorted(d for d, v in obs_map.items() if d < before_date.isoformat() and v.get("min") is not None and v.get("max") is not None)
    if valid:
        b = valid[-1]
        return float(obs_map[b]["min"]), float(obs_map[b]["max"]), datetime.date.fromisoformat(b).strftime("%a, %b %d")
    return None, None, None


def _build_8d_verification_slice(
    stn_hist: dict,
    obs_map: dict,
    cyc: str,
    end_date: datetime.date,
    today_mst: datetime.date,
    week_offset: int,
) -> dict:
    """Builds one 8-day verification slice ending on `end_date` (`end_date - 7d` .. `end_date`)."""
    eval_dates = [end_date - datetime.timedelta(days=offset) for offset in range(7, -1, -1)]
    start_dt, end_dt = eval_dates[0], eval_dates[-1]
    range_label = f"{start_dt.strftime('%b %d')} – {end_dt.strftime('%b %d')}"
    slice_out = {
        "week_offset": week_offset,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "range_label": range_label,
        "min": [], "max": [],
        "min_mos_mae": None, "min_raw_mae": None, "min_super_mae": None, "min_hyper_mae": None,
        "min_nbm_mae": None, "min_ndfd_mae": None,
        "max_mos_mae": None, "max_raw_mae": None, "max_super_mae": None, "max_hyper_mae": None,
        "max_nbm_mae": None, "max_ndfd_mae": None,
    }
    for kind in ("min", "max"):
        e_mos, e_raw, e_sup, e_hyp, e_nbm, e_ndfd = [], [], [], [], [], []
        for dt in eval_dates:
            d_iso = dt.isoformat()
            fcst = stn_hist.get(d_iso, {}).get(cyc, {}).get(kind) or {}
            obs_v = obs_map.get(d_iso, {}).get(kind)
            mf, rf = fcst.get("mos_f"), fcst.get("raw_f")
            sf, hf = fcst.get("super_mos_f"), fcst.get("hyper_mos_f")
            nbmf, ndfdf = fcst.get("nbm_f"), fcst.get("ndfd_f")
            if obs_v is not None:
                if mf is not None: e_mos.append(abs(mf - obs_v))
                if rf is not None: e_raw.append(abs(rf - obs_v))
                if sf is not None: e_sup.append(abs(sf - obs_v))
                if hf is not None: e_hyp.append(abs(hf - obs_v))
                if nbmf is not None: e_nbm.append(abs(nbmf - obs_v))
                if ndfdf is not None: e_ndfd.append(abs(ndfdf - obs_v))
            slice_out[kind].append({
                "date": d_iso,
                "label": f"Today {dt.strftime('%m/%d')}" if dt == today_mst else dt.strftime("%a %m/%d"),
                "obs_f": obs_v,
                "mos_f": mf,
                "super_mos_f": sf,
                "hyper_mos_f": hf,
                "nbm_f": nbmf,
                "ndfd_f": ndfdf,
                "raw_f": rf,
                "init_utc": fcst.get("init_utc"),
                "ndfd_anchor_utc": fcst.get("ndfd_anchor_utc"),
                "ndfd_final": fcst.get("ndfd_final"),
            })
        if e_mos: slice_out[f"{kind}_mos_mae"] = round(float(np.mean(e_mos)), 2)
        if e_raw: slice_out[f"{kind}_raw_mae"] = round(float(np.mean(e_raw)), 2)
        if e_sup: slice_out[f"{kind}_super_mae"] = round(float(np.mean(e_sup)), 2)
        if e_hyp: slice_out[f"{kind}_hyper_mae"] = round(float(np.mean(e_hyp)), 2)
        if e_nbm: slice_out[f"{kind}_nbm_mae"] = round(float(np.mean(e_nbm)), 2)
        if e_ndfd: slice_out[f"{kind}_ndfd_mae"] = round(float(np.mean(e_ndfd)), 2)
    return slice_out


def build_station_7d_verification(stn_id: str, obs_map: dict, hist_records: dict, today_mst: datetime.date) -> dict:
    stn_hist = hist_records.get(stn_id, {})
    earliest_cutoff = today_mst - datetime.timedelta(days=HISTORY_RETENTION_DAYS)
    max_week_offsets = (HISTORY_RETENTION_DAYS // 7) + 1

    by_cycle = {}
    for cyc in ALL_CYCLES:
        pages = []
        for w_off in range(max_week_offsets):
            end_dt = today_mst - datetime.timedelta(days=7 * w_off)
            if end_dt < earliest_cutoff:
                break
            sl = _build_8d_verification_slice(stn_hist, obs_map, cyc, end_dt, today_mst, w_off)
            if w_off == 0:
                pages.append(sl)
            else:
                has_any_data = any(
                    any(
                        r.get(k) is not None
                        for k in ("obs_f", "mos_f", "super_mos_f", "hyper_mos_f", "nbm_f", "ndfd_f", "raw_f")
                    )
                    for kind in ("min", "max")
                    for r in sl[kind]
                )
                if has_any_data:
                    pages.append(sl)

        latest = pages[0]
        cyc_out = {
            "min": latest["min"],
            "max": latest["max"],
            "range_label": latest["range_label"],
            "start_date": latest["start_date"],
            "end_date": latest["end_date"],
            "min_mos_mae": latest["min_mos_mae"],
            "min_raw_mae": latest["min_raw_mae"],
            "min_super_mae": latest["min_super_mae"],
            "min_hyper_mae": latest["min_hyper_mae"],
            "min_nbm_mae": latest["min_nbm_mae"],
            "min_ndfd_mae": latest["min_ndfd_mae"],
            "max_mos_mae": latest["max_mos_mae"],
            "max_raw_mae": latest["max_raw_mae"],
            "max_super_mae": latest["max_super_mae"],
            "max_hyper_mae": latest["max_hyper_mae"],
            "max_nbm_mae": latest["max_nbm_mae"],
            "max_ndfd_mae": latest["max_ndfd_mae"],
            "page_count": len(pages),
            "pages": pages,
            "weeks": {str(pg["week_offset"]): pg for pg in pages},
        }

        full_dates = [today_mst - datetime.timedelta(days=d) for d in range(HISTORY_RETENTION_DAYS, -1, -1)]
        for kind in ("min", "max"):
            full_rows = []
            for dt in full_dates:
                d_iso = dt.isoformat()
                fcst = stn_hist.get(d_iso, {}).get(cyc, {}).get(kind) or {}
                obs_v = obs_map.get(d_iso, {}).get(kind)
                if obs_v is None and not fcst:
                    continue
                full_rows.append({
                    "date": d_iso,
                    "obs_f": obs_v,
                    "mos_f": fcst.get("mos_f"),
                    "super_mos_f": fcst.get("super_mos_f"),
                    "hyper_mos_f": fcst.get("hyper_mos_f"),
                    "nbm_f": fcst.get("nbm_f"),
                    "ndfd_f": fcst.get("ndfd_f"),
                    "raw_f": fcst.get("raw_f"),
                })
            for m_tag, field in (("mos", "mos_f"), ("super", "super_mos_f"), ("hyper", "hyper_mos_f"), ("nbm", "nbm_f"), ("ndfd", "ndfd_f"), ("raw", "raw_f")):
                w_mae, n_obs = _compute_recency_weighted_mae(full_rows, field, today_mst, halflife_days=BEST_SCHEMA_HALFLIFE_DAYS)
                cyc_out[f"{kind}_{m_tag}_wmae"] = round(float(w_mae), 3) if w_mae is not None else None
                cyc_out[f"{kind}_{m_tag}_wmae_n"] = int(n_obs)

        by_cycle[cyc] = cyc_out
    return by_cycle


def build_curated_latest_forecasts(all_stations_out: dict, synoptic_cycle: str = "", control_path: str = CONTROL_FILE) -> dict:
    if not os.path.exists(control_path):
        return all_stations_out
    with open(control_path, "r") as f:
        ctrl = json.load(f)

    schema = str(ctrl.get("_output_mos_schema", "hyper")).strip().lower()
    if schema not in ("original", "super", "hyper", "best_7d"):
        schema = "hyper"
    print(f"Building {OUT_JSON} using control schema: '{schema}'")

    curated = {}
    for city_label, raw_sid in ctrl.items():
        if city_label.startswith("_") or not raw_sid:
            continue
        sid = str(raw_sid).strip().upper()
        if sid not in all_stations_out or sid in curated:
            continue
        stn_src = all_stations_out[sid]
        chosen_periods = _select_periods_for_schema(stn_src, schema, synoptic_cycle)
        clean_periods = [
            {
                "key": p["key"], "kind": p["kind"], "label": p["label"], "fhrs": p["fhrs"],
                "window_desc": p["window_desc"], "verify_date": p["verify_date"],
                "raw_hrrr_f": p["raw_hrrr_f"], "mos_f": p["mos_f"], "mos_eq_f": p["mos_eq_f"],
                "used_raw_fallback": p["used_raw_fallback"], "delta_f": p["delta_f"],
                "holdout_mos_mae": p["holdout_mos_mae"], "holdout_raw_mae": p["holdout_raw_mae"],
                "breakdown": p["breakdown"],
            }
            for p in chosen_periods
        ]
        curated[sid] = {
            "id": stn_src["id"], "name": stn_src["name"], "network": stn_src["network"],
            "lat": stn_src["lat"], "lon": stn_src["lon"], "elev_ft": stn_src["elev_ft"],
            "obs_date_label": stn_src["obs_date_label"],
            "prev_obs_min": stn_src["prev_obs_min"], "prev_obs_max": stn_src["prev_obs_max"],
            "periods": clean_periods,
            "hourly_curve": stn_src["hourly_curve"],
            "past_7d_verification": stn_src["past_7d_verification"],
            "control_city": city_label,
        }
    return curated


def is_cycle_missing_in_history(
    init_dt: datetime.datetime,
    cyc: str,
    stations: dict,
    hist_records: dict,
    now_utc: datetime.datetime,
) -> tuple:
    """
    Checks whether >10% of stations are missing ANY MOS product (`mos_f`, `super_mos_f`,
    `hyper_mos_f`, or `raw_f`), `nbm_f`, or finalized `ndfd_f` for primary `min_1`/`max_1` windows.
    """
    sample_eqs = next(iter(stations.values()))["cycles"][cyc]
    checks = []
    for p_key in ("min_1", "max_1"):
        if p_key in sample_eqs:
            v_iso = get_verify_date_mst(init_dt, sample_eqs[p_key]["fhrs"]).isoformat()
            checks.append((v_iso, sample_eqs[p_key]["kind"]))
    if not checks:
        return (False, False, False)

    anchor_passed = now_utc >= get_ndfd_anchor_utc_for_run(init_dt, cyc)
    miss_mos, miss_nbm, miss_ndfd = 0, 0, 0
    mos_keys = ("mos_f", "super_mos_f", "hyper_mos_f", "raw_f")
    for sid in stations:
        stn_h = hist_records.get(sid, {})
        if any(
            any(stn_h.get(v_iso, {}).get(cyc, {}).get(kind, {}).get(mk) is None for mk in mos_keys)
            for v_iso, kind in checks
        ):
            miss_mos += 1
        if any(stn_h.get(v_iso, {}).get(cyc, {}).get(kind, {}).get("nbm_f") is None for v_iso, kind in checks):
            miss_nbm += 1
        if any(
            stn_h.get(v_iso, {}).get(cyc, {}).get(kind, {}).get("ndfd_f") is None
            or (anchor_passed and not stn_h.get(v_iso, {}).get(cyc, {}).get(kind, {}).get("ndfd_final", False))
            for v_iso, kind in checks
        ):
            miss_ndfd += 1

    denom = max(len(stations), 1)
    return (
        (miss_mos / denom) > 0.10,
        (miss_nbm / denom) > 0.10,
        (miss_ndfd / denom) > 0.10,
    )


def backfill_benchmarks_only_for_run(
    run_init: datetime.datetime,
    run_cyc: str,
    stations: dict,
    hist_records: dict,
    now_utc: datetime.datetime,
    need_nbm: bool,
    need_ndfd: bool,
) -> None:
    """Fast benchmark-only backfill: populates missing NBM and/or 09Z/21Z-anchored S3 NDFD without re-downloading HRRR."""
    sample_eqs = next(iter(stations.values()))["cycles"][run_cyc]
    target_periods = {pk: sample_eqs[pk] for pk in ("min_1", "max_1") if pk in sample_eqs}
    if not target_periods:
        return

    nbm_by_stn = fetch_nbm_for_hrrr_run(run_init, run_cyc, stations, primary_only=True) if need_nbm else {}
    if need_ndfd:
        ndfd_by_stn, ndfd_fin, anchor_tag = fetch_ndfd_for_hrrr_run(
            run_init, run_cyc, stations, now_utc=now_utc, allow_tgftp_fallback=False, primary_only=True
        )
    else:
        ndfd_by_stn, ndfd_fin, anchor_tag = {}, True, ""

    for sid in stations:
        stn_hist = hist_records.setdefault(sid, {})
        for p_key, eq in target_periods.items():
            kind = eq["kind"]
            v_iso = get_verify_date_mst(run_init, eq["fhrs"]).isoformat()
            cyc_slot = stn_hist.setdefault(v_iso, {}).setdefault(run_cyc, {})
            rec = cyc_slot.setdefault(kind, {"init_utc": run_init.strftime("%Y-%m-%d %H:%MZ")})
            if need_nbm and sid in nbm_by_stn and p_key in nbm_by_stn[sid]:
                rec["nbm_f"] = nbm_by_stn[sid][p_key]
            if need_ndfd and sid in ndfd_by_stn and p_key in ndfd_by_stn[sid]:
                rec["ndfd_f"] = ndfd_by_stn[sid][p_key]
                rec["ndfd_final"] = bool(ndfd_fin)
                rec["ndfd_anchor_utc"] = anchor_tag


def evaluate_synoptic_run(
    run_init: datetime.datetime,
    run_cyc: str,
    stations: dict,
    all_meta: dict,
    topo: dict,
    obs_maps: dict,
    hist_records: dict,
    super_packs: dict,
    hyper_packs: dict,
    reg_hyper: dict,
    az_tz: zoneinfo.ZoneInfo,
    today_mst: datetime.date,
    now_utc: datetime.datetime,
    build_full_output: bool = True,
    need_nbm: bool = True,
    need_ndfd: bool = True,
) -> dict:
    """
    Fetches HRRR + Global Ensembles (+ NBM/NDFD as needed), evaluates Original, Super, and Hyper MOS,
    updates hist_records with 09Z/21Z-anchored NDFD, and optionally returns all_stations_out.
    """
    fhrs_to_fetch = list(range(1, 37))
    with ThreadPoolExecutor(max_workers=16) as pool:
        fhr_results = dict(zip(fhrs_to_fetch, pool.map(lambda fh: fetch_fhr_all_stations(run_init, fh, stations), fhrs_to_fetch)))

    if not any(fhr_results.values()):
        print(f"  [!] Skipping {run_init.strftime('%Y-%m-%d %H:%MZ')}: HRRR GRIBs unavailable on AWS S3.")
        return {}

    live_mm = fetch_live_global_ensembles(run_init, all_meta)
    nbm_by_stn = (
        fetch_nbm_for_hrrr_run(run_init, run_cyc, stations, primary_only=(not build_full_output))
        if (build_full_output or need_nbm)
        else {}
    )
    if build_full_output or need_ndfd:
        ndfd_by_stn, ndfd_fin, anchor_tag = fetch_ndfd_for_hrrr_run(
            run_init, run_cyc, stations,
            now_utc=now_utc,
            allow_tgftp_fallback=build_full_output,
            primary_only=(not build_full_output),
        )
    else:
        ndfd_by_stn, ndfd_fin, anchor_tag = {}, True, get_ndfd_anchor_utc_for_run(run_init, run_cyc).strftime("%Y-%m-%d %H:%MZ")

    var_arrays_by_stn = {}
    sample_cycle_eqs = next(iter(stations.values()))["cycles"][run_cyc]
    base_feats_by_period = {p_key: {} for p_key in sample_cycle_eqs}

    for sid, s_info in stations.items():
        va = {}
        for vkey in HRRR_IDX_PATTERNS:
            arr = np.full(36, np.nan, dtype=np.float32)
            for fh in fhrs_to_fetch:
                val = fhr_results.get(fh, {}).get(sid, {}).get(vkey)
                if val is not None:
                    arr[fh - 1] = val
            va[vkey] = arr
        var_arrays_by_stn[sid] = va
        for p_key, eq in s_info["cycles"][run_cyc].items():
            bf = extract_period_features(va, eq, run_init, s_info["meta"])
            if bf:
                base_feats_by_period[p_key][sid] = bf

    all_stations_out = {}

    for sid, s_info in stations.items():
        meta = s_info["meta"]
        obs_map = obs_maps.get(sid, {})
        va = var_arrays_by_stn[sid]
        stn_hist = hist_records.setdefault(sid, {})
        super_pack = super_packs.get(sid, {})
        hyper_pack = hyper_packs.get(sid, {})

        hourly_curve = []
        if build_full_output:
            for fh in fhrs_to_fetch:
                kv = va["tmp_2m"][fh - 1]
                if not np.isnan(kv):
                    valid_az = (run_init + datetime.timedelta(hours=fh)).replace(tzinfo=datetime.timezone.utc).astimezone(az_tz)
                    hourly_curve.append({"fhr": fh, "time_mst": valid_az.strftime("%a %I %p"), "raw_temp_f": round((float(kv) - 273.15) * 9.0 / 5.0 + 32.0, 1)})

        orig_periods, super_periods, hyper_periods = [], [], []
        for p_key, eq in s_info["cycles"][run_cyc].items():
            if not build_full_output and p_key not in ("min_1", "max_1"):
                continue
            slot_key = f"{run_cyc}_{p_key}"
            bf_raw = base_feats_by_period[p_key].get(sid)
            if not bf_raw:
                continue
            feats = dict(bf_raw)
            kind = eq["kind"]
            verify_dt = get_verify_date_mst(run_init, eq["fhrs"])
            v_iso = verify_dt.isoformat()
            doy = pd.Timestamp(verify_dt).dayofyear
            win_desc = format_fhr_window_desc(run_init, eq["fhrs"], az_tz) if build_full_output else ""
            raw_val = float(feats["hrrr_ext_t"])

            # --- 1. Original MOS ---
            ols_eq_val = float(eq["intercept"] + sum(w * feats[v] for v, w in zip(eq["predictors"], eq["weights"])))
            ols_fb = float(eq["holdout_mos_mae"]) > float(eq["holdout_raw_mae"])
            ols_active = raw_val if ols_fb else ols_eq_val
            if build_full_output:
                ols_bd = [{"term": "Intercept", "value": 1.0, "weight": round(eq["intercept"], 4), "contrib": round(eq["intercept"], 2)}] + [
                    {"term": v, "value": round(feats[v], 2), "weight": round(w, 4), "contrib": round(feats[v] * w, 2)}
                    for v, w in zip(eq["predictors"], eq["weights"])
                ]
                p_orig = {
                    "key": p_key, "kind": kind, "label": eq["label"], "fhrs": eq["fhrs"], "window_desc": win_desc,
                    "verify_date": verify_dt.strftime("%a, %b %d"), "raw_hrrr_f": round(raw_val, 1),
                    "mos_f": round(ols_active, 1), "mos_eq_f": round(ols_eq_val, 1), "used_raw_fallback": ols_fb,
                    "delta_f": round(ols_active - raw_val, 1),
                    "holdout_mos_mae": eq["holdout_mos_mae"], "holdout_raw_mae": eq["holdout_raw_mae"],
                    "breakdown": ols_bd,
                }
                orig_periods.append(p_orig)

            # Enrich features for Super & Hyper MOS
            feats = add_physics_features(feats, va, eq["fhrs"])
            feats = add_v3_trajectory_features(feats, va, eq)
            feats = compute_single_run_meso_features(feats, meta, topo[sid], base_feats_by_period[p_key])

            # --- 2. Super MOS ---
            sp_slot = super_pack.get(slot_key)
            super_active, super_base = ols_active, ols_eq_val
            if sp_slot:
                x_v2 = apply_winsor_vec(feats, PHYSICS_V2_COLS, sp_slot["stats"])
                r_res = float(x_v2 @ sp_slot["w_ridge"] + sp_slot["b_ridge"])
                g_res = float(sp_slot["gbdt"].predict(x_v2.reshape(1, -1))[0])
                super_base = raw_val + 0.5 * r_res + 0.5 * g_res
                ew_adj, ew_cnt = compute_live_ewma_drift(stn_hist, obs_map, run_cyc, kind, verify_dt, "super_base_f", halflife=7.0, damp=0.5)
                sp_fb = float(sp_slot["holdout_mos_mae"]) > float(sp_slot["holdout_raw_mae"])
                super_active = raw_val if sp_fb else (super_base + ew_adj)
                if build_full_output:
                    contribs = (x_v2 - sp_slot["x_mean"]) * sp_slot["w_ridge"] * 0.5
                    top_idx = np.argsort(np.abs(contribs))[::-1][:6]
                    super_periods.append({
                        "key": p_key, "kind": kind, "label": eq["label"], "fhrs": eq["fhrs"], "window_desc": win_desc,
                        "verify_date": verify_dt.strftime("%a, %b %d"), "raw_hrrr_f": round(raw_val, 1),
                        "mos_f": round(super_active, 1), "mos_eq_f": round(super_base, 1), "used_raw_fallback": sp_fb,
                        "delta_f": round(super_active - raw_val, 1),
                        "holdout_mos_mae": sp_slot["holdout_mos_mae"], "holdout_raw_mae": sp_slot["holdout_raw_mae"],
                        "ridge_alpha": sp_slot["ridge_alpha"], "ewma_obs_days": ew_cnt,
                        "breakdown": [
                            {"term": "Raw HRRR Anchor", "value": round(raw_val, 1), "weight": 1.0, "contrib": round(raw_val, 2)},
                            {"term": "Ridge Linear Residual (50% wt)", "value": round(r_res, 2), "weight": 0.5, "contrib": round(0.5 * r_res, 2)},
                            {"term": "L1-GBDT Nonlinear Residual (50% wt)", "value": round(g_res, 2), "weight": 0.5, "contrib": round(0.5 * g_res, 2)},
                            {"term": f"Causal EWMA Drift ({ew_cnt}d obs)", "value": round(ew_adj, 2), "weight": 1.0, "contrib": round(ew_adj, 2)},
                        ],
                        "top_drivers": [
                            {"term": PHYSICS_V2_COLS[i], "value": round(float(x_v2[i]), 2), "weight": round(float(sp_slot["w_ridge"][i]), 4), "contrib": round(float(contribs[i]), 2)}
                            for i in top_idx
                        ],
                    })
            elif build_full_output:
                super_periods.append(p_orig)

            # --- 3. Hyper MOS (J2 Min T / J4 Max T) ---
            hp_slot = hyper_pack.get(slot_key)
            hyper_active, hyper_base, s82_val = super_active, super_base, raw_val
            if hp_slot:
                anen_med, anen_iqr = eval_analog_single(feats, doy, hp_slot["analog_pack"])
                feats["anen_med_res"] = anen_med
                feats["anen_iqr_res"] = anen_iqr
                feats = add_static_pooled_features_single(feats, meta, topo[sid])
                mm_win = extract_live_mm_window(sid, eq["fhrs"], kind, live_mm)
                feats = attach_super82_single(feats, doy, mm_win, hp_slot["bias_harmonics"])
                s82_val = float(feats["super82_mean_bc_t"])
                if kind == "max":
                    feats = compute_live_j4_memory_features(feats, stn_hist, obs_map, run_cyc, verify_dt, hp_slot)

                x_h = apply_winsor_vec(feats, hp_slot["cols"], hp_slot["stats"])
                p_lin = raw_val + float(x_h @ hp_slot["w_lin"] + hp_slot["b_lin"])
                p_lgb = raw_val + lgb_predict_from_str(hp_slot["lgb_str"], x_h)
                p_cat = raw_val + cb_predict_from_bytes(hp_slot["cb_bytes"], x_h)

                reg_slot = reg_hyper.get(slot_key)
                if reg_slot and reg_slot.get("lgb_str"):
                    x_reg = apply_winsor_vec(feats, reg_slot["cols"], reg_slot["stats"])
                    p_reg = raw_val + lgb_predict_from_str(reg_slot["lgb_str"], x_reg)
                else:
                    p_reg = p_lgb
                p_anen = raw_val + anen_med

                w_st = hp_slot["w_stack"]
                if kind == "max" and hp_slot.get("gp_pack"):
                    q25 = lgb_predict_from_str(hp_slot["q25_str"], x_h)
                    q75 = lgb_predict_from_str(hp_slot["q75_str"], x_h)
                    p_tuk = raw_val + 0.20 * q25 + 0.60 * (p_lgb - raw_val) + 0.20 * q75
                    gp = hp_slot["gp_pack"]
                    x_gp = apply_winsor_vec(feats, GLOBAL_PEER_COLS, gp["stats"])
                    p_gp = s82_val + 0.55 * float(x_gp @ gp["w_ridge"] + gp["b_ridge"]) + 0.45 * lgb_predict_from_str(gp["lgb_str"], x_gp)
                    cands = np.array([p_lin, p_lgb, p_cat, p_reg, p_anen, p_tuk, p_gp], dtype=np.float64)
                    comp_names = [
                        "Robust Ridge+Huber MOS", "LightGBM L1 Trees", "CatBoost Symmetric L1",
                        "Regional Pooled Peer MOS", "Historical Analog Twin",
                        "Tukey Quantile GBDT (Q25/Q50/Q75)", "82-Member Global Peer MOS",
                    ]
                else:
                    cands = np.array([p_lin, p_lgb, p_cat, p_reg, p_anen], dtype=np.float64)
                    comp_names = [
                        "Robust Ridge+Huber MOS", "LightGBM L1 Trees", "CatBoost Symmetric L1",
                        "Regional Pooled Peer MOS", "Historical Analog Twin",
                    ]

                hyper_base = float(cands @ w_st)
                h_ew_adj, h_ew_cnt = compute_live_ewma_drift(stn_hist, obs_map, run_cyc, kind, verify_dt, "hyper_base_f", halflife=12.0, damp=0.45)
                hp_fb = float(hp_slot["holdout_mos_mae"]) > float(hp_slot["holdout_raw_mae"])
                hyper_active = raw_val if hp_fb else (hyper_base + h_ew_adj)

                if build_full_output:
                    h_bd = [{"term": "Raw HRRR Anchor", "value": round(raw_val, 1), "weight": 1.0, "contrib": round(raw_val, 2)}]
                    for cname, cval, cwt in zip(comp_names, cands, w_st):
                        res_c = float(cval - raw_val)
                        h_bd.append({"term": cname, "value": round(res_c, 2), "weight": round(float(cwt), 3), "contrib": round(res_c * float(cwt), 2)})
                    h_bd.append({"term": f"Causal Analog EWMA ({h_ew_cnt}d obs)", "value": round(h_ew_adj, 2), "weight": 1.0, "contrib": round(h_ew_adj, 2)})

                    lin_c = (x_h - hp_slot["x_mean"]) * hp_slot["w_lin"]
                    top_h = np.argsort(np.abs(lin_c))[::-1][:6]
                    hyper_periods.append({
                        "key": p_key, "kind": kind, "label": eq["label"], "fhrs": eq["fhrs"], "window_desc": win_desc,
                        "verify_date": verify_dt.strftime("%a, %b %d"), "raw_hrrr_f": round(raw_val, 1),
                        "mos_f": round(hyper_active, 1), "mos_eq_f": round(hyper_base, 1), "used_raw_fallback": hp_fb,
                        "delta_f": round(hyper_active - raw_val, 1),
                        "holdout_mos_mae": hp_slot["holdout_mos_mae"], "holdout_raw_mae": hp_slot["holdout_raw_mae"],
                        "hyper_arch": hp_slot["arch"], "super82_mean_f": round(s82_val, 1),
                        "super82_spread_f": round(float(feats["super82_spread_t"]), 2), "ewma_obs_days": h_ew_cnt,
                        "breakdown": h_bd,
                        "top_drivers": [
                            {"term": hp_slot["cols"][i], "value": round(float(x_h[i]), 2), "weight": round(float(hp_slot["w_lin"][i]), 4), "contrib": round(float(lin_c[i]), 2)}
                            for i in top_h
                        ],
                    })
            elif build_full_output:
                hyper_periods.append(super_periods[-1])

            cyc_slot = stn_hist.setdefault(v_iso, {}).setdefault(run_cyc, {})
            if p_key in ("min_1", "max_1") or kind not in cyc_slot:
                prev_rec = cyc_slot.get(kind, {}) or {}
                nbm_val = nbm_by_stn.get(sid, {}).get(p_key, prev_rec.get("nbm_f"))
                has_new_ndfd = p_key in ndfd_by_stn.get(sid, {})
                ndfd_val = ndfd_by_stn[sid][p_key] if has_new_ndfd else prev_rec.get("ndfd_f")
                ndfd_is_fin = bool(ndfd_fin) if has_new_ndfd else bool(prev_rec.get("ndfd_final", False))
                ndfd_anc = anchor_tag if has_new_ndfd else prev_rec.get("ndfd_anchor_utc", anchor_tag)
                cyc_slot[kind] = {
                    "mos_f": round(ols_active, 1),
                    "super_mos_f": round(super_active, 1),
                    "super_base_f": round(super_base, 2),
                    "hyper_mos_f": round(hyper_active, 1),
                    "hyper_base_f": round(hyper_base, 2),
                    "nbm_f": nbm_val,
                    "ndfd_f": ndfd_val,
                    "ndfd_final": ndfd_is_fin,
                    "ndfd_anchor_utc": ndfd_anc,
                    "glob_f": round(s82_val, 2),
                    "raw_f": round(raw_val, 1),
                    "used_raw_fallback": ols_fb,
                    "init_utc": run_init.strftime("%Y-%m-%d %H:%MZ"),
                }

        if build_full_output:
            prune_cutoff = (today_mst - datetime.timedelta(days=HISTORY_RETENTION_DAYS)).isoformat()
            for old_iso in [d for d in stn_hist if d < prune_cutoff]:
                del stn_hist[old_iso]

            last_min, last_max, obs_date_lbl = get_latest_obs_display(obs_map, today_mst)
            all_stations_out[sid] = {
                "id": sid, "name": meta["name"], "network": meta["network"],
                "lat": meta["lat"], "lon": meta["lon"], "elev_ft": meta["elev_ft"],
                "obs_date_label": obs_date_lbl,
                "prev_obs_min": round(last_min, 1) if last_min is not None else None,
                "prev_obs_max": round(last_max, 1) if last_max is not None else None,
                "periods": orig_periods,
                "models": {
                    "original": {"periods": orig_periods},
                    "super": {"periods": super_periods},
                    "hyper": {"periods": hyper_periods},
                },
                "benchmarks": {
                    "nbm": nbm_by_stn.get(sid, {}),
                    "ndfd": ndfd_by_stn.get(sid, {}),
                },
                "hourly_curve": hourly_curve,
                "past_7d_verification": build_station_7d_verification(sid, obs_map, hist_records, today_mst),
            }

    return all_stations_out


def main():
    t0_wall = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest-only", action="store_true", help="Rebuild docs/latest_forecasts.json from docs/all_forecasts.json only.")
    parser.add_argument("--backfill-days", type=int, default=0, help="Trigger backfill across the full 60-day verification window for ALL missing systems.")
    parser.add_argument("--max-mos-backfill-runs", type=int, default=DEFAULT_MAX_MOS_BACKFILL_RUNS, help="Max full 36-fhr HRRR+Ensemble MOS cycles to evaluate per workflow run before checkpointing.")
    parser.add_argument("--max-backfill-minutes", type=float, default=DEFAULT_MAX_BACKFILL_MINUTES, help="Wall-clock safety cutoff (minutes) for backfilling so the active cycle and git commit always succeed.")
    args = parser.parse_args()

    token = get_synoptic_token()
    with open(EQ_FILE, "r") as f:
        eq_bundle = json.load(f)
    stations = eq_bundle["stations"]
    for sid, s in stations.items():
        s["meta"]["elev_ft"] = normalize_station_elev(sid, s["meta"].get("elev_ft", 5000))
    all_meta = {sid: s["meta"] for sid, s in stations.items()}
    topo = build_neighbor_topology(all_meta)

    now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    az_tz = zoneinfo.ZoneInfo("America/Phoenix")
    now_az = datetime.datetime.now(az_tz)
    today_mst = now_az.date()

    latest_syn = now_utc.replace(minute=0, second=0, microsecond=0) - datetime.timedelta(hours=(now_utc.hour % 6))
    chosen_init, chosen_cyc = None, None
    for back_hrs in range(0, 24, 6):
        cand = latest_syn - datetime.timedelta(hours=back_hrs)
        probe = fetch_fhr_all_stations(cand, 36, stations)
        if probe and "tmp_2m" in next(iter(probe.values())):
            chosen_init, chosen_cyc = cand, f"{cand.hour:02d}Z"
            break
    if chosen_init is None:
        raise RuntimeError("Could not find a complete synoptic HRRR run on AWS S3.")
    print(f"Active HRRR Cycle: {chosen_init.strftime('%Y-%m-%d %H:%MZ')} ({chosen_cyc})")

    full_bf_span = max(args.backfill_days, HISTORY_RETENTION_DAYS) if args.backfill_days > 0 else 0

    obs_lookback_days = max(HISTORY_RETENTION_DAYS + 25, 25 + full_bf_span)
    session = create_sync_session()
    syn_ids = [sid for sid, s in stations.items() if s["meta"].get("network") != "AZCLIMATE"]
    coop_ids = [sid for sid, s in stations.items() if s["meta"].get("network") == "AZCLIMATE"]
    obs_maps = {}
    if syn_ids:
        obs_maps.update(fetch_synoptic_recent_obs_batch(session, stations, syn_ids, today_mst - datetime.timedelta(days=obs_lookback_days), today_mst, now_utc, token))
    if coop_ids:
        obs_maps.update(fetch_coop_obs_batch(session, stations, coop_ids, today_mst - datetime.timedelta(days=obs_lookback_days), today_mst))

    hist_records = {}
    if os.path.exists(HIST_JSON):
        hb = json.load(open(HIST_JSON, "r"))
        old_ver = hb.get("schema_version")
        if old_ver in (2, 3, HIST_SCHEMA_VERSION):
            hist_records = {k: v for k, v in hb.get("records", {}).items() if k in stations}
            if old_ver == 2:
                print("Migrating verification_history.json v2 -> v4: purging old nbm_f/ndfd_f values (keeping all MOS history).")
                for stn_d in hist_records.values():
                    for cyc_d in stn_d.values():
                        if not isinstance(cyc_d, dict):
                            continue
                        for kind_d in cyc_d.values():
                            if not isinstance(kind_d, dict):
                                continue
                            for slot_d in kind_d.values():
                                if isinstance(slot_d, dict):
                                    slot_d.pop("nbm_f", None)
                                    slot_d.pop("ndfd_f", None)
                                    slot_d.pop("ndfd_final", None)
                                    slot_d.pop("ndfd_anchor_utc", None)
            elif old_ver == 3:
                print("Migrating verification_history.json v3 -> v4: clearing pre-anchor ndfd_f so 09Z/21Z finalized NDFD anchors re-sync cleanly (keeping 100% of MOS & NBM history).")
                for stn_d in hist_records.values():
                    for cyc_d in stn_d.values():
                        if not isinstance(cyc_d, dict):
                            continue
                        for kind_d in cyc_d.values():
                            if not isinstance(kind_d, dict):
                                continue
                            for slot_d in kind_d.values():
                                if isinstance(slot_d, dict):
                                    slot_d.pop("ndfd_f", None)
                                    slot_d.pop("ndfd_final", None)
                                    slot_d.pop("ndfd_anchor_utc", None)

    reg_hyper = {}
    reg_pkl = os.path.join(HYPER_DIR, "_regional_pooled.pkl")
    if os.path.exists(reg_pkl):
        reg_hyper = pickle.load(open(reg_pkl, "rb")).get("regional", {})

    super_packs, hyper_packs = {}, {}
    for sid in stations:
        safe_sid = "".join(c for c in sid if c.isalnum() or c in ("_", "-"))
        sp_path = os.path.join(SUPER_DIR, f"{safe_sid}.pkl")
        hp_path = os.path.join(HYPER_DIR, f"{safe_sid}.pkl")
        super_packs[sid] = pickle.load(open(sp_path, "rb")) if os.path.exists(sp_path) else {}
        hyper_packs[sid] = pickle.load(open(hp_path, "rb")) if os.path.exists(hp_path) else {}

    if full_bf_span > 0:
        start_back = chosen_init - datetime.timedelta(days=full_bf_span + 1)
        cand_inits = []
        cur = start_back
        while cur < chosen_init:
            cand_inits.append(cur)
            cur += datetime.timedelta(hours=6)

        backfill_plan = []
        for dt_i in cand_inits:
            cyc_i = f"{dt_i.hour:02d}Z"
            need_mos, need_nbm, need_ndfd = is_cycle_missing_in_history(dt_i, cyc_i, stations, hist_records, now_utc)
            if need_mos or need_nbm or need_ndfd:
                backfill_plan.append((dt_i, cyc_i, need_mos, need_nbm, need_ndfd))

        total_mos_needed = sum(1 for x in backfill_plan if x[2])
        print(
            f"Backfill requested ({full_bf_span}d window): {len(backfill_plan)}/{len(cand_inits)} cycles queued "
            f"({total_mos_needed} need full Original/Super/Hyper MOS; max {args.max_mos_backfill_runs} MOS runs per job)."
        )

        mos_done = 0
        for idx, (bf_init, bf_cyc, need_mos, need_nbm, need_ndfd) in enumerate(backfill_plan, 1):
            elapsed_min = (time.monotonic() - t0_wall) / 60.0
            if elapsed_min >= args.max_backfill_minutes:
                print(
                    f"  [Checkpoint] Reached {elapsed_min:.1f} min wall-clock budget "
                    f"(completed {mos_done}/{total_mos_needed} MOS backfills). Saving progress; re-run backfill_7d to continue."
                )
                break

            if need_mos:
                if mos_done >= args.max_mos_backfill_runs:
                    if need_nbm or need_ndfd:
                        tags = "+".join([t for t, fl in (("NBM", need_nbm), ("NDFD", need_ndfd)) if fl])
                        print(f"  [Backfill {idx}/{len(backfill_plan)}] Fast {tags}-only backfill for {bf_init.strftime('%Y-%m-%d %H:%MZ')} ({bf_cyc})...")
                        backfill_benchmarks_only_for_run(
                            bf_init, bf_cyc, stations, hist_records, now_utc, need_nbm=need_nbm, need_ndfd=need_ndfd,
                        )
                    continue

                mos_done += 1
                print(
                    f"  [MOS Backfill {mos_done}/{min(total_mos_needed, args.max_mos_backfill_runs)} | "
                    f"Queue {idx}/{len(backfill_plan)}] Full Original+Super+Hyper MOS eval for "
                    f"{bf_init.strftime('%Y-%m-%d %H:%MZ')} ({bf_cyc})..."
                )
                evaluate_synoptic_run(
                    bf_init, bf_cyc, stations, all_meta, topo, obs_maps, hist_records,
                    super_packs, hyper_packs, reg_hyper, az_tz, today_mst, now_utc,
                    build_full_output=False, need_nbm=need_nbm, need_ndfd=need_ndfd,
                )
            else:
                tags = "+".join([t for t, fl in (("NBM", need_nbm), ("NDFD", need_ndfd)) if fl])
                print(f"  [Backfill {idx}/{len(backfill_plan)}] Fast {tags}-only backfill for {bf_init.strftime('%Y-%m-%d %H:%MZ')} ({bf_cyc})...")
                backfill_benchmarks_only_for_run(
                    bf_init, bf_cyc, stations, hist_records, now_utc, need_nbm=need_nbm, need_ndfd=need_ndfd,
                )

        remaining_mos = max(0, total_mos_needed - mos_done)
        if remaining_mos > 0:
            print(f"  [Checkpoint] {remaining_mos} historical MOS cycles remain—trigger `backfill_7d` again after this commit to backfill the next batch.")

    refresh_newly_finalized_ndfd_anchors(chosen_init, now_utc, stations, hist_records, lookback_hours=48)

    print(f"Evaluating active HRRR + Global Ensemble + NBM + NDFD cycle: {chosen_init.strftime('%Y-%m-%d %H:%MZ')} ({chosen_cyc})...")
    all_stations_out = evaluate_synoptic_run(
        chosen_init, chosen_cyc, stations, all_meta, topo, obs_maps, hist_records,
        super_packs, hyper_packs, reg_hyper, az_tz, today_mst, now_utc,
        build_full_output=True, need_nbm=True, need_ndfd=True,
    )

    try:
        build_and_write_fgz_ndfd_grid_json(chosen_init, chosen_cyc, now_utc, stations, az_tz, out_path=NDFD_GRID_OUT_JSON)
    except Exception as exc:
        print(f"  [!] NDFD FGZ native grid export warning: {exc}")

    base_meta = {
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "updated_mst": now_az.strftime("%Y-%m-%d %I:%M %p MST"),
        "hrrr_init_utc": chosen_init.strftime("%Y-%m-%d %H:%MZ"),
        "synoptic_cycle": chosen_cyc,
    }

    curated_latest_out = build_curated_latest_forecasts(all_stations_out, synoptic_cycle=chosen_cyc)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(HIST_JSON, "w") as f:
        json.dump({"schema_version": HIST_SCHEMA_VERSION, "updated_utc": base_meta["updated_utc"], "records": hist_records}, f, separators=(",", ":"))
    with open(ALL_OUT_JSON, "w") as f:
        json.dump({**base_meta, "stations": all_stations_out}, f, separators=(",", ":"))
    with open(OUT_JSON, "w") as f:
        json.dump({**base_meta, "stations": curated_latest_out}, f, indent=2)

    print(f"Wrote {len(all_stations_out)} stations to {ALL_OUT_JSON} and {len(curated_latest_out)} control stations to {OUT_JSON}.")


if __name__ == "__main__":
    main()
