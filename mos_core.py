"""
mos_core.py — Unified Core for Northern AZ HRRR Original, Super, and Hyper MOS.
Handles un-estimated COOP + Synoptic observations, station topology, HRRR v2/v3
trajectory physics, 82-member global ensemble features (51 IFS + 31 GEFS + GFS),
and causal error-memory features with zero code duplication.
"""
import datetime
import io
import math
import os
import re
import time

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

SYNOPTIC_BASE = "https://api.synopticdata.com/v2"
IEM_DAILY_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py"
IEM_DAILY_TXT_URL = "https://mesonet.agron.iastate.edu/api/1/daily.txt"
IEM_AZCOOP_GEOJSON = "https://mesonet.agron.iastate.edu/geojson/network/AZ_COOP.geojson"
IEM_AZCLIMATE_GEOJSON = "https://mesonet.agron.iastate.edu/geojson/network/AZCLIMATE.geojson"

ALL_CYCLES = ("00Z", "06Z", "12Z", "18Z")
AZ_LAT_MIN, AZ_LAT_MAX = 33.40, 37.30
AZ_LON_MIN, AZ_LON_MAX = -115.10, -108.70

SYNTHETIC_COOP_IDS = {"AZ0000", "AZ3010", "AZ7855", "AZ9439"}
SYNTHETIC_COOP_PREFIXES = ("AZC",)

# Authoritative inner-canyon / valley floor elevation overrides where DEM/metadata had rim errors
ELEVATION_OVERRIDES_FT = {
    "AZ6471": 2530,  # Phantom Ranch (Grand Canyon inner gorge floor)
}

NETWORK_PRIORITY = {
    "AZ_ASOS":   1,
    "AZCLIMATE": 2,
    "USCRN":     3,
    "RAWS":      4,
    "AZ_DCP":    4,
    "SNOTEL":    5,
    "RWIS":      6,
    "ALERT":     7,
    "CWOP":      8,
}

CYCLE_PERIODS = {
    "00Z": [
        {"key": "min_1", "kind": "min", "label": "Morning Min (Day 1)",   "fhrs": [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]},
        {"key": "max_1", "kind": "max", "label": "Afternoon Max (Day 1)", "fhrs": [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]},
        {"key": "min_2", "kind": "min", "label": "Morning Min (Day 2)",   "fhrs": [28, 29, 30, 31, 32, 33, 34, 35, 36]},
    ],
    "06Z": [
        {"key": "min_1", "kind": "min", "label": "Morning Min (Day 1)",   "fhrs": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
        {"key": "max_1", "kind": "max", "label": "Afternoon Max (Day 1)", "fhrs": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]},
        {"key": "min_2", "kind": "min", "label": "Morning Min (Day 2)",   "fhrs": [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]},
    ],
    "12Z": [
        {"key": "max_1", "kind": "max", "label": "Afternoon Max (Today)", "fhrs": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]},
        {"key": "min_1", "kind": "min", "label": "Morning Min (Day 1)",   "fhrs": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]},
        {"key": "max_2", "kind": "max", "label": "Afternoon Max (Day 1)", "fhrs": [29, 30, 31, 32, 33, 34, 35, 36]},
    ],
    "18Z": [
        {"key": "max_1", "kind": "max", "label": "Afternoon Max (Today)", "fhrs": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
        {"key": "min_1", "kind": "min", "label": "Morning Min (Day 1)",   "fhrs": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]},
        {"key": "max_2", "kind": "max", "label": "Afternoon Max (Day 1)", "fhrs": [23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]},
    ],
}

CANDIDATE_PREDICTORS = [
    "hrrr_ext_t", "hrrr_win_dp2m", "hrrr_win_dpd", "hrrr_win_rh",
    "hrrr_tmp_500", "hrrr_tmp_700", "hrrr_hgt_500", "hrrr_thick_1000_500", "hrrr_lapse_500_700",
    "hrrr_lcdc", "hrrr_mcdc", "hrrr_hcdc", "hrrr_tcdc", "hrrr_dlwrf", "hrrr_dswrf",
    "hrrr_pwat", "hrrr_qpf_in", "hrrr_snow_in",
    "hrrr_u10_kt", "hrrr_v10_kt", "hrrr_wspd10_kt", "hrrr_wspd700_kt",
    "sin_doy_1", "cos_doy_1", "sin_doy_2", "cos_doy_2", "norm_t",
]

PHYSICS_V2_COLS = CANDIDATE_PREDICTORS + [
    "hrrr_min_dp2m", "hrrr_t_minus_mindp", "rci_clear_calm", "rci_dry",
    "snow_clear_calm", "inv_proxy_700_2m", "wspd10_log", "hrrr_t_swing",
    "hrrr_dpt_drop", "u10_x_rci", "v10_x_rci", "inv_x_rci",
]

V3_EXTRA_COLS = [
    "ext_pos_frac", "ext_minus_win_mean", "ext_3hr_diff",
    "wspd_at_ext", "tcdc_at_ext", "rh_at_ext", "dlwrf_at_ext", "rci_at_ext",
    "wspd10_max_win", "tcdc_max_win", "d_tmp700_win", "abs_d_tmp700_win",
    "d_hgt500_win", "d_pwat_win", "pre_mean_t", "pre_dswrf_mean", "evap_cool_proxy",
]
PHYSICS_V3_COLS = PHYSICS_V2_COLS + V3_EXTRA_COLS

SPATIAL_ANEN_COLS = [
    "meso_ridge_t_diff", "meso_reg_t_anom", "meso_reg_t_spread",
    "meso_upwind_snow", "meso_reg_tcdc", "meso_reg_qpf",
    "anen_med_res", "anen_iqr_res",
]
HRRR_HYPER_COLS = PHYSICS_V3_COLS + SPATIAL_ANEN_COLS

MM_ITER2_COLS = [
    "gfs_bc_diff_hrrr", "gfs_win_rh_diff", "gfs_tcdc_diff", "gfs_t_swing",
    "ifs_mean_bc_diff_hrrr", "ifs_ctrl_bc_diff_hrrr", "ifs_ens_std_t",
    "ifs_ens_iqr_t", "ifs_ens_skew_t", "ifs_p10_bc_diff_hrrr", "ifs_p90_bc_diff_hrrr",
    "ifs_h500_diff", "ifs_h500_std", "mm_consensus_diff_hrrr", "mm_3way_spread",
    "mm_has_gfs", "mm_has_ifs",
]
GEFS_SUPER82_COLS = [
    "gefs_mean_bc_diff_hrrr", "gefs_ctrl_bc_diff_hrrr", "gefs_ens_std_t",
    "gefs_p10_bc_diff_hrrr", "gefs_p90_bc_diff_hrrr", "ifs_minus_gefs_diff",
    "super82_mean_diff_hrrr", "super82_spread_t", "super82_skew_t",
    "super82_sig_to_spread", "mm_4way_spread", "mm_has_gefs",
]
SUPER82_COLS = HRRR_HYPER_COLS + MM_ITER2_COLS + GEFS_SUPER82_COLS  # Used by J2 (Min T)

CAUSAL_MEM_COLS = [
    "lag_hrrr_bias_7d", "lag_hrrr_analog_bias_14d",
    "lag_global_bias_10d", "lag_global_vs_hrrr_skill_10d", "lag_obs_anom_2d",
]
FULL_J4_COLS = SUPER82_COLS + CAUSAL_MEM_COLS  # Used by J4 (Max T)

GLOBAL_PEER_COLS = [
    "ifs_mean_bc_t", "ifs_ctrl_bc_t", "gefs_mean_bc_t", "gfs_bc_t",
    "ifs_ens_std_t", "gefs_ens_std_t", "ifs_h500_m_clean", "ifs_h500_std",
    "gfs_rh_clean", "gfs_tcc_clean", "gfs_t_swing",
    "sin_doy_1", "cos_doy_1", "sin_doy_2", "cos_doy_2", "norm_t",
]

STATIC_POOLED_COLS = [
    "stn_elev_kft", "stn_lat", "stn_lon", "stn_elev_rel_reg",
    "stn_relief_span_kft", "stn_clim_amp", "stn_is_coop",
]

REGIME_KERNEL_COLS = [
    "rci_clear_calm", "hrrr_tcdc", "wspd10_log",
    "hrrr_snow_in", "hrrr_tmp_700", "d_tmp700_win",
]

ANALOG_MATCH_COLS = [
    "hrrr_ext_t", "rci_clear_calm", "hrrr_tcdc", "wspd10_log",
    "hrrr_snow_in", "inv_proxy_700_2m", "hrrr_win_dpd", "d_tmp700_win",
]

_AZ_COOP_CATALOG_CACHE = None


def normalize_station_elev(sid: str, elev_raw, is_meters_hint: bool = False) -> int:
    s = str(sid).strip().upper()
    if s in ELEVATION_OVERRIDES_FT:
        return ELEVATION_OVERRIDES_FT[s]
    if elev_raw is None:
        return 5000
    val = float(elev_raw)
    if is_meters_hint and val < 3900.0:
        val *= 3.28084
    if val > 12700.0:
        val /= 3.28084
    return int(round(val))


def is_synthetic_coop_station(sid: str, name: str = "") -> bool:
    s = str(sid).strip().upper()
    n = str(name).strip().lower()
    if s in SYNTHETIC_COOP_IDS or any(s.startswith(p) for p in SYNTHETIC_COOP_PREFIXES):
        return True
    return ("climate division" in n) or ("arizona average" in n)


def create_sync_session(pool_size: int = 24) -> requests.Session:
    s = requests.Session()
    retries = Retry(total=4, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504], raise_on_status=False)
    adapter = HTTPAdapter(max_retries=retries, pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def get_synoptic_token() -> str:
    token = os.environ.get("SYNOPTIC_TOKEN", "").strip()
    if not token:
        raise RuntimeError("SYNOPTIC_TOKEN environment variable is missing. Set it in GitHub Actions Secrets.")
    return token


def synoptic_get_sequential(session: requests.Session, endpoint: str, params: dict, token: str, timeout: int = 60) -> dict:
    q_params = dict(params)
    q_params["token"] = token
    url = f"{SYNOPTIC_BASE}/{endpoint.lstrip('/')}"
    try:
        resp = session.get(url, params=q_params, timeout=timeout)
        time.sleep(0.35)
        if resp.status_code != 200:
            raise RuntimeError(f"Synoptic HTTP {resp.status_code} on {endpoint}")
        payload = resp.json()
        summary = payload.get("SUMMARY", {})
        if summary.get("RESPONSE_CODE") not in (1, 2):
            msg = str(summary.get("RESPONSE_MESSAGE", "Unknown Synoptic error")).replace(token, "***")
            raise RuntimeError(f"Synoptic API error on {endpoint}: {msg}")
        return payload
    except Exception as exc:
        raise RuntimeError(str(exc).replace(token, "***")) from None


def get_verify_date_mst(init_dt: datetime.datetime, fhrs: list) -> datetime.date:
    mid_fh = fhrs[len(fhrs) // 2]
    return (init_dt + datetime.timedelta(hours=mid_fh) - datetime.timedelta(hours=7)).date()


def eval_harmonic_norm(w: list, doy: int) -> float:
    return float(w[0] + w[1] * math.cos(2.0 * math.pi * doy / 365.25) + w[2] * math.sin(2.0 * math.pi * doy / 365.25))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def despike_cwop_series(temps: pd.Series, threshold_f: float = 4.0) -> pd.Series:
    if len(temps) < 3:
        return temps
    med = temps.rolling(window=5, center=True, min_periods=3).median()
    return temps.where((temps - med).abs() <= threshold_f, med)


def parse_timeseries_diurnal_df(stn_obj: dict, apply_spike_filter: bool = False, min_obs_per_window: int = 6) -> pd.DataFrame:
    obs = stn_obj.get("OBSERVATIONS", {})
    dts = obs.get("date_time", [])
    t_key = "air_temp_set_1" if "air_temp_set_1" in obs else next((k for k in obs if k.startswith("air_temp")), None)
    if not dts or not t_key:
        return pd.DataFrame()
    temps = obs.get(t_key, [])
    if len(dts) != len(temps):
        return pd.DataFrame()

    df = pd.DataFrame({"ts": pd.to_datetime(dts, utc=True, errors="coerce"), "temp": pd.to_numeric(temps, errors="coerce")}).dropna()
    df = df[(df["temp"] >= -55.0) & (df["temp"] <= 135.0)].sort_values("ts").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()
    if apply_spike_filter and len(df) >= 3:
        df["temp"] = despike_cwop_series(df["temp"], threshold_f=4.0)

    in_min = (df["ts"].dt.hour < 18) | ((df["ts"].dt.hour == 18) & (df["ts"].dt.minute == 0))
    min_df = df[in_min].copy()
    min_df["date"] = min_df["ts"].dt.tz_localize(None).dt.normalize()
    min_agg = min_df.groupby("date")["temp"].agg(obs_min="min", min_cnt="count")
    min_agg = min_agg[min_agg["min_cnt"] >= min_obs_per_window][["obs_min"]]

    ts_shift = df["ts"] - pd.Timedelta(hours=12)
    in_max = (ts_shift.dt.hour < 18) | ((ts_shift.dt.hour == 18) & (ts_shift.dt.minute == 0))
    max_df = df[in_max].copy()
    max_df["date"] = ts_shift[in_max].dt.tz_localize(None).dt.normalize()
    max_agg = max_df.groupby("date")["temp"].agg(obs_max="max", max_cnt="count")
    max_agg = max_agg[max_agg["max_cnt"] >= min_obs_per_window][["obs_max"]]

    out = min_agg.join(max_agg, how="outer").sort_index()
    if out.empty:
        return pd.DataFrame()
    both = out["obs_min"].notna() & out["obs_max"].notna()
    bad = both & ((out["obs_max"] < out["obs_min"]) | ((out["obs_max"] - out["obs_min"]) > 75.0))
    out.loc[bad, ["obs_min", "obs_max"]] = np.nan
    out = out.dropna(how="all").round(1)
    out.index.name = "date"
    return out


def fetch_az_coop_catalog(session: requests.Session = None) -> list:
    global _AZ_COOP_CATALOG_CACHE
    if _AZ_COOP_CATALOG_CACHE is not None:
        return _AZ_COOP_CATALOG_CACHE
    sess = session or create_sync_session()
    resp = sess.get(IEM_AZCOOP_GEOJSON, timeout=30)
    resp.raise_for_status()
    entries = []
    for feat in resp.json().get("features", []):
        coop_id = str(feat.get("id", "")).strip().upper()
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [None, None])
        lon, lat = coords[0], coords[1]
        if not coop_id or lat is None or lon is None:
            continue
        elev_m = props.get("elevation")
        entries.append({
            "az_coop_id": coop_id,
            "name": str(props.get("sname", coop_id)).strip(),
            "lat": float(lat),
            "lon": float(lon),
            "elev_ft": int(round(float(elev_m) * 3.28084)) if elev_m is not None else None,
            "wfo": str(props.get("wfo", "")).strip().upper(),
            "county": str(props.get("county", "")).strip().title(),
            "archive_begin": props.get("archive_begin"),
            "archive_end": props.get("archive_end"),
        })
    _AZ_COOP_CATALOG_CACHE = entries
    return entries


def resolve_physical_az_coop(meta: dict, catalog: list) -> dict:
    if meta.get("az_coop_id"):
        t_id = str(meta["az_coop_id"]).strip().upper()
        for entry in catalog:
            if entry["az_coop_id"] == t_id:
                return entry
    lat0, lon0 = float(meta["lat"]), float(meta["lon"])
    cos_lat = math.cos(math.radians(lat0))
    best_entry, best_km = None, 999.0
    for entry in catalog:
        dist_km = math.hypot((entry["lat"] - lat0) * 111.132, (entry["lon"] - lon0) * 111.320 * cos_lat)
        if dist_km < best_km:
            best_km, best_entry = dist_km, entry
    return best_entry if (best_entry is not None and best_km <= 6.0) else None


def _is_truthy_flag(val) -> bool:
    return False if pd.isna(val) else str(val).strip().lower() in ("true", "t", "1", "yes", "y", "e")


def _parse_iem_daily_csv(csv_text: str, filter_estimated: bool = False) -> pd.DataFrame:
    if not csv_text or len(csv_text.strip()) < 25:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(csv_text), comment="#", na_values=["M", "T", " ", "", "None", "null"])
    if df.empty:
        return pd.DataFrame()
    df.columns = [c.strip().lower() for c in df.columns]
    stn_col = next((c for c in ["station", "stid", "id"] if c in df.columns), None)
    date_col = next((c for c in ["day", "date"] if c in df.columns), None)
    min_col = next((c for c in ["min_temp_f", "low", "tmin"] if c in df.columns), None)
    max_col = next((c for c in ["max_temp_f", "high", "tmax"] if c in df.columns), None)
    if not date_col or not min_col or not max_col:
        return pd.DataFrame()

    df["obs_min"] = pd.to_numeric(df[min_col], errors="coerce")
    df["obs_max"] = pd.to_numeric(df[max_col], errors="coerce")
    if filter_estimated:
        est_cols = [c for c in df.columns if "estim" in c]
        for ec in est_cols:
            is_est = df[ec].map(_is_truthy_flag)
            if "min" in ec:
                df.loc[is_est, "obs_min"] = np.nan
            elif "max" in ec:
                df.loc[is_est, "obs_max"] = np.nan
            elif "precip" not in ec and "snow" not in ec:
                df.loc[is_est, ["obs_min", "obs_max"]] = np.nan

    df["date"] = pd.DatetimeIndex(pd.to_datetime(df[date_col], errors="coerce")).tz_localize(None).normalize()
    df = df.dropna(subset=["date"])
    df.loc[(df["obs_min"] < -55.0) | (df["obs_min"] > 135.0), "obs_min"] = np.nan
    df.loc[(df["obs_max"] < -55.0) | (df["obs_max"] > 135.0), "obs_max"] = np.nan
    bad = df["obs_min"].notna() & df["obs_max"].notna() & ((df["obs_max"] < df["obs_min"]) | ((df["obs_max"] - df["obs_min"]) > 75.0))
    df.loc[bad, ["obs_min", "obs_max"]] = np.nan
    df = df.dropna(subset=["obs_min", "obs_max"], how="all")
    if df.empty:
        return pd.DataFrame()
    keep_cols = ["date", "obs_min", "obs_max"]
    if stn_col:
        df["station"] = df[stn_col].astype(str).str.strip().str.upper()
        keep_cols.insert(0, "station")
    return df[keep_cols].round(1)


def fetch_raw_az_coop_daily_df(stn_id: str, meta: dict, start_date: str, end_date: str, session: requests.Session = None) -> pd.DataFrame:
    if is_synthetic_coop_station(stn_id, meta.get("name", "")):
        return pd.DataFrame()
    sess = session or create_sync_session()
    catalog = fetch_az_coop_catalog(sess)
    coop_match = resolve_physical_az_coop(meta, catalog)
    s_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d") - datetime.timedelta(days=2)
    e_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d")

    if coop_match is not None:
        resp = sess.get(
            IEM_DAILY_URL,
            params={"network": "AZ_COOP", "stations": coop_match["az_coop_id"], "sts": s_dt.strftime("%Y-%m-%d"), "ets": e_dt.strftime("%Y-%m-%d"), "var": "max_temp_f,min_temp_f", "format": "csv", "na": "M"},
            timeout=30,
        )
        time.sleep(2.1)
        if resp.status_code == 200:
            parsed = _parse_iem_daily_csv(resp.text, filter_estimated=False)
            if not parsed.empty:
                return parsed[["date", "obs_min", "obs_max"]].drop_duplicates("date").sort_values("date").set_index("date")

    iem_id = meta.get("iem_id", stn_id)
    if re.match(r"^AZ\d{4}$", str(iem_id).upper()):
        frames = []
        for yr in range(s_dt.year, e_dt.year + 1):
            resp = sess.get(IEM_DAILY_TXT_URL, params={"network": "AZCLIMATE", "station": iem_id, "year": yr}, timeout=30)
            time.sleep(0.4)
            if resp.status_code == 200:
                p = _parse_iem_daily_csv(resp.text, filter_estimated=True)
                if not p.empty:
                    frames.append(p)
        if frames:
            comb = pd.concat(frames, ignore_index=True)
            comb = comb[(comb["date"] >= pd.Timestamp(s_dt)) & (comb["date"] <= pd.Timestamp(e_dt))]
            if not comb.empty:
                return comb[["date", "obs_min", "obs_max"]].drop_duplicates("date").sort_values("date").set_index("date")
    return pd.DataFrame()


def fetch_coop_obs_batch(session: requests.Session, stations: dict, coop_ids: list, start_dt: datetime.date, end_dt: datetime.date) -> dict:
    obs_maps = {sid: {} for sid in coop_ids}
    if not coop_ids:
        return obs_maps
    catalog = fetch_az_coop_catalog(session)
    coop_to_sid = {}
    for sid in coop_ids:
        m = resolve_physical_az_coop(stations[sid]["meta"], catalog)
        if m is not None:
            coop_to_sid[m["az_coop_id"]] = sid

    if coop_to_sid:
        try:
            resp = session.get(
                IEM_DAILY_URL,
                params={"network": "AZ_COOP", "stations": ",".join(sorted(coop_to_sid.keys())), "sts": start_dt.isoformat(), "ets": end_dt.isoformat(), "var": "max_temp_f,min_temp_f", "format": "csv", "na": "M"},
                timeout=35,
            )
            time.sleep(2.1)
            if resp.status_code == 200:
                parsed = _parse_iem_daily_csv(resp.text, filter_estimated=False)
                if not parsed.empty and "station" in parsed.columns:
                    for _, row in parsed.iterrows():
                        sid = coop_to_sid.get(row["station"])
                        if sid:
                            obs_maps[sid][row["date"].strftime("%Y-%m-%d")] = {
                                "min": None if pd.isna(row["obs_min"]) else round(float(row["obs_min"]), 1),
                                "max": None if pd.isna(row["obs_max"]) else round(float(row["obs_max"]), 1),
                            }
        except Exception as exc:
            print(f"  [!] Batched AZ_COOP fetch warning: {exc}")

    target_set = set(coop_ids)
    cur_d = start_dt
    while cur_d <= end_dt:
        d_iso = cur_d.isoformat()
        if any(d_iso not in obs_maps[s] or obs_maps[s][d_iso].get("min") is None or obs_maps[s][d_iso].get("max") is None for s in coop_ids):
            try:
                resp = session.get(IEM_DAILY_TXT_URL, params={"network": "AZCLIMATE", "date": d_iso}, timeout=25)
                time.sleep(0.45)
                if resp.status_code == 200:
                    parsed = _parse_iem_daily_csv(resp.text, filter_estimated=True)
                    if not parsed.empty and "station" in parsed.columns:
                        for _, row in parsed.iterrows():
                            sid = row["station"]
                            if sid in target_set:
                                slot = obs_maps[sid].setdefault(d_iso, {"min": None, "max": None})
                                if slot["min"] is None and not pd.isna(row["obs_min"]):
                                    slot["min"] = round(float(row["obs_min"]), 1)
                                if slot["max"] is None and not pd.isna(row["obs_max"]):
                                    slot["max"] = round(float(row["obs_max"]), 1)
            except Exception:
                pass
        cur_d += datetime.timedelta(days=1)
    return obs_maps


# ==============================================================================
# HRRR PREDICTORS: BASE, SUPER (v2), AND HYPER (v3 TRAJECTORY + SPATIAL + ANEN)
# ==============================================================================
def _bounded_val(arr, fh: int, lo: float, hi: float, default: float = np.nan) -> float:
    if arr is None:
        return default
    idx = fh - 1
    if 0 <= idx < len(arr):
        v = float(arr[idx])
        if not np.isnan(v) and lo <= v <= hi:
            return v
    return default


def extract_period_features(var_arrays: dict, period: dict, init_dt: datetime.datetime, meta: dict) -> dict:
    if "tmp_2m" not in var_arrays:
        return {}
    n_fhrs = len(var_arrays["tmp_2m"])
    fhrs = period["fhrs"]
    if any((fh - 1) >= n_fhrs for fh in fhrs):
        return {}

    def val_at(vkey: str, fh: int, default=np.nan) -> float:
        arr = var_arrays.get(vkey)
        idx = fh - 1
        if arr is None or idx < 0 or idx >= len(arr):
            return default
        v = float(arr[idx])
        return default if np.isnan(v) else v

    def k_to_f(k): return (k - 273.15) * 9.0 / 5.0 + 32.0 if (180.0 <= k <= 340.0) else np.nan
    def k_to_c(k): return (k - 273.15) if (180.0 <= k <= 340.0) else np.nan
    def ms_to_kt(ms): return ms * 1.94384

    temps = [k_to_f(val_at("tmp_2m", fh)) for fh in fhrs]
    if any(np.isnan(t) for t in temps):
        return {}
    hrrr_ext_t = min(temps) if period["kind"] == "min" else max(temps)

    def win_mean(vkey: str, conv=lambda x: x, default=0.0) -> float:
        vals = [conv(val_at(vkey, fh)) for fh in fhrs]
        valid = [v for v in vals if not np.isnan(v)]
        return float(np.mean(valid)) if valid else default

    win_t = float(np.mean(temps))
    win_dp = win_mean("dpt_2m", k_to_f, default=win_t - 15.0)
    win_rh = float(np.clip(win_mean("rh_2m", default=45.0), 0.0, 100.0))
    u10 = float(np.clip(win_mean("u_10m", ms_to_kt, default=0.0), -90.0, 90.0))
    v10 = float(np.clip(win_mean("v_10m", ms_to_kt, default=0.0), -90.0, 90.0))
    u700 = win_mean("u_700", ms_to_kt, default=0.0)
    v700 = win_mean("v_700", ms_to_kt, default=0.0)
    tmp_500 = win_mean("tmp_500", k_to_c, default=-20.0)
    tmp_700 = win_mean("tmp_700", k_to_c, default=-5.0)
    hgt_500 = float(np.clip(win_mean("hgt_500", default=5700.0), 4800.0, 6200.0))
    hgt_1000 = win_mean("hgt_1000", default=150.0)

    apcp_end = val_at("apcp", fhrs[-1], default=0.0)
    apcp_beg = val_at("apcp", max(1, fhrs[0] - 6), default=0.0)
    qpf_in = float(np.clip(max(0.0, (apcp_end - apcp_beg) / 25.4), 0.0, 10.0))

    verify_date = get_verify_date_mst(init_dt, fhrs)
    doy = pd.Timestamp(verify_date).dayofyear
    w_clim = meta["clim_min_w"] if period["kind"] == "min" else meta["clim_max_w"]

    return {
        "hrrr_ext_t": hrrr_ext_t,
        "hrrr_win_temp": win_t,
        "hrrr_win_dp2m": win_dp,
        "hrrr_win_dpd": win_t - win_dp,
        "hrrr_win_rh": win_rh,
        "hrrr_u10_kt": u10,
        "hrrr_v10_kt": v10,
        "hrrr_wspd10_kt": float(np.clip(math.hypot(u10, v10), 0.0, 110.0)),
        "hrrr_wspd700_kt": float(np.clip(math.hypot(u700, v700), 0.0, 160.0)),
        "hrrr_lcdc": float(np.clip(win_mean("lcdc", default=0.0), 0.0, 100.0)),
        "hrrr_mcdc": float(np.clip(win_mean("mcdc", default=0.0), 0.0, 100.0)),
        "hrrr_hcdc": float(np.clip(win_mean("hcdc", default=0.0), 0.0, 100.0)),
        "hrrr_tcdc": float(np.clip(win_mean("tcdc", default=0.0), 0.0, 100.0)),
        "hrrr_tmp_500": tmp_500,
        "hrrr_tmp_700": tmp_700,
        "hrrr_hgt_500": hgt_500,
        "hrrr_thick_1000_500": float(np.clip(hgt_500 - hgt_1000, 4700.0, 6100.0)),
        "hrrr_lapse_500_700": tmp_500 - tmp_700,
        "hrrr_pwat": float(np.clip(win_mean("pwat", default=8.0), 0.0, 75.0)),
        "hrrr_qpf_in": qpf_in,
        "hrrr_snow_in": float(np.clip(win_mean("snod", lambda m: m * 39.3701, default=0.0), 0.0, 120.0)),
        "hrrr_dlwrf": float(np.clip(win_mean("dlwrf", default=220.0), 80.0, 550.0)),
        "hrrr_dswrf": float(np.clip(win_mean("dswrf", default=0.0), 0.0, 1350.0)),
        "sin_doy_1": math.sin(2.0 * math.pi * doy / 365.25),
        "cos_doy_1": math.cos(2.0 * math.pi * doy / 365.25),
        "sin_doy_2": math.sin(4.0 * math.pi * doy / 365.25),
        "cos_doy_2": math.cos(4.0 * math.pi * doy / 365.25),
        "norm_t": eval_harmonic_norm(w_clim, doy),
    }


def add_physics_features(feats: dict, var_arrays: dict, fhrs: list) -> dict:
    dpt_arr, tmp_arr = var_arrays.get("dpt_2m"), var_arrays.get("tmp_2m")
    dpts = [(_bounded_val(dpt_arr, fh, 180.0, 340.0) - 273.15) * 9.0 / 5.0 + 32.0 for fh in fhrs]
    valid_dpts = [d for d in dpts if not np.isnan(d)]
    min_td = float(min(valid_dpts)) if valid_dpts else feats["hrrr_win_dp2m"]
    start_td = dpts[0] if not np.isnan(dpts[0]) else feats["hrrr_win_dp2m"]

    start_t = (_bounded_val(tmp_arr, fhrs[0], 180.0, 340.0) - 273.15) * 9.0 / 5.0 + 32.0
    if np.isnan(start_t):
        start_t = feats["hrrr_win_temp"]
    t_ext = feats["hrrr_ext_t"]

    tcdc = np.clip(feats["hrrr_tcdc"], 0.0, 100.0)
    wspd = max(0.0, feats["hrrr_wspd10_kt"])
    dpd = max(0.0, feats["hrrr_win_dpd"])
    rci = (1.0 - tcdc / 100.0) * math.exp(-wspd / 5.0)
    inv_proxy = (feats["hrrr_tmp_700"] * 9.0 / 5.0 + 32.0) - t_ext

    feats["hrrr_min_dp2m"] = min_td
    feats["hrrr_t_minus_mindp"] = t_ext - min_td
    feats["rci_clear_calm"] = rci
    feats["rci_dry"] = rci * dpd
    feats["snow_clear_calm"] = (1.0 if feats["hrrr_snow_in"] >= 0.2 else 0.0) * rci
    feats["inv_proxy_700_2m"] = inv_proxy
    feats["wspd10_log"] = math.log1p(wspd)
    feats["hrrr_t_swing"] = t_ext - start_t
    feats["hrrr_dpt_drop"] = start_td - min_td
    feats["u10_x_rci"] = feats["hrrr_u10_kt"] * rci
    feats["v10_x_rci"] = feats["hrrr_v10_kt"] * rci
    feats["inv_x_rci"] = inv_proxy * rci
    return feats


def add_v3_trajectory_features(feats: dict, var_arrays: dict, period: dict) -> dict:
    fhrs, kind = period["fhrs"], period["kind"]
    tmp_arr = var_arrays.get("tmp_2m")
    u10_arr, v10_arr = var_arrays.get("u_10m"), var_arrays.get("v_10m")
    tcdc_arr, rh_arr = var_arrays.get("tcdc"), var_arrays.get("rh_2m")
    dlwrf_arr, dswrf_arr = var_arrays.get("dlwrf"), var_arrays.get("dswrf")
    t700_arr, h500_arr, pwat_arr = var_arrays.get("tmp_700"), var_arrays.get("hgt_500"), var_arrays.get("pwat")

    temps = [(_bounded_val(tmp_arr, fh, 180.0, 340.0) - 273.15) * 9.0 / 5.0 + 32.0 for fh in fhrs]
    valid_pairs = [(i, fh, t) for i, (fh, t) in enumerate(zip(fhrs, temps)) if not np.isnan(t)]
    if valid_pairs:
        ext_pos_idx, ext_fh, ext_t = min(valid_pairs, key=lambda x: x[2]) if kind == "min" else max(valid_pairs, key=lambda x: x[2])
        ext_pos_frac = ext_pos_idx / max(1, len(fhrs) - 1)
        sorted_t = sorted([x[2] for x in valid_pairs], reverse=(kind == "max"))
        ext_3hr_diff = float(np.clip(ext_t - float(np.mean(sorted_t[: min(3, len(sorted_t))])), -15.0, 15.0))
    else:
        ext_fh, ext_t, ext_pos_frac, ext_3hr_diff = fhrs[len(fhrs) // 2], feats["hrrr_ext_t"], 0.5, 0.0

    u_ext, v_ext = _bounded_val(u10_arr, ext_fh, -60.0, 60.0), _bounded_val(v10_arr, ext_fh, -60.0, 60.0)
    wspd_ext = math.hypot(u_ext * 1.94384, v_ext * 1.94384) if not (np.isnan(u_ext) or np.isnan(v_ext)) else feats["hrrr_wspd10_kt"]
    tcdc_ext = _bounded_val(tcdc_arr, ext_fh, 0.0, 100.0, feats["hrrr_tcdc"])
    rh_ext = _bounded_val(rh_arr, ext_fh, 0.0, 100.0, feats["hrrr_win_rh"])
    dlwrf_ext = _bounded_val(dlwrf_arr, ext_fh, 80.0, 550.0, feats["hrrr_dlwrf"])
    rci_ext = (1.0 - tcdc_ext / 100.0) * math.exp(-max(0.0, wspd_ext) / 5.0)

    wspds_win, tcdcs_win = [], []
    for fh in fhrs:
        uv, vv = _bounded_val(u10_arr, fh, -60.0, 60.0), _bounded_val(v10_arr, fh, -60.0, 60.0)
        if not (np.isnan(uv) or np.isnan(vv)):
            wspds_win.append(math.hypot(uv * 1.94384, vv * 1.94384))
        tc = _bounded_val(tcdc_arr, fh, 0.0, 100.0)
        if not np.isnan(tc):
            tcdcs_win.append(tc)

    t700_s = _bounded_val(t700_arr, fhrs[0], 210.0, 315.0) - 273.15
    t700_e = _bounded_val(t700_arr, fhrs[-1], 210.0, 315.0) - 273.15
    d_tmp700 = float(np.clip(t700_e - t700_s, -25.0, 25.0)) if not (np.isnan(t700_s) or np.isnan(t700_e)) else 0.0

    h500_s, h500_e = _bounded_val(h500_arr, fhrs[0], 4800.0, 6200.0), _bounded_val(h500_arr, fhrs[-1], 4800.0, 6200.0)
    d_hgt500 = float(np.clip(h500_e - h500_s, -350.0, 350.0)) if not (np.isnan(h500_s) or np.isnan(h500_e)) else 0.0

    pw_s, pw_e = _bounded_val(pwat_arr, fhrs[0], 0.0, 75.0), _bounded_val(pwat_arr, fhrs[-1], 0.0, 75.0)
    d_pwat = float(np.clip(pw_e - pw_s, -35.0, 35.0)) if not (np.isnan(pw_s) or np.isnan(pw_e)) else 0.0

    pre_fhrs = list(range(max(1, fhrs[0] - 6), fhrs[0]))
    if pre_fhrs:
        pts = [(_bounded_val(tmp_arr, fh, 180.0, 340.0) - 273.15) * 9.0 / 5.0 + 32.0 for fh in pre_fhrs]
        v_pt = [x for x in pts if not np.isnan(x)]
        pre_mean_t = float(np.mean(v_pt)) if v_pt else feats["hrrr_win_temp"]
        psw = [_bounded_val(dswrf_arr, fh, 0.0, 1350.0) for fh in pre_fhrs]
        v_sw = [x for x in psw if not np.isnan(x)]
        pre_dswrf = float(np.mean(v_sw)) if v_sw else feats["hrrr_dswrf"]
    else:
        pre_mean_t, pre_dswrf = feats["hrrr_win_temp"], feats["hrrr_dswrf"]

    feats["ext_pos_frac"] = float(ext_pos_frac)
    feats["ext_minus_win_mean"] = float(np.clip(ext_t - feats["hrrr_win_temp"], -35.0, 35.0))
    feats["ext_3hr_diff"] = float(ext_3hr_diff)
    feats["wspd_at_ext"] = float(np.clip(wspd_ext, 0.0, 110.0))
    feats["tcdc_at_ext"] = float(tcdc_ext)
    feats["rh_at_ext"] = float(rh_ext)
    feats["dlwrf_at_ext"] = float(dlwrf_ext)
    feats["rci_at_ext"] = float(rci_ext)
    feats["wspd10_max_win"] = float(np.clip(max(wspds_win) if wspds_win else feats["hrrr_wspd10_kt"], 0.0, 110.0))
    feats["tcdc_max_win"] = float(max(tcdcs_win) if tcdcs_win else feats["hrrr_tcdc"])
    feats["d_tmp700_win"] = d_tmp700
    feats["abs_d_tmp700_win"] = abs(d_tmp700)
    feats["d_hgt500_win"] = d_hgt500
    feats["d_pwat_win"] = d_pwat
    feats["pre_mean_t"] = pre_mean_t
    feats["pre_dswrf_mean"] = pre_dswrf
    feats["evap_cool_proxy"] = float(np.clip(math.log1p(max(0.0, feats["hrrr_qpf_in"]) * 10.0) * max(0.0, feats["hrrr_win_dpd"]), 0.0, 150.0))
    return feats


def build_neighbor_topology(all_meta: dict, max_radius_km: float = 95.0) -> dict:
    sids = sorted(all_meta.keys())
    topo = {}
    for sid in sids:
        m0 = all_meta[sid]
        lat0, lon0, el0 = float(m0["lat"]), float(m0["lon"]), float(m0.get("elev_ft", 5000))
        cands = []
        for oid in sids:
            if oid == sid:
                continue
            m1 = all_meta[oid]
            dist = haversine_km(lat0, lon0, float(m1["lat"]), float(m1["lon"]))
            if dist <= max_radius_km:
                cands.append((dist, float(m1.get("elev_ft", 5000)), oid))
        cands.sort(key=lambda x: x[0])
        nearest = cands[:5]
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
    return topo


def compute_single_run_meso_features(feats: dict, meta: dict, topo_info: dict, all_run_base_feats: dict) -> dict:
    """Computes spatial mesoscale features for one operational run across all 180 stations."""
    el0 = float(meta.get("elev_ft", 5000))
    local_ext = float(feats["hrrr_ext_t"])

    near_exts, near_tcdcs, near_qpfs = [], [], []
    for _, el_n, nid in topo_info["nearest"]:
        nf = all_run_base_feats.get(nid)
        if not nf:
            continue
        near_exts.append(float(nf["hrrr_ext_t"]) + (el_n - el0) * 0.0035)
        near_tcdcs.append(float(nf["hrrr_tcdc"]))
        near_qpfs.append(float(nf["hrrr_qpf_in"]))

    if near_exts:
        feats["meso_reg_t_anom"] = float(np.clip(local_ext - float(np.mean(near_exts)), -30.0, 30.0))
        feats["meso_reg_t_spread"] = float(np.clip(float(np.std(near_exts)), 0.0, 25.0))
        feats["meso_reg_tcdc"] = float(np.clip(float(np.mean(near_tcdcs)), 0.0, 100.0))
        feats["meso_reg_qpf"] = float(np.clip(float(np.mean(near_qpfs)), 0.0, 10.0))
    else:
        feats["meso_reg_t_anom"] = 0.0
        feats["meso_reg_t_spread"] = 0.0
        feats["meso_reg_tcdc"] = float(feats["hrrr_tcdc"])
        feats["meso_reg_qpf"] = float(feats["hrrr_qpf_in"])

    high_diffs, high_snows = [], []
    for _, el_h, hid in topo_info["higher"]:
        hf = all_run_base_feats.get(hid)
        if not hf:
            continue
        high_diffs.append((float(hf["hrrr_ext_t"]) + (el_h - el0) * 0.0054) - local_ext)
        high_snows.append(float(hf["hrrr_snow_in"]))

    feats["meso_ridge_t_diff"] = float(np.clip(float(np.mean(high_diffs)), -40.0, 40.0)) if high_diffs else 0.0
    feats["meso_upwind_snow"] = float(np.clip(float(max(high_snows)), 0.0, 120.0)) if high_snows else float(feats["hrrr_snow_in"])
    return feats


def eval_analog_single(feats: dict, doy: int, analog_pack: dict, k_neighbors: int = 25) -> tuple:
    """Evaluates Analog Twin residual median & IQR against compressed float16 training archive."""
    x_vec = np.array([float(feats.get(c, 0.0)) for c in ANALOG_MATCH_COLS], dtype=np.float64)
    col_w = np.array([1.0, 1.5, 1.0, 1.2, 1.4, 1.2, 1.0, 1.3], dtype=np.float64)
    z_q = ((x_vec - analog_pack["mu"]) / analog_pack["sd"]) * col_w

    zw_tr = analog_pack["zw_tr"].astype(np.float64)
    res_tr = analog_pack["res_tr"].astype(np.float64)
    doy_tr = analog_pack["doy_tr"].astype(np.float64)

    raw_doy = np.abs(doy_tr - float(doy))
    cand_idx = np.flatnonzero(np.minimum(raw_doy, 365.25 - raw_doy) <= 45.0)
    if len(cand_idx) < 8:
        cand_idx = np.arange(len(res_tr))

    diff = zw_tr[cand_idx] - z_q
    dists = np.sqrt(np.sum(diff * diff, axis=1))
    k_use = min(k_neighbors, len(cand_idx))
    top_l = np.argpartition(dists, k_use - 1)[:k_use]
    chosen_res = res_tr[cand_idx[top_l]]
    wts = 1.0 / (dists[top_l] + 0.35)
    order = np.argsort(chosen_res)
    s_res = chosen_res[order]
    cdf = np.cumsum(wts[order]) / np.sum(wts)
    return float(np.interp(0.50, cdf, s_res)), float(np.interp(0.75, cdf, s_res) - np.interp(0.25, cdf, s_res))


def add_static_pooled_features_single(feats: dict, meta: dict, topo_info: dict) -> dict:
    el = float(meta.get("elev_ft", 5000))
    c_min = meta.get("clim_min_w", [40.0, 0.0, 0.0])[0]
    c_max = meta.get("clim_max_w", [70.0, 0.0, 0.0])[0]
    feats["stn_elev_kft"] = el / 1000.0
    feats["stn_lat"] = float(meta.get("lat", 35.2))
    feats["stn_lon"] = float(meta.get("lon", -111.6))
    feats["stn_elev_rel_reg"] = (el - topo_info["reg_mean_elev"]) / 1000.0
    feats["stn_relief_span_kft"] = topo_info["relief_span_ft"] / 1000.0
    feats["stn_clim_amp"] = float(c_max - c_min)
    feats["stn_is_coop"] = 1.0 if meta.get("network") == "AZCLIMATE" else 0.0
    return feats


def eval_bias_harmonic(w: list, doy: int) -> float:
    ang = 2.0 * math.pi * doy / 365.25
    return float(w[0] + w[1] * math.sin(ang) + w[2] * math.cos(ang))


def attach_super82_single(feats: dict, doy: int, mm_raw: dict, bias_harmonics: dict) -> dict:
    """Computes the 29 Multi-Model + 82-Member Super-Ensemble features for a single live forecast."""
    hrrr_ext = float(feats["hrrr_ext_t"])
    hrrr_rh = float(feats["hrrr_win_rh"])
    hrrr_tcdc = float(feats["hrrr_tcdc"])
    hrrr_h500 = float(feats["hrrr_hgt_500"])

    gfs_ext = mm_raw.get("gfs_ext", np.nan)
    has_gfs = 1.0 if np.isfinite(gfs_ext) else 0.0
    gfs_bc = (float(gfs_ext) - eval_bias_harmonic(bias_harmonics["gfs"], doy)) if has_gfs else hrrr_ext
    gfs_rh = mm_raw.get("gfs_rh", np.nan)
    gfs_tcc = mm_raw.get("gfs_tcc", np.nan)
    gfs_sw = mm_raw.get("gfs_swing", np.nan)

    ifs_m = mm_raw.get("ifs_m", np.nan)
    ifs_c = mm_raw.get("ifs_c", np.nan)
    has_ifs = 1.0 if np.isfinite(ifs_m) else 0.0
    ifs_mb = eval_bias_harmonic(bias_harmonics["ifs_m"], doy)
    ifs_cb = eval_bias_harmonic(bias_harmonics["ifs_c"], doy)
    ifs_mean_bc = (float(ifs_m) - ifs_mb) if has_ifs else hrrr_ext
    ifs_ctrl_bc = (float(ifs_c) - ifs_cb) if np.isfinite(ifs_c) else hrrr_ext
    ifs_p10_bc = (float(mm_raw["ifs_p10"]) - ifs_mb) if np.isfinite(mm_raw.get("ifs_p10", np.nan)) else (hrrr_ext - 2.5)
    ifs_p90_bc = (float(mm_raw["ifs_p90"]) - ifs_mb) if np.isfinite(mm_raw.get("ifs_p90", np.nan)) else (hrrr_ext + 2.5)
    ifs_sd_c = float(np.clip(mm_raw.get("ifs_sd", np.nan), 0.1, 20.0)) if np.isfinite(mm_raw.get("ifs_sd", np.nan)) else float(bias_harmonics.get("med_ifs_sd", 2.0))
    ifs_h5m = mm_raw.get("ifs_h5m", np.nan)
    ifs_h5sd = mm_raw.get("ifs_h5sd", np.nan)

    gefs_m = mm_raw.get("gefs_m", np.nan)
    gefs_c = mm_raw.get("gefs_c", np.nan)
    has_gefs = 1.0 if np.isfinite(gefs_m) else 0.0
    gefs_mb = eval_bias_harmonic(bias_harmonics["gefs_m"], doy)
    gefs_cb = eval_bias_harmonic(bias_harmonics["gefs_c"], doy)
    gefs_mean_bc = (float(gefs_m) - gefs_mb) if has_gefs else hrrr_ext
    gefs_ctrl_bc = (float(gefs_c) - gefs_cb) if np.isfinite(gefs_c) else hrrr_ext
    gefs_p10_bc = (float(mm_raw["gefs_p10"]) - gefs_mb) if np.isfinite(mm_raw.get("gefs_p10", np.nan)) else (hrrr_ext - 2.5)
    gefs_p90_bc = (float(mm_raw["gefs_p90"]) - gefs_mb) if np.isfinite(mm_raw.get("gefs_p90", np.nan)) else (hrrr_ext + 2.5)
    gefs_sd_c = float(np.clip(mm_raw.get("gefs_sd", np.nan), 0.1, 20.0)) if np.isfinite(mm_raw.get("gefs_sd", np.nan)) else float(bias_harmonics.get("med_gefs_sd", 2.2))

    w_ifs, w_gefs = 51.0 / 82.0, 31.0 / 82.0
    super82_mean = w_ifs * ifs_mean_bc + w_gefs * gefs_mean_bc
    super82_var = w_ifs * (ifs_sd_c ** 2 + (ifs_mean_bc - super82_mean) ** 2) + w_gefs * (gefs_sd_c ** 2 + (gefs_mean_bc - super82_mean) ** 2)
    super82_sd = math.sqrt(max(0.04, super82_var))
    super82_p10 = w_ifs * ifs_p10_bc + w_gefs * gefs_p10_bc
    super82_p90 = w_ifs * ifs_p90_bc + w_gefs * gefs_p90_bc
    cons3 = (hrrr_ext + gfs_bc + ifs_mean_bc) / 3.0

    feats["gfs_bc_t"] = gfs_bc
    feats["ifs_mean_bc_t"] = ifs_mean_bc
    feats["ifs_ctrl_bc_t"] = ifs_ctrl_bc
    feats["gefs_mean_bc_t"] = gefs_mean_bc
    feats["super82_mean_bc_t"] = super82_mean
    feats["gfs_rh_clean"] = float(gfs_rh) if np.isfinite(gfs_rh) else hrrr_rh
    feats["gfs_tcc_clean"] = float(gfs_tcc) if np.isfinite(gfs_tcc) else hrrr_tcdc
    feats["ifs_h500_m_clean"] = float(ifs_h5m) if np.isfinite(ifs_h5m) else hrrr_h500

    feats["gfs_bc_diff_hrrr"] = float(np.clip(gfs_bc - hrrr_ext, -25.0, 25.0))
    feats["gfs_win_rh_diff"] = float(np.clip(float(gfs_rh) - hrrr_rh, -80.0, 80.0)) if np.isfinite(gfs_rh) else 0.0
    feats["gfs_tcdc_diff"] = float(np.clip(float(gfs_tcc) - hrrr_tcdc, -100.0, 100.0)) if np.isfinite(gfs_tcc) else 0.0
    feats["gfs_t_swing"] = float(gfs_sw) if (has_gfs and np.isfinite(gfs_sw)) else float(feats["hrrr_t_swing"])

    feats["ifs_mean_bc_diff_hrrr"] = float(np.clip(ifs_mean_bc - hrrr_ext, -25.0, 25.0))
    feats["ifs_ctrl_bc_diff_hrrr"] = float(np.clip(ifs_ctrl_bc - hrrr_ext, -25.0, 25.0))
    feats["ifs_ens_std_t"] = ifs_sd_c
    feats["ifs_ens_iqr_t"] = float(np.clip(ifs_p90_bc - ifs_p10_bc, 0.2, 35.0))
    feats["ifs_ens_skew_t"] = float(np.clip(ifs_p90_bc + ifs_p10_bc - 2.0 * ifs_mean_bc, -15.0, 15.0))
    feats["ifs_p10_bc_diff_hrrr"] = float(np.clip(ifs_p10_bc - hrrr_ext, -30.0, 30.0))
    feats["ifs_p90_bc_diff_hrrr"] = float(np.clip(ifs_p90_bc - hrrr_ext, -30.0, 30.0))
    feats["ifs_h500_diff"] = float(np.clip(float(ifs_h5m) - hrrr_h500, -250.0, 250.0)) if np.isfinite(ifs_h5m) else 0.0
    feats["ifs_h500_std"] = float(np.clip(float(ifs_h5sd), 0.0, 180.0)) if np.isfinite(ifs_h5sd) else 15.0

    feats["mm_consensus_diff_hrrr"] = float(np.clip(cons3 - hrrr_ext, -20.0, 20.0))
    feats["mm_3way_spread"] = float(np.std([hrrr_ext, gfs_bc, ifs_mean_bc]))
    feats["mm_has_gfs"] = has_gfs
    feats["mm_has_ifs"] = has_ifs

    feats["gefs_mean_bc_diff_hrrr"] = float(np.clip(gefs_mean_bc - hrrr_ext, -25.0, 25.0))
    feats["gefs_ctrl_bc_diff_hrrr"] = float(np.clip(gefs_ctrl_bc - hrrr_ext, -25.0, 25.0))
    feats["gefs_ens_std_t"] = gefs_sd_c
    feats["gefs_p10_bc_diff_hrrr"] = float(np.clip(gefs_p10_bc - hrrr_ext, -30.0, 30.0))
    feats["gefs_p90_bc_diff_hrrr"] = float(np.clip(gefs_p90_bc - hrrr_ext, -30.0, 30.0))
    feats["ifs_minus_gefs_diff"] = float(np.clip(ifs_mean_bc - gefs_mean_bc, -20.0, 20.0))
    feats["super82_mean_diff_hrrr"] = float(np.clip(super82_mean - hrrr_ext, -25.0, 25.0))
    feats["super82_spread_t"] = super82_sd
    feats["super82_skew_t"] = float(np.clip(super82_p90 + super82_p10 - 2.0 * super82_mean, -15.0, 15.0))
    feats["super82_sig_to_spread"] = float(np.clip((super82_mean - hrrr_ext) / (super82_sd + 0.75), -10.0, 10.0))
    feats["mm_4way_spread"] = float(np.std([hrrr_ext, gfs_bc, ifs_mean_bc, gefs_mean_bc]))
    feats["mm_has_gefs"] = has_gefs
    return feats
