"""
mos_core.py — Shared Constants, Raw Observation Ingestion (Synoptic + Un-Estimated IEM COOP),
and HRRR Predictor Feature Engineering for Northern AZ MOS.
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

# Non-physical regional/statewide aggregates & duplicate airport Climodat threads to exclude
SYNTHETIC_COOP_IDS = {"AZ0000", "AZ3010", "AZ7855", "AZ9439"}
SYNTHETIC_COOP_PREFIXES = ("AZC",)

NETWORK_PRIORITY = {
    "AZ_ASOS":   1,
    "AZCLIMATE": 2,
    "USCRN":     3,
    "RAWS":      4,
    "SNOTEL":    5,
    "RWIS":      6,
    "ALERT":     7,
    "CWOP":      8,
}

# Every consecutive hourly HRRR timestep across each target diurnal window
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

_AZ_COOP_CATALOG_CACHE = None


def is_synthetic_coop_station(sid: str, name: str = "") -> bool:
    """Returns True for non-physical IEM Climodat aggregates or duplicate airport COOP threads."""
    s = str(sid).strip().upper()
    n = str(name).strip().lower()
    if s in SYNTHETIC_COOP_IDS or any(s.startswith(p) for p in SYNTHETIC_COOP_PREFIXES):
        return True
    if "climate division" in n or "arizona average" in n:
        return True
    return False


def create_sync_session(pool_size: int = 24) -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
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
    """Executes one sequential Synoptic GET request and scrubs the API token from any error text."""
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
    return float(
        w[0]
        + w[1] * math.cos(2.0 * math.pi * doy / 365.25)
        + w[2] * math.sin(2.0 * math.pi * doy / 365.25)
    )


def despike_cwop_series(temps: pd.Series, threshold_f: float = 4.0) -> pd.Series:
    """Rejects isolated single-packet telemetry spikes (> threshold_f from 5-pt median)."""
    if len(temps) < 3:
        return temps
    med = temps.rolling(window=5, center=True, min_periods=3).median()
    is_spike = (temps - med).abs() > threshold_f
    return temps.where(~is_spike, med)


def parse_timeseries_diurnal_df(
    stn_obj: dict,
    apply_spike_filter: bool = False,
    min_obs_per_window: int = 6,
) -> pd.DataFrame:
    """
    Aggregates UTC air_temp time-series into standardized NWS MOS diurnal windows:
      - Morning Min (obs_min) for Date D: 00:00Z to 18:00Z on Date D
      - Afternoon Max (obs_max) for Date D: 12:00Z on Date D to 06:00Z on Date D+1
    """
    obs = stn_obj.get("OBSERVATIONS", {})
    dts = obs.get("date_time", [])
    t_key = "air_temp_set_1" if "air_temp_set_1" in obs else next((k for k in obs if k.startswith("air_temp")), None)
    if not dts or not t_key:
        return pd.DataFrame()
    temps = obs.get(t_key, [])
    if len(dts) != len(temps):
        return pd.DataFrame()

    df = pd.DataFrame({
        "ts": pd.to_datetime(dts, utc=True, errors="coerce"),
        "temp": pd.to_numeric(temps, errors="coerce"),
    }).dropna(subset=["ts", "temp"])

    df = df[(df["temp"] >= -55.0) & (df["temp"] <= 135.0)].sort_values("ts").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    if apply_spike_filter and len(df) >= 3:
        df["temp"] = despike_cwop_series(df["temp"], threshold_f=4.0)

    # 1. Morning Min window: 00:00Z <= ts <= 18:00Z on Date D
    in_min_win = (df["ts"].dt.hour < 18) | ((df["ts"].dt.hour == 18) & (df["ts"].dt.minute == 0))
    min_df = df[in_min_win].copy()
    min_df["date"] = min_df["ts"].dt.tz_localize(None).dt.normalize()
    min_agg = min_df.groupby("date")["temp"].agg(obs_min="min", min_cnt="count")
    min_agg = min_agg[min_agg["min_cnt"] >= min_obs_per_window][["obs_min"]]

    # 2. Afternoon Max window: 12:00Z on Date D <= ts <= 06:00Z on Date D+1
    ts_shift = df["ts"] - pd.Timedelta(hours=12)
    in_max_win = (ts_shift.dt.hour < 18) | ((ts_shift.dt.hour == 18) & (ts_shift.dt.minute == 0))
    max_df = df[in_max_win].copy()
    max_df["date"] = ts_shift[in_max_win].dt.tz_localize(None).dt.normalize()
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
    """Fetches physical NWS COOP stations from IEM's AZ_COOP network."""
    global _AZ_COOP_CATALOG_CACHE
    if _AZ_COOP_CATALOG_CACHE is not None:
        return _AZ_COOP_CATALOG_CACHE

    sess = session or create_sync_session()
    resp = sess.get(IEM_AZCOOP_GEOJSON, timeout=30)
    resp.raise_for_status()
    geo = resp.json()

    entries = []
    for feat in geo.get("features", []):
        coop_id = str(feat.get("id", "")).strip().upper()
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [None, None])
        lon, lat = coords[0], coords[1]
        if not coop_id or lat is None or lon is None:
            continue
        elev_m = props.get("elevation")
        elev_ft = int(round(float(elev_m) * 3.28084)) if elev_m is not None else None
        entries.append({
            "az_coop_id": coop_id,
            "name": str(props.get("sname", coop_id)).strip(),
            "lat": float(lat),
            "lon": float(lon),
            "elev_ft": elev_ft,
            "wfo": str(props.get("wfo", "")).strip().upper(),
            "county": str(props.get("county", "")).strip().title(),
            "archive_begin": props.get("archive_begin"),
            "archive_end": props.get("archive_end"),
        })

    _AZ_COOP_CATALOG_CACHE = entries
    return entries


def resolve_physical_az_coop(meta: dict, catalog: list) -> dict:
    """
    Matches an AZ#### station entry to its 5-character NWSLI station in AZ_COOP
    by coordinate proximity (<= 6 km), if present in AZ_COOP.
    """
    if meta.get("az_coop_id"):
        target_id = str(meta["az_coop_id"]).strip().upper()
        for entry in catalog:
            if entry["az_coop_id"] == target_id:
                return entry

    lat0, lon0 = float(meta["lat"]), float(meta["lon"])
    cos_lat = math.cos(math.radians(lat0))
    best_entry = None
    best_km = 999.0

    for entry in catalog:
        dlat_km = (entry["lat"] - lat0) * 111.132
        dlon_km = (entry["lon"] - lon0) * 111.320 * cos_lat
        dist_km = math.hypot(dlat_km, dlon_km)
        if dist_km < best_km:
            best_km = dist_km
            best_entry = entry

    if best_entry is not None and best_km <= 6.0:
        return best_entry
    return None


def _is_truthy_flag(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s in ("true", "t", "1", "yes", "y", "e")


def _parse_iem_daily_csv(csv_text: str, filter_estimated: bool = False) -> pd.DataFrame:
    """
    Parses CSV output from IEM daily.py or /api/1/daily.txt.
    When `filter_estimated=True` (used on AZCLIMATE), rejects any temperature
    marked estimated (`*_estimated == True`) so synthetic Climodat values are never used.
    """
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
        if est_cols:
            for ec in est_cols:
                is_est = df[ec].map(_is_truthy_flag)
                if "min" in ec:
                    df.loc[is_est, "obs_min"] = np.nan
                elif "max" in ec:
                    df.loc[is_est, "obs_max"] = np.nan
                else:
                    if "precip" not in ec and "snow" not in ec:
                        df.loc[is_est, ["obs_min", "obs_max"]] = np.nan
        else:
            cols = list(df.columns)
            max_idx = cols.index(max_col)
            min_idx = cols.index(min_col)
            for offset in (1, 2):
                cand_idx = max(max_idx, min_idx) + offset
                if cand_idx < len(cols):
                    c_name = cols[cand_idx]
                    sample_vals = set(df[c_name].dropna().astype(str).str.lower().unique())
                    if sample_vals and sample_vals <= {"true", "false", "0", "1"}:
                        is_est = df[c_name].map(_is_truthy_flag)
                        df.loc[is_est, ["obs_min", "obs_max"]] = np.nan

    df["date"] = pd.DatetimeIndex(pd.to_datetime(df[date_col], errors="coerce")).tz_localize(None).normalize()
    df = df.dropna(subset=["date"])

    df.loc[(df["obs_min"] < -55.0) | (df["obs_min"] > 135.0), "obs_min"] = np.nan
    df.loc[(df["obs_max"] < -55.0) | (df["obs_max"] > 135.0), "obs_max"] = np.nan
    bad_pair = df["obs_min"].notna() & df["obs_max"].notna() & (
        (df["obs_max"] < df["obs_min"]) | ((df["obs_max"] - df["obs_min"]) > 75.0)
    )
    df.loc[bad_pair, ["obs_min", "obs_max"]] = np.nan
    df = df.dropna(subset=["obs_min", "obs_max"], how="all")
    if df.empty:
        return pd.DataFrame()

    keep_cols = ["date", "obs_min", "obs_max"]
    if stn_col:
        df["station"] = df[stn_col].astype(str).str.strip().str.upper()
        keep_cols.insert(0, "station")

    return df[keep_cols].round(1)


def fetch_azclimate_unestimated_df(
    iem_id: str,
    start_date: str,
    end_date: str,
    session: requests.Session = None,
) -> pd.DataFrame:
    """
    Fetches annual blocks from IEM's AZCLIMATE daily API for physical sites like
    Bellemont WFO (AZ0678) that report under WFO/SHEF IDs rather than 5-char AZ_COOP IDs,
    strictly stripping every day where IEM's `estimated` flag is True.
    """
    sess = session or create_sync_session()
    s_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d") - datetime.timedelta(days=2)
    e_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d")
    frames = []

    for yr in range(s_dt.year, e_dt.year + 1):
        resp = sess.get(
            IEM_DAILY_TXT_URL,
            params={"network": "AZCLIMATE", "station": iem_id, "year": yr},
            timeout=30,
        )
        time.sleep(0.4)
        if resp.status_code != 200:
            continue
        parsed = _parse_iem_daily_csv(resp.text, filter_estimated=True)
        if not parsed.empty:
            frames.append(parsed)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[(combined["date"] >= pd.Timestamp(s_dt)) & (combined["date"] <= pd.Timestamp(e_dt))]
    if combined.empty:
        return pd.DataFrame()

    return (
        combined[["date", "obs_min", "obs_max"]]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .set_index("date")
    )


def fetch_raw_az_coop_daily_df(
    stn_id: str,
    meta: dict,
    start_date: str,
    end_date: str,
    session: requests.Session = None,
) -> pd.DataFrame:
    """
    Fetches strictly observed (NEVER estimated) daily High/Low temperatures for a COOP site:
      1. Queries raw IEM AZ_COOP (/cgi-bin/request/daily.py) if mapped to a 5-char AZ_COOP ID.
      2. Falls back to un-estimated AZCLIMATE (filtering out all `estimated=True` rows) for
         WFO/SHEF-reported COOP sites such as Bellemont WFO (AZ0678 / FGZ).
    """
    if is_synthetic_coop_station(stn_id, meta.get("name", "")):
        return pd.DataFrame()

    sess = session or create_sync_session()
    catalog = fetch_az_coop_catalog(sess)
    coop_match = resolve_physical_az_coop(meta, catalog)

    if coop_match is not None:
        az_coop_id = coop_match["az_coop_id"]
        s_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d") - datetime.timedelta(days=2)
        e_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d")
        resp = sess.get(
            IEM_DAILY_URL,
            params={
                "network": "AZ_COOP",
                "stations": az_coop_id,
                "sts": s_dt.strftime("%Y-%m-%d"),
                "ets": e_dt.strftime("%Y-%m-%d"),
                "var": "max_temp_f,min_temp_f",
                "format": "csv",
                "na": "M",
            },
            timeout=30,
        )
        time.sleep(2.1)  # Respect IEM daily.py 2-second per-IP throttle
        if resp.status_code == 200:
            parsed = _parse_iem_daily_csv(resp.text, filter_estimated=False)
            if not parsed.empty:
                return (
                    parsed[["date", "obs_min", "obs_max"]]
                    .drop_duplicates(subset=["date"])
                    .sort_values("date")
                    .set_index("date")
                )

    iem_id = meta.get("iem_id", stn_id)
    if re.match(r"^AZ\d{4}$", str(iem_id).upper()):
        return fetch_azclimate_unestimated_df(iem_id, start_date, end_date, session=sess)

    return pd.DataFrame()


def fetch_coop_obs_batch(
    session: requests.Session,
    stations: dict,
    coop_ids: list,
    start_dt: datetime.date,
    end_dt: datetime.date,
) -> dict:
    """
    Fetches recent verification High/Low observations for ALL COOP stations in minimal
    batched requests (avoiding IEM's per-IP concurrent request throttle):
      1. One single comma-separated query to `daily.py?network=AZ_COOP` for all mapped AZ_COOP sites.
      2. One per-date query to `/api/1/daily.txt?network=AZCLIMATE&date=YYYY-MM-DD` (filtering out
         all `estimated=True` rows) to fill sites like Bellemont WFO (AZ0678) that report via WFO/SHEF IDs.
    """
    obs_maps = {sid: {} for sid in coop_ids}
    if not coop_ids:
        return obs_maps

    catalog = fetch_az_coop_catalog(session)
    coop_to_sid = {}
    for sid in coop_ids:
        meta = stations[sid]["meta"]
        match = resolve_physical_az_coop(meta, catalog)
        if match is not None:
            coop_to_sid[match["az_coop_id"]] = sid

    if coop_to_sid:
        try:
            resp = session.get(
                IEM_DAILY_URL,
                params={
                    "network": "AZ_COOP",
                    "stations": ",".join(sorted(coop_to_sid.keys())),
                    "sts": start_dt.isoformat(),
                    "ets": end_dt.isoformat(),
                    "var": "max_temp_f,min_temp_f",
                    "format": "csv",
                    "na": "M",
                },
                timeout=35,
            )
            time.sleep(2.1)
            if resp.status_code == 200:
                parsed = _parse_iem_daily_csv(resp.text, filter_estimated=False)
                if not parsed.empty and "station" in parsed.columns:
                    for _, row in parsed.iterrows():
                        sid = coop_to_sid.get(row["station"])
                        if not sid:
                            continue
                        d_iso = row["date"].strftime("%Y-%m-%d")
                        mn = None if pd.isna(row["obs_min"]) else round(float(row["obs_min"]), 1)
                        mx = None if pd.isna(row["obs_max"]) else round(float(row["obs_max"]), 1)
                        obs_maps[sid][d_iso] = {"min": mn, "max": mx}
        except Exception as exc:
            print(f"  [!] Batched AZ_COOP fetch warning: {exc}")

    target_set = set(coop_ids)
    cur_d = start_dt
    while cur_d <= end_dt:
        d_iso = cur_d.isoformat()
        need_day = any(
            d_iso not in obs_maps[sid]
            or obs_maps[sid][d_iso].get("min") is None
            or obs_maps[sid][d_iso].get("max") is None
            for sid in coop_ids
        )
        if need_day:
            try:
                resp = session.get(
                    IEM_DAILY_TXT_URL,
                    params={"network": "AZCLIMATE", "date": d_iso},
                    timeout=25,
                )
                time.sleep(0.5)
                if resp.status_code == 200:
                    parsed = _parse_iem_daily_csv(resp.text, filter_estimated=True)
                    if not parsed.empty and "station" in parsed.columns:
                        for _, row in parsed.iterrows():
                            sid = row["station"]
                            if sid not in target_set:
                                continue
                            slot = obs_maps[sid].setdefault(d_iso, {"min": None, "max": None})
                            if slot["min"] is None and not pd.isna(row["obs_min"]):
                                slot["min"] = round(float(row["obs_min"]), 1)
                            if slot["max"] is None and not pd.isna(row["obs_max"]):
                                slot["max"] = round(float(row["obs_max"]), 1)
            except Exception as exc:
                print(f"  [!] Un-estimated AZCLIMATE fetch warning for {d_iso}: {exc}")
        cur_d += datetime.timedelta(days=1)

    return obs_maps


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
    win_rh = win_mean("rh_2m", default=45.0)
    u10 = win_mean("u_10m", ms_to_kt, default=0.0)
    v10 = win_mean("v_10m", ms_to_kt, default=0.0)
    u700 = win_mean("u_700", ms_to_kt, default=0.0)
    v700 = win_mean("v_700", ms_to_kt, default=0.0)

    tmp_500 = win_mean("tmp_500", k_to_c, default=-20.0)
    tmp_700 = win_mean("tmp_700", k_to_c, default=-5.0)
    hgt_500 = win_mean("hgt_500", default=5700.0)
    hgt_1000 = win_mean("hgt_1000", default=150.0)

    apcp_end = val_at("apcp", fhrs[-1], default=0.0)
    apcp_beg = val_at("apcp", max(1, fhrs[0] - 6), default=0.0)
    qpf_in = max(0.0, (apcp_end - apcp_beg) / 25.4)

    verify_date = get_verify_date_mst(init_dt, fhrs)
    doy = pd.Timestamp(verify_date).dayofyear

    w_clim = meta["clim_min_w"] if period["kind"] == "min" else meta["clim_max_w"]
    norm_t = eval_harmonic_norm(w_clim, doy)

    return {
        "hrrr_ext_t": hrrr_ext_t,
        "hrrr_win_temp": win_t,
        "hrrr_win_dp2m": win_dp,
        "hrrr_win_dpd": win_t - win_dp,
        "hrrr_win_rh": win_rh,
        "hrrr_u10_kt": u10,
        "hrrr_v10_kt": v10,
        "hrrr_wspd10_kt": math.hypot(u10, v10),
        "hrrr_wspd700_kt": math.hypot(u700, v700),
        "hrrr_lcdc": win_mean("lcdc", default=0.0),
        "hrrr_mcdc": win_mean("mcdc", default=0.0),
        "hrrr_hcdc": win_mean("hcdc", default=0.0),
        "hrrr_tcdc": win_mean("tcdc", default=0.0),
        "hrrr_tmp_500": tmp_500,
        "hrrr_tmp_700": tmp_700,
        "hrrr_hgt_500": hgt_500,
        "hrrr_thick_1000_500": hgt_500 - hgt_1000,
        "hrrr_lapse_500_700": tmp_500 - tmp_700,
        "hrrr_pwat": win_mean("pwat", default=8.0),
        "hrrr_qpf_in": qpf_in,
        "hrrr_snow_in": win_mean("snod", lambda m: m * 39.3701, default=0.0),
        "hrrr_dlwrf": win_mean("dlwrf", default=220.0),
        "hrrr_dswrf": win_mean("dswrf", default=0.0),
        "sin_doy_1": math.sin(2.0 * math.pi * doy / 365.25),
        "cos_doy_1": math.cos(2.0 * math.pi * doy / 365.25),
        "sin_doy_2": math.sin(4.0 * math.pi * doy / 365.25),
        "cos_doy_2": math.cos(4.0 * math.pi * doy / 365.25),
        "norm_t": norm_t,
    }

PHYSICS_V2_COLS = CANDIDATE_PREDICTORS + [
    "hrrr_min_dp2m",
    "hrrr_t_minus_mindp",
    "rci_clear_calm",
    "rci_dry",
    "snow_clear_calm",
    "inv_proxy_700_2m",
    "wspd10_log",
    "hrrr_t_swing",
    "hrrr_dpt_drop",
    "u10_x_rci",
    "v10_x_rci",
    "inv_x_rci",
]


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
    """Adds boundary-layer physics features for Super MOS (Ridge + L1 GBDT)."""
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

    feats["hrrr_min_dp2m"] = min_td
    feats["hrrr_t_minus_mindp"] = t_ext - min_td
    feats["rci_clear_calm"] = rci_clear_calm
    feats["rci_dry"] = rci_dry
    feats["snow_clear_calm"] = snow_clear_calm
    feats["inv_proxy_700_2m"] = inv_proxy
    feats["wspd10_log"] = math.log1p(wspd)
    feats["hrrr_t_swing"] = t_ext - start_t
    feats["hrrr_dpt_drop"] = start_td - min_td
    feats["u10_x_rci"] = feats["hrrr_u10_kt"] * rci_clear_calm
    feats["v10_x_rci"] = feats["hrrr_v10_kt"] * rci_clear_calm
    feats["inv_x_rci"] = inv_proxy * rci_clear_calm
    return feats

