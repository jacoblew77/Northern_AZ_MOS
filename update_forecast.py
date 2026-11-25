"""
update_forecast.py — Operational 6-Hourly HRRR MOS Runner (Original OLS + Super MOS)
- Fetches latest 48-hr synoptic HRRR run (00Z, 06Z, 12Z, 18Z) from AWS S3.
- Computes both Original MOS (OLS) and Super MOS (50/50 Ridge + L1 GBDT on v2 physics
  residuals + confidence-shrunk causal EWMA bias from docs/verification_history.json).
- Loads per-cycle Super MOS models from super_models/{00Z,06Z,12Z,18Z}.joblib.
- Writes:
  * docs/all_forecasts.json    — Full set of trained stations with `models` dict for tabs.
  * docs/latest_forecasts.json — Strictly the curated Original MOS list in control_stations.json
                                 with exact formatting and station schema preserved.
"""
import datetime
import json
import logging
import math
import os
import warnings
import zoneinfo
from concurrent.futures import ThreadPoolExecutor

import eccodes
import joblib
import numpy as np
import pandas as pd
import requests

from mos_core import (
    PHYSICS_V2_COLS,
    add_physics_features,
    create_sync_session,
    despike_cwop_series,
    extract_period_features,
    fetch_coop_obs_batch,
    get_synoptic_token,
    get_verify_date_mst,
    is_synthetic_coop_station,
    synoptic_get_sequential,
)

warnings.filterwarnings("ignore")
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)

EQ_FILE = "mos_equations.json"
SUPER_MODELS_DIR = "super_models"
CONTROL_FILE = "control_stations.json"
ALL_OUT_JSON = "docs/all_forecasts.json"
OUT_JSON = "docs/latest_forecasts.json"
HIST_JSON = "docs/verification_history.json"
ALL_CYCLES = ("00Z", "06Z", "12Z", "18Z")
LATEST_FORECASTS_MODEL = "original"  # Keep docs/latest_forecasts.json on Original MOS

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


def build_curated_latest_forecasts(all_stations_out: dict, control_path: str = CONTROL_FILE) -> dict:
    """
    Filters `all_stations_out` using `control_stations.json`, preserving exact station order
    and keeping the exact Original MOS schema (strips the extra `models` dict).
    """
    if not os.path.exists(control_path):
        print(f"[!] {control_path} not found — writing all {len(all_stations_out)} stations to {OUT_JSON}.")
        return {sid: {k: v for k, v in stn.items() if k != "models"} for sid, stn in all_stations_out.items()}

    with open(control_path, "r") as f:
        control_map = json.load(f)

    curated = {}
    for city_label, raw_sid in control_map.items():
        if not raw_sid:
            continue
        sid = str(raw_sid).strip().upper()
        if sid not in all_stations_out:
            print(f"  [!] Control station '{sid}' for '{city_label}' is not in {EQ_FILE} — skipping.")
            continue
        if sid in curated:
            print(f"  [!] Duplicate station '{sid}' for '{city_label}' already assigned — skipping.")
            continue
        stn_copy = {k: v for k, v in all_stations_out[sid].items() if k != "models"}
        stn_copy["control_city"] = city_label
        curated[sid] = stn_copy

    return curated


def fetch_synoptic_recent_obs_batch(
    session: requests.Session,
    stations: dict,
    syn_ids: list,
    start_dt: datetime.date,
    end_dt: datetime.date,
    token: str,
) -> dict:
    obs_maps = {sid: {} for sid in syn_ids}
    start_str = start_dt.strftime("%Y%m%d") + "0000"
    end_str = (end_dt + datetime.timedelta(days=1)).strftime("%Y%m%d") + "0600"

    batch_size = 150
    for idx in range(0, len(syn_ids), batch_size):
        chunk = syn_ids[idx:idx + batch_size]
        payload = synoptic_get_sequential(
            session,
            "stations/timeseries",
            {
                "stid": ",".join(chunk),
                "vars": "air_temp",
                "start": start_str,
                "end": end_str,
                "obtimezone": "UTC",
                "units": "english",
                "hfmetars": "1",
                "qc_checks": "synopticlabs",
                "restricted": "false",
            },
            token=token,
            timeout=60,
        )
        for stn_obj in payload.get("STATION", []):
            if stn_obj.get("RESTRICTED"):
                continue
            sid = str(stn_obj.get("STID", "")).strip().upper()
            obs = stn_obj.get("OBSERVATIONS", {})
            dts = obs.get("date_time", [])
            t_key = "air_temp_set_1" if "air_temp_set_1" in obs else next((k for k in obs if k.startswith("air_temp")), None)
            if not sid or not dts or not t_key:
                continue
            temps = obs.get(t_key, [])
            if len(dts) != len(temps):
                continue

            df = pd.DataFrame({
                "ts": pd.to_datetime(dts, utc=True, errors="coerce"),
                "temp": pd.to_numeric(temps, errors="coerce"),
            }).dropna(subset=["ts", "temp"])
            df = df[(df["temp"] >= -55.0) & (df["temp"] <= 135.0)].sort_values("ts").reset_index(drop=True)
            if df.empty:
                continue

            net = stations.get(sid, {}).get("meta", {}).get("network", "")
            if net == "CWOP" and len(df) >= 3:
                df["temp"] = despike_cwop_series(df["temp"], threshold_f=4.0)

            s_map = obs_maps.setdefault(sid, {})

            in_min = (df["ts"].dt.hour < 18) | ((df["ts"].dt.hour == 18) & (df["ts"].dt.minute == 0))
            min_sub = df[in_min].copy()
            min_sub["d_iso"] = min_sub["ts"].dt.strftime("%Y-%m-%d")
            for d_iso, grp in min_sub.groupby("d_iso"):
                if len(grp) >= 6:
                    s_map.setdefault(d_iso, {"min": None, "max": None})["min"] = round(float(grp["temp"].min()), 1)

            ts_shift = df["ts"] - pd.Timedelta(hours=12)
            in_max = (ts_shift.dt.hour < 18) | ((ts_shift.dt.hour == 18) & (ts_shift.dt.minute == 0))
            max_sub = df[in_max].copy()
            max_sub["d_iso"] = ts_shift[in_max].dt.strftime("%Y-%m-%d")
            for d_iso, grp in max_sub.groupby("d_iso"):
                if len(grp) >= 6:
                    s_map.setdefault(d_iso, {"min": None, "max": None})["max"] = round(float(grp["temp"].max()), 1)

            for d_iso, vals in s_map.items():
                mn_v, mx_v = vals.get("min"), vals.get("max")
                if mn_v is not None and mx_v is not None and (mx_v < mn_v or (mx_v - mn_v) > 75.0):
                    vals["min"], vals["max"] = None, None

    return obs_maps


def get_latest_obs_display(obs_map: dict, before_date: datetime.date) -> tuple:
    valid_dates = sorted(
        d_iso for d_iso, vals in obs_map.items()
        if d_iso < before_date.isoformat() and vals.get("min") is not None and vals.get("max") is not None
    )
    if valid_dates:
        best_iso = valid_dates[-1]
        best_dt = datetime.date.fromisoformat(best_iso)
        return float(obs_map[best_iso]["min"]), float(obs_map[best_iso]["max"]), best_dt.strftime("%a, %b %d")
    return None, None, None


def fetch_fhr_all_stations(init_dt: datetime.datetime, fhr: int, stations: dict) -> dict:
    session = create_sync_session()
    d_str = init_dt.strftime("%Y%m%d")
    c_str = f"{init_dt.hour:02d}"
    f_str = f"{fhr:02d}"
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
                    lats = eccodes.codes_get_array(gid, "latitudes")
                    lons = eccodes.codes_get_array(gid, "longitudes")
                    lons_180 = np.where(lons > 180.0, lons - 360.0, lons)
                    station_grid_indices = {}
                    for stn_id, s_info in stations.items():
                        t_lat, t_lon = s_info["meta"]["lat"], s_info["meta"]["lon"]
                        dist2 = (lats - t_lat) ** 2 + ((lons_180 - t_lon) * math.cos(math.radians(t_lat))) ** 2
                        station_grid_indices[stn_id] = int(np.argmin(dist2))

                vals = eccodes.codes_get_values(gid)
                for stn_id, g_idx in station_grid_indices.items():
                    stn_out[stn_id][key] = float(vals[g_idx])
            finally:
                eccodes.codes_release(gid)

    return stn_out


def eval_period_guidance(eq: dict, feats: dict) -> tuple:
    raw_val = float(feats["hrrr_ext_t"])
    mos_eq_val = float(eq["intercept"] + sum(w * feats[v] for v, w in zip(eq["predictors"], eq["weights"])))
    use_raw_fallback = float(eq["holdout_mos_mae"]) > float(eq["holdout_raw_mae"])
    active_val = raw_val if use_raw_fallback else mos_eq_val
    return active_val, raw_val, mos_eq_val, use_raw_fallback


def compute_live_causal_ewma(
    stn_hist: dict,
    obs_map: dict,
    cyc: str,
    kind: str,
    target_v_date: datetime.date,
    lag_days: int = 2,
    halflife_days: float = 7.0,
    damp: float = 0.5,
    prior_k: float = 2.0,
) -> tuple:
    """Computes confidence-shrunk causal EWMA bias (obs - super_base_f) from past 2–23 days."""
    decay = math.log(2.0) / halflife_days
    cutoff = target_v_date - datetime.timedelta(days=lag_days)
    earliest = cutoff - datetime.timedelta(days=21)
    w_sum, we_sum, n_used = 0.0, 0.0, 0

    for d_iso, cyc_dict in stn_hist.items():
        try:
            d_dt = datetime.date.fromisoformat(d_iso)
        except ValueError:
            continue
        if not (earliest <= d_dt <= cutoff):
            continue
        fcst = cyc_dict.get(cyc, {}).get(kind)
        obs_val = obs_map.get(d_iso, {}).get(kind)
        if not fcst or obs_val is None:
            continue
        base_f = fcst.get("super_base_f", fcst.get("super_mos_f"))
        if base_f is None:
            continue
        age = (cutoff - d_dt).days
        w = math.exp(-decay * age)
        w_sum += w
        we_sum += w * (float(obs_val) - float(base_f))
        n_used += 1

    if n_used == 0:
        return 0.0, 0
    ewma = we_sum / (w_sum + prior_k)
    return round(float(damp * np.clip(ewma, -5.0, 5.0)), 2), n_used


def eval_super_mos_guidance(model_pair: dict, feats: dict, ewma_adj: float, ewma_n: int) -> tuple:
    """Evaluates Super MOS (50/50 Ridge + L1 GBDT on v2 physics residuals + Causal EWMA)."""
    raw_val = float(feats["hrrr_ext_t"])
    x_vec = np.array([[feats[c] for c in PHYSICS_V2_COLS]], dtype=np.float64)

    ridge_pipe = model_pair["ridge"]
    gbdt_model = model_pair["gbdt"]

    ridge_res = float(ridge_pipe.predict(x_vec)[0])
    gbdt_res = float(gbdt_model.predict(x_vec)[0])
    super_base = raw_val + 0.5 * ridge_res + 0.5 * gbdt_res
    super_final = super_base + ewma_adj

    scaler = ridge_pipe.named_steps["standardscaler"]
    ridge_est = ridge_pipe.named_steps["ridgecv"]
    z_vec = scaler.transform(x_vec)[0]
    contribs = [
        (c, float(feats[c]), float(w / s), float(z * w))
        for c, z, w, s in zip(PHYSICS_V2_COLS, z_vec, ridge_est.coef_, scaler.scale_)
    ]
    contribs.sort(key=lambda t: abs(t[3]), reverse=True)

    breakdown = [
        {"term": "Raw HRRR Anchor", "value": round(raw_val, 1), "weight": 1.0, "contrib": round(raw_val, 2)},
        {"term": "Ridge Linear Residual (50% wt)", "value": round(ridge_res, 2), "weight": 0.5, "contrib": round(0.5 * ridge_res, 2)},
        {"term": "L1-GBDT Nonlinear Residual (50% wt)", "value": round(gbdt_res, 2), "weight": 0.5, "contrib": round(0.5 * gbdt_res, 2)},
        {"term": f"Causal EWMA Drift ({ewma_n}d obs)", "value": round(ewma_adj, 2), "weight": 1.0, "contrib": round(ewma_adj, 2)},
    ]
    top_drivers = [
        {"term": c, "value": round(v, 2), "weight": round(w, 4), "contrib": round(ct, 2)}
        for c, v, w, ct in contribs[:6]
    ]
    return super_final, super_base, breakdown, top_drivers


def format_fhr_window_desc(init_dt: datetime.datetime, fhrs: list, az_tz: zoneinfo.ZoneInfo) -> str:
    fh0, fh1 = fhrs[0], fhrs[-1]
    v0_utc = (init_dt + datetime.timedelta(hours=fh0)).replace(tzinfo=datetime.timezone.utc)
    v1_utc = (init_dt + datetime.timedelta(hours=fh1)).replace(tzinfo=datetime.timezone.utc)
    v0_mst = v0_utc.astimezone(az_tz).strftime("%I:%M %p").lstrip("0")
    v1_mst = v1_utc.astimezone(az_tz).strftime("%I:%M %p").lstrip("0")
    return f"f{fh0:02d}–f{fh1:02d} ({v0_utc.strftime('%HZ')}–{v1_utc.strftime('%HZ')} / {v0_mst}–{v1_mst} MST, {len(fhrs)} hourly steps)"


def find_init_for_verify_date(target_v_date: datetime.date, cyc: str, fhrs: list) -> datetime.datetime:
    cyc_hr = int(cyc.replace("Z", ""))
    for day_shift in (-2, -1, 0):
        cand_d = target_v_date + datetime.timedelta(days=day_shift)
        cand_init = datetime.datetime(cand_d.year, cand_d.month, cand_d.day, cyc_hr)
        if get_verify_date_mst(cand_init, fhrs) == target_v_date:
            return cand_init
    raise ValueError(f"Could not map verify date {target_v_date} for cycle {cyc} fhrs={fhrs}")


def backfill_past_7_days(stations: dict, super_models: dict, obs_maps: dict, hist_records: dict, today_mst: datetime.date):
    """Backfills missing Original & Super MOS slots across [today_mst - 7d .. today_mst] (including Today)."""
    past_dates = [today_mst - datetime.timedelta(days=offset) for offset in range(7, -1, -1)]
    sample_stn = next(iter(stations.values()))

    needed_runs = {}
    missing_jobs = []

    for v_dt in past_dates:
        v_iso = v_dt.isoformat()
        for cyc in ALL_CYCLES:
            for p_key in ("min_1", "max_1"):
                eq = sample_stn["cycles"][cyc][p_key]
                kind = eq["kind"]
                any_missing = any(
                    kind not in hist_records.get(sid, {}).get(v_iso, {}).get(cyc, {})
                    or (sid in super_models and "super_mos_f" not in hist_records.get(sid, {}).get(v_iso, {}).get(cyc, {}).get(kind, {}))
                    for sid in stations
                )
                if any_missing:
                    init_dt = find_init_for_verify_date(v_dt, cyc, eq["fhrs"])
                    missing_jobs.append((v_dt, cyc, p_key, init_dt))
                    req_fhrs = set(eq["fhrs"] + [max(1, eq["fhrs"][0] - 6)])
                    needed_runs.setdefault(init_dt, set()).update(req_fhrs)

    if not needed_runs:
        return

    tasks = [(init_dt, fh) for init_dt, fhr_set in sorted(needed_runs.items()) for fh in sorted(fhr_set)]
    print(f"Backfilling multi-cycle verification + Today ({len(missing_jobs)} slots across {len(tasks)} GRIB slices)...")

    with ThreadPoolExecutor(max_workers=24) as pool:
        fetched = list(pool.map(
            lambda pair: (pair[0], pair[1], fetch_fhr_all_stations(pair[0], pair[1], stations)),
            tasks,
        ))

    by_init_fhr = {}
    for init_dt, fh, stn_dict in fetched:
        by_init_fhr.setdefault(init_dt, {})[fh] = stn_dict

    for v_dt, cyc, p_key, init_dt in missing_jobs:
        v_iso = v_dt.isoformat()
        for stn_id, s_info in stations.items():
            meta = s_info["meta"]
            eq = s_info["cycles"][cyc][p_key]
            kind = eq["kind"]
            stn_hist = hist_records.setdefault(stn_id, {})
            cyc_slot = stn_hist.setdefault(v_iso, {}).setdefault(cyc, {})
            has_orig = kind in cyc_slot
            has_super = has_orig and ("super_mos_f" in cyc_slot[kind])
            if has_orig and (has_super or stn_id not in super_models):
                continue

            var_arrays = {}
            for vkey in HRRR_IDX_PATTERNS:
                arr = np.full(36, np.nan, dtype=np.float32)
                for fh, stn_dict in by_init_fhr.get(init_dt, {}).items():
                    val = stn_dict.get(stn_id, {}).get(vkey)
                    if val is not None:
                        arr[fh - 1] = val
                var_arrays[vkey] = arr

            feats = extract_period_features(var_arrays, eq, init_dt, meta)
            if not feats:
                continue
            feats = add_physics_features(feats, var_arrays, eq["fhrs"])

            if not has_orig:
                active_val, raw_val, _, used_fallback = eval_period_guidance(eq, feats)
                cyc_slot[kind] = {
                    "mos_f": round(active_val, 1),
                    "raw_f": round(raw_val, 1),
                    "used_raw_fallback": used_fallback,
                    "init_utc": init_dt.strftime("%Y-%m-%d %H:%MZ"),
                }

            model_pair = super_models.get(stn_id, {}).get(cyc, {}).get(p_key)
            if model_pair and not has_super:
                ewma_adj, ewma_n = compute_live_causal_ewma(stn_hist, obs_maps.get(stn_id, {}), cyc, kind, v_dt)
                super_final, super_base, _, _ = eval_super_mos_guidance(model_pair, feats, ewma_adj, ewma_n)
                cyc_slot[kind]["super_mos_f"] = round(super_final, 1)
                cyc_slot[kind]["super_base_f"] = round(super_base, 1)


def build_station_7d_verification(stn_id: str, obs_map: dict, hist_records: dict, today_mst: datetime.date) -> dict:
    """Builds the 8-day series (past 7 days + Today) for each synoptic cycle."""
    past_dates = [today_mst - datetime.timedelta(days=offset) for offset in range(7, -1, -1)]
    stn_hist = hist_records.get(stn_id, {})

    by_cycle = {}
    for cyc in ALL_CYCLES:
        cyc_out = {
            "min": [], "max": [],
            "min_mos_mae": None, "min_raw_mae": None, "min_super_mae": None,
            "max_mos_mae": None, "max_raw_mae": None, "max_super_mae": None,
        }
        for kind in ("min", "max"):
            mos_errs, raw_errs, super_errs = [], [], []
            for dt in past_dates:
                d_iso = dt.isoformat()
                fcst = stn_hist.get(d_iso, {}).get(cyc, {}).get(kind)
                obs_val = obs_map.get(d_iso, {}).get(kind)
                mos_f = fcst.get("mos_f") if fcst else None
                raw_f = fcst.get("raw_f") if fcst else None
                super_f = fcst.get("super_mos_f") if fcst else None
                if mos_f is not None and obs_val is not None:
                    mos_errs.append(abs(mos_f - obs_val))
                if raw_f is not None and obs_val is not None:
                    raw_errs.append(abs(raw_f - obs_val))
                if super_f is not None and obs_val is not None:
                    super_errs.append(abs(super_f - obs_val))
                cyc_out[kind].append({
                    "date": d_iso,
                    "label": f"Today {dt.strftime('%m/%d')}" if dt == today_mst else dt.strftime("%a %m/%d"),
                    "obs_f": obs_val,
                    "mos_f": mos_f,
                    "super_mos_f": super_f,
                    "raw_f": raw_f,
                })
            if mos_errs:
                cyc_out[f"{kind}_mos_mae"] = round(float(np.mean(mos_errs)), 2)
            if raw_errs:
                cyc_out[f"{kind}_raw_mae"] = round(float(np.mean(raw_errs)), 2)
            if super_errs:
                cyc_out[f"{kind}_super_mae"] = round(float(np.mean(super_errs)), 2)
        by_cycle[cyc] = cyc_out

    return by_cycle


def main():
    token = get_synoptic_token()
    with open(EQ_FILE, "r") as f:
        eq_bundle = json.load(f)

    super_models = {}
    if os.path.isdir(SUPER_MODELS_DIR):
        for cyc in ALL_CYCLES:
            p = os.path.join(SUPER_MODELS_DIR, f"{cyc}.joblib")
            if os.path.exists(p):
                cyc_data = joblib.load(p)
                for sid, period_map in cyc_data.items():
                    super_models.setdefault(sid, {})[cyc] = period_map
        print(f"Loaded Super MOS models for {len(super_models)} stations from {SUPER_MODELS_DIR}/.")

    stations = {
        sid: s for sid, s in eq_bundle["stations"].items()
        if not is_synthetic_coop_station(sid, s.get("meta", {}).get("name", ""))
    }
    now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    az_tz = zoneinfo.ZoneInfo("America/Phoenix")
    now_az = datetime.datetime.now(az_tz)
    today_mst = now_az.date()

    latest_syn = now_utc.replace(minute=0, second=0, microsecond=0)
    latest_syn -= datetime.timedelta(hours=(latest_syn.hour % 6))

    chosen_init = None
    chosen_cyc = None

    for back_hrs in range(0, 24, 6):
        cand_init = latest_syn - datetime.timedelta(hours=back_hrs)
        cyc_name = f"{cand_init.hour:02d}Z"
        probe = fetch_fhr_all_stations(cand_init, 36, stations)
        if probe and "tmp_2m" in next(iter(probe.values())):
            chosen_init = cand_init
            chosen_cyc = cyc_name
            break

    if chosen_init is None:
        raise RuntimeError("Could not find a complete synoptic HRRR run on AWS S3.")

    print(f"Active 48-hr Synoptic HRRR Cycle: {chosen_init.strftime('%Y-%m-%d %H:%MZ')} ({chosen_cyc})")

    fhrs_to_fetch = list(range(1, 37))
    with ThreadPoolExecutor(max_workers=16) as pool:
        fhr_results = dict(zip(fhrs_to_fetch, pool.map(lambda fh: fetch_fhr_all_stations(chosen_init, fh, stations), fhrs_to_fetch)))

    session = create_sync_session()
    syn_ids = [sid for sid, s in stations.items() if s["meta"].get("network") != "AZCLIMATE"]
    coop_ids = [sid for sid, s in stations.items() if s["meta"].get("network") == "AZCLIMATE"]

    obs_start = today_mst - datetime.timedelta(days=10)
    obs_maps = {}
    if syn_ids:
        print(f"Fetching 10-day UTC diurnal High/Low verification from Synoptic for {len(syn_ids)} stations...")
        obs_maps.update(fetch_synoptic_recent_obs_batch(session, stations, syn_ids, obs_start, today_mst, token))

    if coop_ids:
        coop_start = today_mst - datetime.timedelta(days=12)
        print(f"Fetching batched un-estimated COOP High/Low verification for {len(coop_ids)} stations...")
        obs_maps.update(fetch_coop_obs_batch(session, stations, coop_ids, coop_start, today_mst))

    hist_records = {}
    if os.path.exists(HIST_JSON):
        with open(HIST_JSON, "r") as f:
            hist_bundle = json.load(f)
        if hist_bundle.get("schema_version") == 2:
            hist_records = hist_bundle.get("records", {})

    # Backfill past 7 days BEFORE generating live forecasts so Causal EWMA has recent Super MOS base history
    backfill_past_7_days(stations, super_models, obs_maps, hist_records, today_mst)

    base_meta = {
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "updated_mst": now_az.strftime("%Y-%m-%d %I:%M %p MST"),
        "hrrr_init_utc": chosen_init.strftime("%Y-%m-%d %H:%MZ"),
        "synoptic_cycle": chosen_cyc,
    }

    all_stations_out = {}

    for stn_id, s_info in stations.items():
        meta = s_info["meta"]
        obs_map = obs_maps.get(stn_id, {})
        last_min, last_max, obs_date_lbl = get_latest_obs_display(obs_map, today_mst)

        var_arrays = {}
        for vkey in HRRR_IDX_PATTERNS:
            arr = np.full(36, np.nan, dtype=np.float32)
            for fh in fhrs_to_fetch:
                val = fhr_results.get(fh, {}).get(stn_id, {}).get(vkey)
                if val is not None:
                    arr[fh - 1] = val
            var_arrays[vkey] = arr

        hourly_curve = []
        for fh in fhrs_to_fetch:
            k_val = var_arrays["tmp_2m"][fh - 1]
            if not np.isnan(k_val):
                t_f = round((float(k_val) - 273.15) * 9.0 / 5.0 + 32.0, 1)
                valid_az = (chosen_init + datetime.timedelta(hours=fh)).replace(tzinfo=datetime.timezone.utc).astimezone(az_tz)
                hourly_curve.append({
                    "fhr": fh,
                    "time_mst": valid_az.strftime("%a %I %p"),
                    "raw_temp_f": t_f,
                })

        periods_out = []
        super_periods_out = []
        cycle_eqs = s_info["cycles"][chosen_cyc]
        stn_hist = hist_records.setdefault(stn_id, {})

        for p_key, eq in cycle_eqs.items():
            feats = extract_period_features(var_arrays, eq, chosen_init, meta)
            if not feats:
                continue
            feats = add_physics_features(feats, var_arrays, eq["fhrs"])

            active_val, raw_val, mos_eq_val, used_fallback = eval_period_guidance(eq, feats)
            verify_dt = get_verify_date_mst(chosen_init, eq["fhrs"])
            v_iso = verify_dt.isoformat()
            kind = eq["kind"]
            win_desc = format_fhr_window_desc(chosen_init, eq["fhrs"], az_tz)

            cyc_slot = stn_hist.setdefault(v_iso, {}).setdefault(chosen_cyc, {})
            if p_key in ("min_1", "max_1") or kind not in cyc_slot:
                cyc_slot[kind] = {
                    "mos_f": round(active_val, 1),
                    "raw_f": round(raw_val, 1),
                    "used_raw_fallback": used_fallback,
                    "init_utc": chosen_init.strftime("%Y-%m-%d %H:%MZ"),
                }

            breakdown = [{"term": "Intercept", "value": 1.0, "weight": round(eq["intercept"], 4), "contrib": round(eq["intercept"], 2)}]
            for v, w in zip(eq["predictors"], eq["weights"]):
                breakdown.append({
                    "term": v,
                    "value": round(feats[v], 2),
                    "weight": round(w, 4),
                    "contrib": round(feats[v] * w, 2),
                })

            periods_out.append({
                "key": p_key,
                "kind": kind,
                "label": eq["label"],
                "fhrs": eq["fhrs"],
                "window_desc": win_desc,
                "verify_date": verify_dt.strftime("%a, %b %d"),
                "raw_hrrr_f": round(raw_val, 1),
                "mos_f": round(active_val, 1),
                "mos_eq_f": round(mos_eq_val, 1),
                "used_raw_fallback": used_fallback,
                "delta_f": round(active_val - raw_val, 1),
                "holdout_mos_mae": eq["holdout_mos_mae"],
                "holdout_raw_mae": eq["holdout_raw_mae"],
                "breakdown": breakdown,
            })

            model_pair = super_models.get(stn_id, {}).get(chosen_cyc, {}).get(p_key)
            if model_pair:
                ewma_adj, ewma_n = compute_live_causal_ewma(stn_hist, obs_map, chosen_cyc, kind, verify_dt)
                super_final, super_base, super_breakdown, top_drivers = eval_super_mos_guidance(model_pair, feats, ewma_adj, ewma_n)
                if p_key in ("min_1", "max_1") or "super_mos_f" not in cyc_slot.get(kind, {}):
                    cyc_slot[kind]["super_mos_f"] = round(super_final, 1)
                    cyc_slot[kind]["super_base_f"] = round(super_base, 1)

                super_periods_out.append({
                    "key": p_key,
                    "kind": kind,
                    "label": eq["label"],
                    "fhrs": eq["fhrs"],
                    "window_desc": win_desc,
                    "verify_date": verify_dt.strftime("%a, %b %d"),
                    "raw_hrrr_f": round(raw_val, 1),
                    "mos_f": round(super_final, 1),
                    "mos_eq_f": round(super_base, 1),
                    "used_raw_fallback": False,
                    "delta_f": round(super_final - raw_val, 1),
                    "holdout_mos_mae": eq.get("super_holdout_mae", eq["holdout_mos_mae"]),
                    "holdout_raw_mae": eq["holdout_raw_mae"],
                    "ridge_alpha": eq.get("super_ridge_alpha"),
                    "ewma_obs_days": ewma_n,
                    "breakdown": super_breakdown,
                    "top_drivers": top_drivers,
                })

        prune_cutoff = (today_mst - datetime.timedelta(days=21)).isoformat()
        for old_iso in [d for d in stn_hist if d < prune_cutoff]:
            del stn_hist[old_iso]

        all_stations_out[stn_id] = {
            "id": stn_id,
            "name": meta["name"],
            "network": meta["network"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "elev_ft": meta.get("elev_ft", 5000),
            "obs_date_label": obs_date_lbl,
            "prev_obs_min": round(last_min, 1) if last_min is not None else None,
            "prev_obs_max": round(last_max, 1) if last_max is not None else None,
            "periods": periods_out,
            "models": {
                "original": {"periods": periods_out},
                "super": {"periods": super_periods_out},
            },
            "hourly_curve": hourly_curve,
            "past_7d_verification": {},
        }

    for stn_id in all_stations_out:
        all_stations_out[stn_id]["past_7d_verification"] = build_station_7d_verification(
            stn_id, obs_maps.get(stn_id, {}), hist_records, today_mst
        )

    curated_latest_out = build_curated_latest_forecasts(all_stations_out)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(HIST_JSON, "w") as f:
        json.dump({"schema_version": 2, "updated_utc": base_meta["updated_utc"], "records": hist_records}, f, indent=2)
    with open(ALL_OUT_JSON, "w") as f:
        json.dump({**base_meta, "stations": all_stations_out}, f, indent=2)
    with open(OUT_JSON, "w") as f:
        json.dump({**base_meta, "stations": curated_latest_out}, f, indent=2)

    print(
        f"Wrote {len(all_stations_out)} total stations to {ALL_OUT_JSON} and "
        f"{len(curated_latest_out)} curated Original MOS control stations to {OUT_JSON}."
    )


if __name__ == "__main__":
    main()
