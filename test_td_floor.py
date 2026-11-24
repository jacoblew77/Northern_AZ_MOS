"""
test_td_floor.py — Zero-API-Call Backtest of Dewpoint Floor Guardrails for Northern AZ MOS
Uses cached HRRR-Zarr pixel matrices (zarr_pixel_cache/) and raw observations (obs_cache/)
with a strict 3-way chronological split:
  - 65% Train:      Fits standard forward-screening OLS MOS equations
  - 15% Validation: Tunes floor type (Hard Min Td, Hard Mean Td, Damped Min Td) & offset c
  - 20% Blind Test: Evaluates out-of-sample MAE, RMSE, Triggered MAE/Bias, & Worst Cold Bust
"""
import argparse
import datetime
import json
import os
import pickle

import numpy as np
import pandas as pd

from mos_core import CANDIDATE_PREDICTORS, CYCLE_PERIODS, extract_period_features, get_verify_date_mst
from train_mos import CACHE_DIR, OBS_CACHE_DIR, SAMPLE_STEP_DAYS, forward_screening_regression

EQ_FILE = "mos_equations.json"
RESULTS_FILE = "td_floor_experiment_results.json"

# High moisture-sensitivity stations + 2 temperature-only control sites (KPAN, AZ82)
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
    "KPAN",    # Control: Payson Airport (no moisture terms)
    "AZ82",    # Control: Mogollon ASOS (no moisture terms)
]

C_OFFSETS = [round(0.5 * i, 1) for i in range(0, 21)]  # 0.0°F to 10.0°F in 0.5°F steps
DAMPING_ALPHAS = [0.5, 0.75, 1.0]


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


def apply_floor(mos_pred: np.ndarray, td_ref: np.ndarray, c_offset: float, alpha: float) -> np.ndarray:
    valid = ~np.isnan(td_ref)
    out = mos_pred.copy()
    floor_val = td_ref[valid] - c_offset
    lift = np.maximum(0.0, floor_val - out[valid])
    out[valid] = out[valid] + alpha * lift
    return out


def tune_floor_on_validation(
    val_mos: np.ndarray,
    val_obs: np.ndarray,
    val_min_td: np.ndarray,
    val_mean_td: np.ndarray,
    min_val_gain: float = 0.03,
) -> dict:
    """Selects the best floor rule on the 15% validation slice, or 'none' if gain < min_val_gain."""
    base_mae = float(np.mean(np.abs(val_mos - val_obs)))
    best_cfg = {"mode": "none", "ref": "none", "c": None, "alpha": 0.0, "val_mae": base_mae}

    candidates = [
        ("hard_min_td", "min_td", val_min_td, [1.0]),
        ("hard_mean_td", "mean_td", val_mean_td, [1.0]),
        ("damped_min_td", "min_td", val_min_td, DAMPING_ALPHAS),
    ]

    for mode_name, ref_key, td_arr, alphas in candidates:
        for alpha in alphas:
            for c in C_OFFSETS:
                pred = apply_floor(val_mos, td_arr, c, alpha)
                mae = float(np.mean(np.abs(pred - val_obs)))
                if mae < best_cfg["val_mae"]:
                    best_cfg = {
                        "mode": mode_name if alpha == 1.0 or mode_name != "damped_min_td" else f"damped_min_td_a{alpha}",
                        "ref": ref_key,
                        "c": c,
                        "alpha": alpha,
                        "val_mae": mae,
                    }

    if (base_mae - best_cfg["val_mae"]) < min_val_gain:
        return {"mode": "none", "ref": "none", "c": None, "alpha": 0.0, "val_mae": round(base_mae, 3)}

    best_cfg["val_mae"] = round(best_cfg["val_mae"], 3)
    return best_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-stations", action="store_true", help="Evaluate all cached stations instead of the curated moisture subset.")
    parser.add_argument("--stations", default="", help="Comma-separated list of station IDs to test (overrides default subset).")
    parser.add_argument("--min-val-gain", type=float, default=0.03, help="Minimum validation MAE improvement (°F) required to activate a floor.")
    parser.add_argument("--apply-to-equations", action="store_true", help="Write tuned td_floor parameters into mos_equations.json when blind test MAE also improves.")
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

    print(f"Running Dewpoint Floor Backtest across {len(target_ids)} station(s)...")
    print("Split: 65% Train (OLS fit) | 15% Validation (tune c & alpha) | 20% Blind Test\n")

    station_summaries = []
    detailed_records = {}
    applied_count = 0

    for sid in target_ids:
        if sid not in all_eq_stations:
            print(f"[!] {sid} not found in {EQ_FILE} — skipping.")
            continue

        obs_df = load_obs_pkl(sid)
        zarr_bundle = load_zarr_matrix_pkl(sid)
        if obs_df.empty or not zarr_bundle:
            print(f"[!] Missing obs_cache or zarr_pixel_cache for {sid} — skipping.")
            continue

        meta = all_eq_stations[sid]["meta"]
        run_dts = zarr_bundle["run_dts"]
        var_mats = zarr_bundle["vars"]

        # Aggregate blind test arrays across all cycles & min periods for this station
        stn_raw_all, stn_mos_all, stn_flr_all, stn_obs_all, stn_tdmin_all = [], [], [], [], []
        stn_period_details = {}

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

                    min_td_f = compute_window_min_dpt_f(var_arrays, period["fhrs"])
                    feats["hrrr_min_dp2m"] = min_td_f if not np.isnan(min_td_f) else feats["hrrr_win_dp2m"]
                    feats["target"] = float(target_val)
                    feats["verify_date"] = v_date
                    rows.append(feats)

                if len(rows) < 200:
                    continue

                df_p = pd.DataFrame(rows).sort_values("verify_date").reset_index(drop=True)
                n = len(df_p)
                i_tr = int(n * 0.65)
                i_va = int(n * 0.80)

                tr_df = df_p.iloc[:i_tr]
                va_df = df_p.iloc[i_tr:i_va]
                te_df = df_p.iloc[i_va:]

                # 1. Fit OLS on 65% Train
                sel_vars, wts = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)

                def predict_ols(sub_df: pd.DataFrame) -> np.ndarray:
                    return np.column_stack([np.ones(len(sub_df)), sub_df[sel_vars].values]) @ wts

                va_mos = predict_ols(va_df)
                te_mos = predict_ols(te_df)
                te_raw = te_df["hrrr_ext_t"].values
                te_obs = te_df["target"].values
                te_min_td = te_df["hrrr_min_dp2m"].values
                te_mean_td = te_df["hrrr_win_dp2m"].values

                # 2. Tune floor parameters on 15% Validation
                cfg = tune_floor_on_validation(
                    va_mos,
                    va_df["target"].values,
                    va_df["hrrr_min_dp2m"].values,
                    va_df["hrrr_win_dp2m"].values,
                    min_val_gain=args.min_val_gain,
                )

                # 3. Apply chosen rule to 20% Blind Test
                if cfg["mode"] == "none":
                    te_flr = te_mos.copy()
                else:
                    ref_arr = te_min_td if cfg["ref"] == "min_td" else te_mean_td
                    te_flr = apply_floor(te_mos, ref_arr, cfg["c"], cfg["alpha"])

                mos_mae = float(np.mean(np.abs(te_mos - te_obs)))
                flr_mae = float(np.mean(np.abs(te_flr - te_obs)))
                triggered = np.abs(te_flr - te_mos) > 1e-6
                trig_cnt = int(np.sum(triggered))

                p_rec = {
                    "tuned_rule": cfg,
                    "blind_test_n": len(te_df),
                    "blind_raw_mae": round(float(np.mean(np.abs(te_raw - te_obs))), 3),
                    "blind_mos_mae": round(mos_mae, 3),
                    "blind_floor_mae": round(flr_mae, 3),
                    "delta_mae": round(flr_mae - mos_mae, 3),
                    "triggered_nights": trig_cnt,
                    "triggered_pct": round(100.0 * trig_cnt / len(te_df), 1),
                    "triggered_mos_mae": round(float(np.mean(np.abs(te_mos[triggered] - te_obs[triggered]))), 3) if trig_cnt else None,
                    "triggered_floor_mae": round(float(np.mean(np.abs(te_flr[triggered] - te_obs[triggered]))), 3) if trig_cnt else None,
                    "triggered_mos_bias": round(float(np.mean(te_mos[triggered] - te_obs[triggered])), 3) if trig_cnt else None,
                    "triggered_floor_bias": round(float(np.mean(te_flr[triggered] - te_obs[triggered])), 3) if trig_cnt else None,
                }
                stn_period_details[f"{cyc}_{period['key']}"] = p_rec

                if args.apply_to_equations and cfg["mode"] != "none" and flr_mae < mos_mae:
                    eq_target = all_eq_stations[sid]["cycles"][cyc][period["key"]]
                    eq_target["td_floor"] = {
                        "ref": cfg["ref"],
                        "c": cfg["c"],
                        "alpha": cfg["alpha"],
                    }
                    applied_count += 1

                stn_raw_all.append(te_raw)
                stn_mos_all.append(te_mos)
                stn_flr_all.append(te_flr)
                stn_obs_all.append(te_obs)
                stn_tdmin_all.append(te_min_td)

        if not stn_obs_all:
            continue

        all_raw = np.concatenate(stn_raw_all)
        all_mos = np.concatenate(stn_mos_all)
        all_flr = np.concatenate(stn_flr_all)
        all_obs = np.concatenate(stn_obs_all)

        triggered_all = np.abs(all_flr - all_mos) > 1e-6
        n_trig = int(np.sum(triggered_all))
        n_tot = len(all_obs)

        raw_mae = float(np.mean(np.abs(all_raw - all_obs)))
        mos_mae = float(np.mean(np.abs(all_mos - all_obs)))
        flr_mae = float(np.mean(np.abs(all_flr - all_obs)))
        mos_rmse = float(np.sqrt(np.mean((all_mos - all_obs) ** 2)))
        flr_rmse = float(np.sqrt(np.mean((all_flr - all_obs) ** 2)))

        # Worst cold error (most negative Forecast - Observed)
        worst_cold_mos = float(np.min(all_mos - all_obs))
        worst_cold_flr = float(np.min(all_flr - all_obs))

        trig_mos_mae = float(np.mean(np.abs(all_mos[triggered_all] - all_obs[triggered_all]))) if n_trig else np.nan
        trig_flr_mae = float(np.mean(np.abs(all_flr[triggered_all] - all_obs[triggered_all]))) if n_trig else np.nan
        trig_mos_bias = float(np.mean(all_mos[triggered_all] - all_obs[triggered_all])) if n_trig else np.nan
        trig_flr_bias = float(np.mean(all_flr[triggered_all] - all_obs[triggered_all])) if n_trig else np.nan

        summary_row = {
            "id": sid,
            "name": meta["name"],
            "network": meta["network"],
            "blind_n": n_tot,
            "raw_mae": round(raw_mae, 2),
            "mos_mae": round(mos_mae, 2),
            "floor_mae": round(flr_mae, 2),
            "delta_mae": round(flr_mae - mos_mae, 3),
            "mos_rmse": round(mos_rmse, 2),
            "floor_rmse": round(flr_rmse, 2),
            "trig_pct": round(100.0 * n_trig / n_tot, 1),
            "trig_mos_mae": round(trig_mos_mae, 2) if n_trig else None,
            "trig_flr_mae": round(trig_flr_mae, 2) if n_trig else None,
            "trig_mos_bias": round(trig_mos_bias, 2) if n_trig else None,
            "trig_flr_bias": round(trig_flr_bias, 2) if n_trig else None,
            "worst_cold_mos": round(worst_cold_mos, 1),
            "worst_cold_flr": round(worst_cold_flr, 1),
        }
        station_summaries.append(summary_row)
        detailed_records[sid] = {"summary": summary_row, "periods": stn_period_details}

    # Print formatted comparison table
    header = (
        f"{'ID':8s} | {'Station':26s} | {'MOS MAE':7s} | {'Flr MAE':7s} | {'ΔMAE':7s} | "
        f"{'RMSE':11s} | {'Trig%':5s} | {'Trig MAE (M->F)':14s} | {'Trig Bias (M->F)':16s} | {'Worst Cold (M->F)':17s}"
    )
    print(header)
    print("-" * len(header))
    for r in station_summaries:
        trig_mae_s = f"{r['trig_mos_mae']:.2f}->{r['trig_flr_mae']:.2f}" if r["trig_mos_mae"] is not None else "n/a"
        trig_bias_s = f"{r['trig_mos_bias']:+.2f}->{r['trig_flr_bias']:+.2f}" if r["trig_mos_bias"] is not None else "n/a"
        print(
            f"{r['id']:8s} | {r['name'][:26]:26s} | {r['mos_mae']:6.2f}° | {r['floor_mae']:6.2f}° | "
            f"{r['delta_mae']:+6.3f}° | {r['mos_rmse']:.2f}->{r['floor_rmse']:.2f} | {r['trig_pct']:4.1f}% | "
            f"{trig_mae_s:14s} | {trig_bias_s:16s} | {r['worst_cold_mos']:+5.1f}°->{r['worst_cold_flr']:+5.1f}°"
        )

    out_payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "65% train / 15% validation / 20% blind test",
        "min_val_gain": args.min_val_gain,
        "station_summaries": station_summaries,
        "details": detailed_records,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved detailed experiment report to {RESULTS_FILE}.")

    if args.apply_to_equations:
        with open(EQ_FILE, "w") as f:
            json.dump(eq_bundle, f, indent=2)
        print(f"Applied {applied_count} validated td_floor rules into {EQ_FILE}.")


if __name__ == "__main__":
    main()
