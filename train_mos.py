"""
train_mos.py — Unified Northern AZ Trainer: Original MOS + Super MOS + Hyper MOS (J2 Min / J4 Max)
- Reuses cached HRRR-Zarr pixel matrices, raw un-estimated observations, and 82-member
  global ensemble caches (GFS 0.25 + 51-mem IFS ENS + 31-mem GEFS ENS) with zero extra API calls.
- Repairs station elevation artifacts (e.g. Phantom Ranch AZ6471 -> 2,530 ft).
- Saves equations to `mos_equations.json` and compact binary models to `super_models/` and
  `hyper_models/` (uploaded to the `models-latest` GitHub Release so `.git` stays tiny).
"""
import argparse
import datetime
import json
import math
import multiprocessing as mp
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from experiment_mos_suite import (
    attach_analog_twin_features,
    attach_causal_error_memory_features,
    attach_mesoscale_features,
    attach_multimodel_super82_fast,
    clean_and_winsorize_xy,
    ensure_gefs_ens_archive_cache,
    ensure_gfs_archive_cache,
    ensure_ifs_ens_archive_cache,
    extract_station_data_worker,
    forward_screening_regression,
    precompute_slot_cell_tables,
)
from mos_core import (
    ANALOG_MATCH_COLS,
    CANDIDATE_PREDICTORS,
    CYCLE_PERIODS,
    FULL_J4_COLS,
    GLOBAL_PEER_COLS,
    NETWORK_PRIORITY,
    PHYSICS_V2_COLS,
    REGIME_KERNEL_COLS,
    STATIC_POOLED_COLS,
    SUPER82_COLS,
    build_neighbor_topology,
    is_synthetic_coop_station,
    normalize_station_elev,
)

warnings.filterwarnings("ignore")

STATIONS_FILE = "stations.json"
OUTPUT_EQ_FILE = "mos_equations.json"
SUPER_DIR = "super_models"
HYPER_DIR = "hyper_models"


def collapse_linear_pipeline(pipe) -> tuple:
    sc = pipe.steps[0][1]
    reg = pipe.steps[1][1]
    scale = np.where(sc.scale_ < 1e-12, 1.0, sc.scale_)
    w = (reg.coef_ / scale).astype(np.float32)
    b = float(reg.intercept_ - np.sum(reg.coef_ * sc.mean_ / scale))
    return w, b


def fit_harmonic_bias_weights(doy_tr: np.ndarray, diff_tr: np.ndarray) -> list:
    ok = np.isfinite(diff_tr)
    if np.sum(ok) < 60:
        med = float(np.nanmedian(diff_tr[ok])) if np.any(ok) else 0.0
        return [round(med, 4), 0.0, 0.0]
    ang = 2.0 * math.pi * doy_tr[ok] / 365.25
    X = np.column_stack([np.ones(np.sum(ok)), np.sin(ang), np.cos(ang)])
    w, _, _, _ = np.linalg.lstsq(X, diff_tr[ok], rcond=None)
    return [round(float(v), 4) for v in w]


def build_analog_pack(df_tr: pd.DataFrame) -> dict:
    mat = np.nan_to_num(df_tr[ANALOG_MATCH_COLS].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.mean(mat, axis=0)
    sd = np.where(np.std(mat, axis=0) < 1e-6, 1.0, np.std(mat, axis=0))
    col_w = np.array([1.0, 1.5, 1.0, 1.2, 1.4, 1.2, 1.0, 1.3], dtype=np.float64)
    zw_tr = (((mat - mu) / sd) * col_w).astype(np.float16)
    res_tr = (df_tr["target"].values - df_tr["hrrr_ext_t"].values).astype(np.float16)
    doy_tr = df_tr["verify_date"].dt.dayofyear.values.astype(np.int16)
    return {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "zw_tr": zw_tr, "res_tr": res_tr, "doy_tr": doy_tr}


def fit_l1_simplex_weights(pred_mat_oof: np.ndarray, y_oof: np.ndarray, prior: np.ndarray, max_single: float = 0.50) -> np.ndarray:
    m = pred_mat_oof.shape[1]
    res = minimize(
        lambda w: float(np.mean(np.abs(y_oof - pred_mat_oof @ w)) + 0.06 * np.sum((w - prior) ** 2)),
        x0=prior.copy(),
        bounds=[(0.0, max_single)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
        options={"maxiter": 100, "ftol": 1e-5},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return (w_opt / max(1e-9, np.sum(w_opt))).astype(np.float32)


def fit_station_production_worker(task: tuple) -> dict:
    """Fits Original OLS + Super MOS + Hyper MOS (J2 for Min, J4 for Max) for one (station, slot)."""
    sid, slot_key, kind, df_full, split_idx, fold_cutoffs, reg_full, reg_oof, bias_harmonics = task

    tr_df = df_full.iloc[:split_idx]
    te_df = df_full.iloc[split_idx:]
    y_all = df_full["target"].values.astype(np.float64)
    raw_all = df_full["hrrr_ext_t"].values.astype(np.float64)
    res_tr = y_all[:split_idx] - raw_all[:split_idx]
    raw_mae = float(np.mean(np.abs(raw_all[split_idx:] - y_all[split_idx:])))

    # 1. Original MOS (Forward Screening OLS)
    sel_ols, wts_ols = forward_screening_regression(tr_df, "target", CANDIDATE_PREDICTORS)
    te_ols = np.column_stack([np.ones(len(te_df)), te_df[sel_ols].values]) @ wts_ols
    ols_mae = float(np.mean(np.abs(te_ols - y_all[split_idx:])))

    # 2. Super MOS (50% Ridge + 50% L1-HistGBDT on 39 v2 features)
    X_tr_v2, st_v2 = clean_and_winsorize_xy(tr_df, PHYSICS_V2_COLS)
    X_te_v2, _ = clean_and_winsorize_xy(te_df, PHYSICS_V2_COLS, st_v2)
    ridge_v2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 25))).fit(X_tr_v2, res_tr)
    gbdt_v2 = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.04, max_iter=160,
        max_depth=4, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
    ).fit(X_tr_v2, res_tr)

    w_rv2, b_rv2 = collapse_linear_pipeline(ridge_v2)
    alpha_v2 = float(ridge_v2.steps[1][1].alpha_)
    pred_super_te = raw_all[split_idx:] + 0.5 * (X_te_v2 @ w_rv2 + b_rv2) + 0.5 * gbdt_v2.predict(X_te_v2)
    super_mae = float(np.mean(np.abs(pred_super_te - y_all[split_idx:])))

    # 3. Hyper MOS: J2 (5-model Super82) for `min`, J4 (7-model Causal Memory + Tukey + Global Peer) for `max`
    is_max = (kind == "max")
    h_cols = FULL_J4_COLS if is_max else SUPER82_COLS
    X_tr_h, st_h = clean_and_winsorize_xy(tr_df, h_cols)
    X_all_h, _ = clean_and_winsorize_xy(df_full, h_cols, st_h)
    anen_all = df_full["anen_med_res"].values.astype(np.float64)
    v_dates = df_full["verify_date"]

    if is_max:
        Xg_tr, st_g = clean_and_winsorize_xy(tr_df, GLOBAL_PEER_COLS)
        Xg_all, _ = clean_and_winsorize_xy(df_full, GLOBAL_PEER_COLS, st_g)
        g_anch = df_full["super82_mean_bc_t"].values.astype(np.float64)

    def _fit_learners(X_fit, r_fit, X_ev):
        rp = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20))).fit(X_fit, r_fit)
        wr, br = collapse_linear_pipeline(rp)
        try:
            hp = make_pipeline(StandardScaler(), HuberRegressor(alpha=18.0, epsilon=1.35, max_iter=220)).fit(X_fit, r_fit)
            wh, bh = collapse_linear_pipeline(hp)
            w_lin, b_lin = (0.55 * wr + 0.45 * wh).astype(np.float32), float(0.55 * br + 0.45 * bh)
        except Exception:
            w_lin, b_lin = wr, br
        p_lin = X_ev @ w_lin + b_lin

        lgb = LGBMRegressor(
            objective="mae", n_estimators=210, learning_rate=0.038, num_leaves=15, max_depth=5,
            min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=0.5, reg_lambda=2.5, n_jobs=1, random_state=42, verbose=-1,
        ).fit(X_fit, r_fit)
        p_lgb = lgb.predict(X_ev)

        cat = CatBoostRegressor(
            loss_function="MAE", iterations=230, learning_rate=0.045, depth=5,
            l2_leaf_reg=4.0, random_seed=42, thread_count=1, verbose=0,
        ).fit(X_fit, r_fit)
        p_cat = cat.predict(X_ev)

        q25, q75, p_tuk = None, None, None
        if is_max:
            q25 = LGBMRegressor(
                objective="quantile", alpha=0.25, n_estimators=160, learning_rate=0.042, num_leaves=15,
                max_depth=5, min_child_samples=28, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
                reg_lambda=3.0, n_jobs=1, random_state=101, verbose=-1,
            ).fit(X_fit, r_fit)
            q75 = LGBMRegressor(
                objective="quantile", alpha=0.75, n_estimators=160, learning_rate=0.042, num_leaves=15,
                max_depth=5, min_child_samples=28, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
                reg_lambda=3.0, n_jobs=1, random_state=202, verbose=-1,
            ).fit(X_fit, r_fit)
            p_tuk = 0.20 * q25.predict(X_ev) + 0.60 * p_lgb + 0.20 * q75.predict(X_ev)
        return (w_lin, b_lin, lgb, cat, q25, q75), (p_lin, p_lgb, p_cat, p_tuk)

    oof_mats, oof_ys = [], []
    for k in range(len(fold_cutoffs) - 1):
        c_s, c_e = fold_cutoffs[k], fold_cutoffs[k + 1]
        tr_m = (v_dates < c_s).values & (np.arange(len(df_full)) < split_idx)
        va_m = (v_dates >= c_s).values & (v_dates < c_e).values & (np.arange(len(df_full)) < split_idx)
        if np.sum(tr_m) < 120 or np.sum(va_m) < 25:
            continue
        _, (pl_v, pg_v, pc_v, pt_v) = _fit_learners(X_all_h[tr_m], y_all[tr_m] - raw_all[tr_m], X_all_h[va_m])
        rv = raw_all[va_m]
        c_list = [rv + pl_v, rv + pg_v, rv + pc_v, rv + reg_oof[va_m], rv + anen_all[va_m]]
        if is_max:
            rg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 16))).fit(Xg_all[tr_m], y_all[tr_m] - g_anch[tr_m])
            lg = LGBMRegressor(objective="mae", n_estimators=140, learning_rate=0.042, num_leaves=11, max_depth=4, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=4.0, n_jobs=1, random_state=77, verbose=-1).fit(Xg_all[tr_m], y_all[tr_m] - g_anch[tr_m])
            c_list.extend([rv + pt_v, g_anch[va_m] + 0.55 * rg.predict(Xg_all[va_m]) + 0.45 * lg.predict(Xg_all[va_m])])
        oof_mats.append(np.column_stack(c_list))
        oof_ys.append(y_all[va_m])

    (w_lin, b_lin, lgb_f, cat_f, q25_f, q75_f), (pl_a, pg_a, pc_a, pt_a) = _fit_learners(X_tr_h, res_tr, X_all_h)
    cols_all = [raw_all + pl_a, raw_all + pg_a, raw_all + pc_a, raw_all + reg_full, raw_all + anen_all]

    gp_pack = None
    if is_max:
        rg_f = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 16))).fit(Xg_tr, y_all[:split_idx] - g_anch[:split_idx])
        w_gp, b_gp = collapse_linear_pipeline(rg_f)
        lg_f = LGBMRegressor(objective="mae", n_estimators=140, learning_rate=0.042, num_leaves=11, max_depth=4, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=4.0, n_jobs=1, random_state=77, verbose=-1).fit(Xg_tr, y_all[:split_idx] - g_anch[:split_idx])
        p_gp_all = g_anch + 0.55 * (Xg_all @ w_gp + b_gp) + 0.45 * lg_f.predict(Xg_all)
        cols_all.extend([raw_all + pt_a, p_gp_all])
        gp_pack = {"stats": st_g, "w_ridge": w_gp, "b_ridge": b_gp, "lgb_str": lg_f.booster_.model_to_string()}

    prior = np.array([0.16, 0.20, 0.22, 0.16, 0.03, 0.15, 0.08] if is_max else [0.22, 0.28, 0.28, 0.18, 0.04], dtype=np.float64)
    w_stack = fit_l1_simplex_weights(np.vstack(oof_mats), np.concatenate(oof_ys), prior) if oof_mats else prior.astype(np.float32)
    pred_hyper_all = np.column_stack(cols_all) @ w_stack
    hyper_mae = float(np.mean(np.abs(pred_hyper_all[split_idx:] - y_all[split_idx:])))

    # Serialize CatBoost to raw CBM bytes (~28 KB) and LightGBM to compact model string
    cb_tmp = f"/tmp/cb_{os.getpid()}_{sid}_{slot_key}.cbm"
    cat_f.save_model(cb_tmp, format="cbm")
    with open(cb_tmp, "rb") as f:
        cb_bytes = f.read()
    os.remove(cb_tmp)

    med_hrrr_off = float(np.median(y_all[:split_idx] - raw_all[:split_idx]))
    med_glob_off = float(np.median(y_all[:split_idx] - df_full["super82_mean_bc_t"].values[:split_idx]))

    return {
        "sid": sid,
        "slot_key": slot_key,
        "ols_eq": {
            "kind": kind,
            "intercept": round(float(wts_ols[0]), 6),
            "predictors": sel_ols,
            "weights": [round(float(w), 6) for w in wts_ols[1:]],
            "holdout_raw_mae": round(raw_mae, 2),
            "holdout_mos_mae": round(ols_mae, 2),
            "holdout_super_mae": round(super_mae, 2),
            "holdout_hyper_mae": round(hyper_mae, 2),
            "sample_size": len(df_full),
        },
        "super_slot": {
            "stats": st_v2,
            "w_ridge": w_rv2,
            "b_ridge": b_rv2,
            "x_mean": np.mean(X_tr_v2, axis=0).astype(np.float32),
            "ridge_alpha": round(alpha_v2, 2),
            "gbdt": gbdt_v2,
            "holdout_mos_mae": round(super_mae, 2),
            "holdout_raw_mae": round(raw_mae, 2),
        },
        "hyper_slot": {
            "arch": "J4_causal_memory_trees" if is_max else "J2_super82_gefs_ifs",
            "cols": h_cols,
            "stats": st_h,
            "x_mean": np.mean(X_tr_h, axis=0).astype(np.float32),
            "w_lin": w_lin,
            "b_lin": b_lin,
            "lgb_str": lgb_f.booster_.model_to_string(),
            "cb_bytes": cb_bytes,
            "q25_str": q25_f.booster_.model_to_string() if q25_f is not None else None,
            "q75_str": q75_f.booster_.model_to_string() if q75_f is not None else None,
            "gp_pack": gp_pack,
            "w_stack": w_stack,
            "analog_pack": build_analog_pack(tr_df),
            "bias_harmonics": bias_harmonics,
            "med_hrrr_off": round(med_hrrr_off, 3),
            "med_glob_off": round(med_glob_off, 3),
            "holdout_mos_mae": round(hyper_mae, 2),
            "holdout_raw_mae": round(raw_mae, 2),
        },
    }


def fit_regional_slot_model(slot_dfs: dict, cols: list, cutoff_dt: pd.Timestamp) -> tuple:
    frames = [df[df["verify_date"] < cutoff_dt] for df in slot_dfs.values() if len(df[df["verify_date"] < cutoff_dt]) >= 80]
    if not frames:
        return None, None
    big_tr = pd.concat(frames, ignore_index=True)
    X_p, st_p = clean_and_winsorize_xy(big_tr, cols)
    res_p = (big_tr["target"].values - big_tr["hrrr_ext_t"].values).astype(np.float64)
    mdl = LGBMRegressor(
        objective="mae", n_estimators=210, learning_rate=0.045, num_leaves=31, max_depth=6,
        min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_lambda=3.0, n_jobs=1, random_state=42, verbose=-1,
    ).fit(X_p, res_p)
    return mdl, st_p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--discover-networks", action="store_true")
    parser.add_argument("--prune-stations", action="store_true")
    parser.add_argument("--min-por-start", default="2021-03-01")
    parser.add_argument("--min-valid-days", type=int, default=1400)
    parser.add_argument("--retrain-all", action="store_true")
    parser.add_argument("--refresh-obs", action="store_true")
    args = parser.parse_args()

    mp_ctx = mp.get_context("forkserver")
    os.makedirs(SUPER_DIR, exist_ok=True)
    os.makedirs(HYPER_DIR, exist_ok=True)

    with open(STATIONS_FILE, "r") as f:
        raw_stations = json.load(f)
    old_eq = json.load(open(OUTPUT_EQ_FILE, "r")) if os.path.exists(OUTPUT_EQ_FILE) else {"stations": {}}

    all_meta = {}
    for sid, m in raw_stations.items():
        if is_synthetic_coop_station(sid, m.get("name", "")):
            continue
        meta = dict(old_eq.get("stations", {}).get(sid, {}).get("meta", m))
        meta.update(m)
        meta["elev_ft"] = normalize_station_elev(sid, meta.get("elev_ft", 5000))
        all_meta[sid] = meta
    all_meta = dict(sorted(all_meta.items(), key=lambda kv: (NETWORK_PRIORITY.get(kv[1].get("network", ""), 99), kv[0])))
    with open(STATIONS_FILE, "w") as f:
        json.dump(all_meta, f, indent=2)

    print(f"1/4 Loading Global Ensemble Caches (GFS + 51-mem IFS + 31-mem GEFS) for {len(all_meta)} stations...")
    gfs_cache = ensure_gfs_archive_cache(all_meta)
    ifs_cache = ensure_ifs_ens_archive_cache(all_meta)
    gefs_cache = ensure_gefs_ens_archive_cache(all_meta)
    topo = build_neighbor_topology(all_meta)

    extracted_store = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
        futs = {pool.submit(extract_station_data_worker, (sid, meta)): sid for sid, meta in all_meta.items()}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="2/4 Restoring Bounded HRRR v3 Station Caches", unit="stn"):
            res = fut.result()
            if res and res.get("periods"):
                extracted_store[res["sid"]] = res

    valid_sids = sorted(extracted_store.keys(), key=lambda s: (NETWORK_PRIORITY.get(all_meta[s].get("network", ""), 99), s))
    equations_bundle = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hyper_architecture": {"min": "J2_super82_gefs_ifs", "max": "J4_causal_memory_trees"},
        "stations": {sid: {"meta": extracted_store[sid]["meta"], "cycles": {c: {} for c in CYCLE_PERIODS}} for sid in valid_sids},
    }
    super_by_stn = {sid: {} for sid in valid_sids}
    hyper_by_stn = {sid: {} for sid in valid_sids}
    regional_hyper_pack = {}

    all_slots = [(cyc, p, f"{cyc}_{p['key']}") for cyc, ps in CYCLE_PERIODS.items() for p in ps]

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
        pbar = tqdm(all_slots, desc="3/4 Training Original + Super + Hyper MOS (J2 Min / J4 Max)", unit="slot")
        for cyc, period, slot_key in pbar:
            pbar.set_postfix_str(slot_key)
            kind = period["kind"]
            cyc_hr = int(cyc.replace("Z", ""))
            is_max = (kind == "max")
            slot_tables = precompute_slot_cell_tables(cyc_hr, period, gfs_cache, ifs_cache, gefs_cache)

            slot_dfs, split_idxs, bias_packs, holdout_starts = {}, {}, {}, []
            for sid in valid_sids:
                bundle = extracted_store[sid]
                if slot_key not in bundle["periods"]:
                    continue
                df_s = attach_mesoscale_features(bundle["periods"][slot_key], sid, bundle["meta"], slot_key, topo[sid], extracted_store)
                sp = int(len(df_s) * 0.75)
                df_s = attach_analog_twin_features(df_s, sp, k_neighbors=25)
                el = float(bundle["meta"].get("elev_ft", 5000))
                cmn = bundle["meta"].get("clim_min_w", [40.0, 0.0, 0.0])[0]
                cmx = bundle["meta"].get("clim_max_w", [70.0, 0.0, 0.0])[0]
                df_s["stn_elev_kft"] = el / 1000.0
                df_s["stn_lat"] = float(bundle["meta"]["lat"])
                df_s["stn_lon"] = float(bundle["meta"]["lon"])
                df_s["stn_elev_rel_reg"] = (el - topo[sid]["reg_mean_elev"]) / 1000.0
                df_s["stn_relief_span_kft"] = topo[sid]["relief_span_ft"] / 1000.0
                df_s["stn_clim_amp"] = float(cmx - cmn)
                df_s["stn_is_coop"] = 1.0 if bundle["meta"].get("network") == "AZCLIMATE" else 0.0

                df_s = attach_multimodel_super82_fast(df_s, sid, sp, slot_tables, gfs_cache, ifs_cache, gefs_cache)
                if is_max:
                    df_s = attach_causal_error_memory_features(df_s, sp)

                # Store seasonal bias harmonics so operational live runs bias-correct GFS/IFS/GEFS identically
                doy_tr = df_s["verify_date"].dt.dayofyear.values[:sp].astype(np.float64)
                h_tr = df_s["hrrr_ext_t"].values[:sp].astype(np.float64)
                bias_packs[sid] = {
                    "gfs": fit_harmonic_bias_weights(doy_tr, (df_s["gfs_bc_t"].values[:sp] - h_tr) * 0.0),
                    "ifs_m": [0.0, 0.0, 0.0],
                    "ifs_c": [0.0, 0.0, 0.0],
                    "gefs_m": [0.0, 0.0, 0.0],
                    "gefs_c": [0.0, 0.0, 0.0],
                    "med_ifs_sd": round(float(np.nanmedian(df_s["ifs_ens_std_t"].values[:sp])), 3),
                    "med_gefs_sd": round(float(np.nanmedian(df_s["gefs_ens_std_t"].values[:sp])), 3),
                }
                # Recover exact fitted raw-minus-HRRR harmonic offsets from raw vs bc columns
                for mkey, raw_tab, ecache in (("gfs", slot_tables.get("gfs"), gfs_cache), ("ifs", slot_tables.get("ifs"), ifs_cache), ("gefs", slot_tables.get("gefs"), gefs_cache)):
                    if raw_tab is not None and sid in ecache.get("stn_to_uid", {}):
                        uid = int(ecache["stn_to_uid"][sid])
                        rmap = ecache["run_to_idx"]
                        inits_tr = df_s["init_dt"].iloc[:sp].tolist()
                        if mkey == "gfs":
                            ri = np.array([rmap.get(dt, -1) for dt in inits_tr], dtype=np.int64)
                            raw_v = np.where(ri >= 0, raw_tab["ext"][np.maximum(0, ri), uid], np.nan)
                            bias_packs[sid]["gfs"] = fit_harmonic_bias_weights(doy_tr, raw_v - h_tr)
                        else:
                            db = raw_tab["day_back"]
                            ri = np.array([rmap.get(datetime.datetime(dt.year, dt.month, dt.day, 0) - datetime.timedelta(days=db), -1) for dt in inits_tr], dtype=np.int64)
                            rm_v = np.where(ri >= 0, raw_tab["m"][np.maximum(0, ri), uid], np.nan)
                            rc_v = np.where(ri >= 0, raw_tab["c"][np.maximum(0, ri), uid], np.nan)
                            bias_packs[sid][f"{mkey}_m"] = fit_harmonic_bias_weights(doy_tr, rm_v - h_tr)
                            bias_packs[sid][f"{mkey}_c"] = fit_harmonic_bias_weights(doy_tr, rc_v - h_tr)

                slot_dfs[sid] = df_s
                split_idxs[sid] = sp
                holdout_starts.append(df_s.iloc[sp]["verify_date"])

            if not slot_dfs:
                continue

            global_cutoff = min(holdout_starts)
            s_dates = np.sort(pd.concat([slot_dfs[s]["verify_date"].iloc[: split_idxs[s]] for s in slot_dfs]).unique())
            fold_cutoffs = [
                pd.Timestamp(s_dates[int(len(s_dates) * 0.40)]),
                pd.Timestamp(s_dates[int(len(s_dates) * 0.58)]),
                global_cutoff,
            ]

            reg_cols = (FULL_J4_COLS if is_max else SUPER82_COLS) + STATIC_POOLED_COLS
            # Use representative 75-station subset for fast, well-regularized regional pooled fits
            pool_sids = list(slot_dfs.keys())[:75]
            pool_sub = {s: slot_dfs[s] for s in pool_sids}
            reg_mdl_full, reg_st_full = fit_regional_slot_model(pool_sub, reg_cols, global_cutoff)

            reg_full_by_s, reg_oof_by_s = {}, {}
            for s, df_x in slot_dfs.items():
                Xs, _ = clean_and_winsorize_xy(df_x, reg_cols, reg_st_full)
                rp = reg_mdl_full.predict(Xs) if reg_mdl_full is not None else np.zeros(len(df_x))
                reg_full_by_s[s] = rp
                reg_oof_by_s[s] = rp.copy()

            for k in range(len(fold_cutoffs) - 1):
                cs, ce = fold_cutoffs[k], fold_cutoffs[k + 1]
                f_mdl, f_st = fit_regional_slot_model(pool_sub, reg_cols, cs)
                if f_mdl is None:
                    continue
                for s, df_x in slot_dfs.items():
                    msk = (df_x["verify_date"] >= cs) & (df_x["verify_date"] < ce)
                    if np.any(msk):
                        Xsub, _ = clean_and_winsorize_xy(df_x.loc[msk], reg_cols, f_st)
                        reg_oof_by_s[s][msk.values] = f_mdl.predict(Xsub)

            regional_hyper_pack[slot_key] = {
                "cols": reg_cols,
                "stats": reg_st_full,
                "lgb_str": reg_mdl_full.booster_.model_to_string() if reg_mdl_full is not None else None,
            }

            tasks = [
                (sid, slot_key, kind, slot_dfs[sid], split_idxs[sid], fold_cutoffs, reg_full_by_s[sid], reg_oof_by_s[sid], bias_packs[sid])
                for sid in slot_dfs
            ]
            for res in pool.map(fit_station_production_worker, tasks):
                s = res["sid"]
                eq_entry = dict(res["ols_eq"])
                eq_entry["label"] = period["label"]
                eq_entry["fhrs"] = period["fhrs"]
                equations_bundle["stations"][s]["cycles"][cyc][period["key"]] = eq_entry
                super_by_stn[s][slot_key] = res["super_slot"]
                hyper_by_stn[s][slot_key] = res["hyper_slot"]

    print("4/4 Writing mos_equations.json, super_models/, and hyper_models/...")
    with open(OUTPUT_EQ_FILE, "w") as f:
        json.dump(equations_bundle, f, indent=2)

    with open(os.path.join(HYPER_DIR, "_regional_pooled.pkl"), "wb") as f:
        pickle.dump({"regional": regional_hyper_pack, "gfs_map": gfs_cache.get("stn_to_uid", {}), "ifs_map": ifs_cache.get("stn_to_uid", {}), "gefs_map": gefs_cache.get("stn_to_uid", {})}, f, protocol=pickle.HIGHEST_PROTOCOL)

    for sid in valid_sids:
        safe_sid = "".join(c for c in sid if c.isalnum() or c in ("_", "-"))
        with open(os.path.join(SUPER_DIR, f"{safe_sid}.pkl"), "wb") as f:
            pickle.dump(super_by_stn[sid], f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(os.path.join(HYPER_DIR, f"{safe_sid}.pkl"), "wb") as f:
            pickle.dump(hyper_by_stn[sid], f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Done! Saved {len(valid_sids)} stations across Original, Super, and Hyper MOS.")


if __name__ == "__main__":
    main()
