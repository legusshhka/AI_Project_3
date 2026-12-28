from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import (
    FEATURE_COLS,
    STATIONS,
    build_forecast_frame_for_date,
    build_hourly_grid,
    check_freshness,
)


@dataclass
class ForecastBundle:
    model_version: str
    model_in: lgb.Booster
    model_out: lgb.Booster
    q90: dict
    metadata: dict


def load_bundle(artifacts_dir: Path = Path("artifacts")) -> ForecastBundle:
    meta_path = artifacts_dir / "model_metadata.json"
    q90_path = artifacts_dir / "q90_intervals.json"
    in_path = artifacts_dir / "lgbm_p_in.txt"
    out_path = artifacts_dir / "lgbm_p_out.txt"

    for p in (meta_path, q90_path, in_path, out_path):
        if not p.exists():
            raise FileNotFoundError(f"Отсутствует артефакт: {p}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    q90 = json.loads(q90_path.read_text(encoding="utf-8"))
    model_in = lgb.Booster(model_file=str(in_path))
    model_out = lgb.Booster(model_file=str(out_path))

    return ForecastBundle(
        model_version=metadata.get("model_version", "lgbm_pressure_v1"),
        model_in=model_in,
        model_out=model_out,
        q90=q90,
        metadata=metadata,
    )


def _build_anchor(feat_df: pd.DataFrame, lag_col: str, last_col: str) -> np.ndarray:
    anchor = feat_df[lag_col].to_numpy(dtype=np.float64).copy()
    last_vals = feat_df[last_col].to_numpy(dtype=np.float64)
    missing = ~np.isfinite(anchor) | (anchor <= 0)
    anchor[missing] = last_vals[missing]
    return anchor


def predict_for_date(
    panel: pd.DataFrame,
    bundle: ForecastBundle,
    target_date_str: str,
    max_ts: pd.Timestamp | None = None,
    allow_partial_export: bool = False,
) -> dict:
    target_date = pd.Timestamp(target_date_str).floor("D")
    issue_ts = target_date - pd.Timedelta(hours=1)

    grid = build_hourly_grid(panel, max_ts=max_ts)
    checks = check_freshness(grid, target_date, max_stale_hours=3)
    failed_stations = [c for c in checks if not c.ok]
    warnings = [f"{c.station}: {c.reason}" for c in failed_stations]

    if failed_stations and not allow_partial_export:
        return {
            "status": "blocked",
            "target_date": target_date.strftime("%Y-%m-%d"),
            "issue_ts": str(issue_ts),
            "model_version": bundle.model_version,
            "warnings": warnings,
            "checks": [c.__dict__ for c in checks],
            "forecast_df": pd.DataFrame(),
        }

    feat_df = build_forecast_frame_for_date(grid, target_date)
    X = feat_df[FEATURE_COLS]

    iter_in = bundle.model_in.best_iteration or bundle.model_in.current_iteration()
    iter_out = bundle.model_out.best_iteration or bundle.model_out.current_iteration()

    target_mode = bundle.metadata.get("target_mode", "direct")
    raw_in = bundle.model_in.predict(X, num_iteration=iter_in)
    raw_out = bundle.model_out.predict(X, num_iteration=iter_out)

    if target_mode == "residual_over_anchor":
        anchor_in = _build_anchor(feat_df, "p_in_lag_24", "p_in_last")
        anchor_out = _build_anchor(feat_df, "p_out_lag_24", "p_out_last")
        pred_in = np.round(anchor_in + raw_in, 4)
        pred_out = np.round(anchor_out + raw_out, 4)
    else:
        pred_in = np.round(raw_in, 4)
        pred_out = np.round(raw_out, 4)

    q90_in = np.array(
        [bundle.q90["p_in"][st][str(int(h))] for st, h in zip(feat_df["station"], feat_df["horizon_h"])],
        dtype=np.float64,
    )
    q90_out = np.array(
        [bundle.q90["p_out"][st][str(int(h))] for st, h in zip(feat_df["station"], feat_df["horizon_h"])],
        dtype=np.float64,
    )

    ok_stations = {c.station for c in checks if c.ok}
    status_map = {c.station: ("ok" if c.ok else "stale_history") for c in checks}

    out_df = pd.DataFrame(
        {
            "station": feat_df["station"],
            "issue_ts": issue_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "target_ts": feat_df["target_ts"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "horizon_h": feat_df["horizon_h"],
            "pred_p_in": pred_in,
            "p_in_lower": np.round(pred_in - q90_in, 4),
            "p_in_upper": np.round(pred_in + q90_in, 4),
            "pred_p_out": pred_out,
            "p_out_lower": np.round(pred_out - q90_out, 4),
            "p_out_upper": np.round(pred_out + q90_out, 4),
            "data_status": feat_df["station"].map(status_map),
            "actual_p_in": feat_df["actual_p_in"],
            "actual_p_out": feat_df["actual_p_out"],
            "baseline_prev_day_in": feat_df["baseline_prev_day_in"],
            "baseline_prev_day_out": feat_df["baseline_prev_day_out"],
        }
    )

    if failed_stations:
        out_df = out_df[out_df["station"].isin(ok_stations)].reset_index(drop=True)

    return {
        "status": "warning" if failed_stations else "ok",
        "target_date": target_date.strftime("%Y-%m-%d"),
        "issue_ts": str(issue_ts),
        "model_version": bundle.model_version,
        "warnings": warnings,
        "checks": [c.__dict__ for c in checks],
        "forecast_df": out_df,
    }