from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import FEATURE_COLS, STATIONS, build_dataset_for_range, build_hourly_grid

TRAIN_START = "2021-01-08"
TRAIN_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2023-11-30"

MODEL_VERSION = "lgbm_pressure_residual_v2"

LGBM_PARAMS = {
    "objective": "regression_l1",
    "metric": "mae",
    "learning_rate": 0.02,
    "num_leaves": 63,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = np.isfinite(y_true) & (y_true > 0) & np.isfinite(y_pred)
    if not np.any(mask):
        return {"n": 0, "mae": None, "mape": None}
    err = np.abs(y_pred[mask] - y_true[mask])
    return {
        "n": int(mask.sum()),
        "mae": round(float(err.mean()), 4),
        "mape": round(float((100.0 * err / y_true[mask]).mean()), 4),
    }


def _compute_q90_table(val_df: pd.DataFrame, pred_col: str, target_col: str) -> dict[str, dict[str, float]]:
    valid = val_df.dropna(subset=[target_col, pred_col]).copy()
    valid = valid[valid[target_col] > 0]
    valid["abs_err"] = np.abs(valid[pred_col] - valid[target_col])

    table: dict[str, dict[str, float]] = {}
    for station in STATIONS:
        s_sub = valid[valid["station"] == station]
        table[station] = {}
        for h in range(1, 25):
            h_errs = s_sub.loc[s_sub["horizon_h"] == h, "abs_err"].to_numpy()
            table[station][str(h)] = 0.0 if len(h_errs) == 0 else round(float(np.quantile(h_errs, 0.90)), 4)
    return table


def _anchor_series(df: pd.DataFrame, lag_col: str, last_col: str) -> np.ndarray:
    anchor = df[lag_col].to_numpy(dtype=np.float64).copy()
    fallback = df[last_col].to_numpy(dtype=np.float64)
    missing = ~np.isfinite(anchor) | (anchor <= 0)
    anchor[missing] = fallback[missing]
    return anchor


def train_and_save(artifacts_dir: Path = Path("artifacts")) -> None:
    t0 = time.perf_counter()
    panel_path = artifacts_dir / "pressure_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(f"Не найден {panel_path}. Сначала запусти: python -m src.data_loader")

    panel = pd.read_parquet(panel_path)
    grid = build_hourly_grid(panel)

    print(f"Формирование признаков: train ({TRAIN_START}..{TRAIN_END}), val ({VAL_START}..{VAL_END})...")
    train_df = build_dataset_for_range(grid, TRAIN_START, TRAIN_END)
    val_df = build_dataset_for_range(grid, VAL_START, VAL_END)

    metadata = {
        "model_version": MODEL_VERSION,
        "target_mode": "residual_over_anchor",
        "created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "lightgbm_version": lgb.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "train_period": [TRAIN_START, TRAIN_END],
        "val_period": [VAL_START, VAL_END],
        "feature_cols": FEATURE_COLS,
        "lgbm_params": LGBM_PARAMS,
        "targets": {},
    }

    q90_intervals: dict[str, dict[str, dict[str, float]]] = {}

    specs = [
        ("p_in", "actual_p_in", "p_in_lag_24", "p_in_last", "baseline_prev_day_in"),
        ("p_out", "actual_p_out", "p_out_lag_24", "p_out_last", "baseline_prev_day_out"),
    ]

    for target_name, target_col, lag_col, last_col, base_col in specs:
        tr_valid = train_df.dropna(subset=[target_col]).copy()
        tr_valid = tr_valid[tr_valid[target_col] > 0]
        va_valid = val_df.dropna(subset=[target_col]).copy()
        va_valid = va_valid[va_valid[target_col] > 0]

        tr_anchor = _anchor_series(tr_valid, lag_col, last_col)
        va_anchor = _anchor_series(va_valid, lag_col, last_col)

        tr_mask = np.isfinite(tr_anchor)
        va_mask = np.isfinite(va_anchor)

        tr_valid = tr_valid.loc[tr_mask].copy()
        va_valid = va_valid.loc[va_mask].copy()
        tr_anchor = tr_anchor[tr_mask]
        va_anchor = va_anchor[va_mask]

        X_train = tr_valid[FEATURE_COLS]
        y_train_res = tr_valid[target_col].to_numpy(dtype=np.float64) - tr_anchor
        X_val = va_valid[FEATURE_COLS]
        y_val_res = va_valid[target_col].to_numpy(dtype=np.float64) - va_anchor

        dtrain = lgb.Dataset(X_train, label=y_train_res, categorical_feature=["station_id"])
        dval = lgb.Dataset(X_val, label=y_val_res, reference=dtrain, categorical_feature=["station_id"])

        print(f"Обучение residual-модели для {target_name} (train={len(tr_valid)}, val={len(va_valid)})...")
        model_t0 = time.perf_counter()
        booster = lgb.train(
            LGBM_PARAMS,
            dtrain,
            num_boost_round=3000,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=150, verbose=False),
                lgb.log_evaluation(period=300),
            ],
        )
        fit_sec = round(time.perf_counter() - model_t0, 2)

        model_path = artifacts_dir / f"lgbm_{target_name}.txt"
        booster.save_model(str(model_path))

        pred_train = tr_anchor + booster.predict(X_train, num_iteration=booster.best_iteration)
        pred_val = va_anchor + booster.predict(X_val, num_iteration=booster.best_iteration)

        y_train_abs = tr_valid[target_col].to_numpy(dtype=np.float64)
        y_val_abs = va_valid[target_col].to_numpy(dtype=np.float64)

        va_scored = va_valid[["station", "horizon_h", target_col]].copy()
        va_scored["pred"] = pred_val
        q90_intervals[target_name] = _compute_q90_table(va_scored, "pred", target_col)

        metadata["targets"][target_name] = {
            "model_file": str(model_path),
            "best_iteration": int(booster.best_iteration),
            "fit_seconds": fit_sec,
            "train_rows": int(len(tr_valid)),
            "val_rows": int(len(va_valid)),
            "train_metrics": _compute_metrics(y_train_abs, pred_train),
            "val_metrics": _compute_metrics(y_val_abs, pred_val),
            "val_baseline_metrics": _compute_metrics(y_val_abs, va_valid[base_col].to_numpy(dtype=np.float64)),
        }

    (artifacts_dir / "q90_intervals.json").write_text(
        json.dumps(q90_intervals, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata["total_seconds"] = round(time.perf_counter() - t0, 2)
    (artifacts_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Готово!")
    print(json.dumps(metadata["targets"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    train_and_save()