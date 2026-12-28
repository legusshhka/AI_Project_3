from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import STATIONS
from src.predict import load_bundle, predict_for_date


def _series_metrics(actual: pd.Series, pred: pd.Series) -> dict:
    a = actual.to_numpy(dtype=np.float64)
    p = pred.to_numpy(dtype=np.float64)

    missing_or_zero = int((~np.isfinite(a) | (a <= 0)).sum())
    valid = np.isfinite(a) & (a > 0) & np.isfinite(p)

    if not np.any(valid):
        return {
            "valid_hours": 0,
            "missing_or_zero_hours": missing_or_zero,
            "mae": None,
            "mape": None,
        }

    abs_err = np.abs(p[valid] - a[valid])
    rel_err = 100.0 * abs_err / a[valid]
    return {
        "valid_hours": int(valid.sum()),
        "missing_or_zero_hours": missing_or_zero,
        "mae": round(float(abs_err.mean()), 4),
        "mape": round(float(rel_err.mean()), 4),
    }


def run_evaluation(artifacts_dir: Path = Path("artifacts")) -> None:
    panel = pd.read_parquet(artifacts_dir / "pressure_panel.parquet")
    bundle = load_bundle(artifacts_dir)

    dates = pd.date_range("2023-12-01", "2023-12-31", freq="D")
    all_rows = []
    blocked_dates = []

    for d in dates:
        d_str = d.strftime("%Y-%m-%d")
        res = predict_for_date(panel, bundle, d_str)
        if res["status"] == "blocked":
            blocked_dates.append({"date": d_str, "warnings": res["warnings"]})
            continue
        df = res["forecast_df"].copy()
        df["target_date"] = d_str
        all_rows.append(df)

    test_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    total_forecasts = len(test_df) * 2

    # 1. Проверка обрезки архива по 2023-11-30 23:00
    test_date = "2023-11-13"

    # 1. Проверка обрезки архива по 2023-11-12 23:00
    full_res = predict_for_date(panel, bundle, test_date)
    trunc_panel = panel[panel["ts"] <= pd.Timestamp("2023-11-12 23:00:00")].copy()
    trunc_res = predict_for_date(trunc_panel, bundle, test_date)

    if full_res["status"] == "blocked" or trunc_res["status"] == "blocked":
        leakage_check = {
            "passed_le_0_001": False,
            "reason": "blocked_during_truncation_check",
            "test_date": test_date,
            "full_status": full_res["status"],
            "full_warnings": full_res["warnings"],
            "trunc_status": trunc_res["status"],
            "trunc_warnings": trunc_res["warnings"],
        }
    else:
        merged_chk = (
            full_res["forecast_df"]
            .sort_values(["station", "horizon_h"])
            .merge(
                trunc_res["forecast_df"].sort_values(["station", "horizon_h"]),
                on=["station", "horizon_h"],
                suffixes=("_full", "_trunc"),
            )
        )
        max_diff_in = float(np.max(np.abs(merged_chk["pred_p_in_full"] - merged_chk["pred_p_in_trunc"])))
        max_diff_out = float(np.max(np.abs(merged_chk["pred_p_out_full"] - merged_chk["pred_p_out_trunc"])))
        leakage_check = {
            "test_date": test_date,
            "max_abs_diff_p_in": round(max_diff_in, 6),
            "max_abs_diff_p_out": round(max_diff_out, 6),
            "passed_le_0_001": max_diff_in <= 0.001 and max_diff_out <= 0.001,
        }

    # 2. Проверка блокировки именно КС-15 при затирании её последних 3 часов
    stale_panel = panel.copy()
    cutoff_15 = pd.Timestamp("2023-11-12 20:00:00")
    mask_stale_15 = (stale_panel["station"] == "КС-15") & (stale_panel["ts"] > cutoff_15)
    stale_panel.loc[mask_stale_15, ["p_in", "p_out"]] = np.nan
    stale_res = predict_for_date(stale_panel, bundle, test_date)
    ks15_flagged = any("КС-15" in w for w in stale_res["warnings"])
    stale_check = {
        "test_date": test_date,
        "status": stale_res["status"],
        "warnings": stale_res["warnings"],
        "ks15_flagged": ks15_flagged,
        "passed": stale_res["status"] == "blocked" and ks15_flagged,
    }

    # 3. Метрики по 248 суткам и 8 рядам за месяц
    daily_records = []
    exceedances_daily = []
    monthly_metrics = {}

    for station in STATIONS:
        for metric_name, pred_col, act_col, base_col, low_col, high_col in [
            ("p_in", "pred_p_in", "actual_p_in", "baseline_prev_day_in", "p_in_lower", "p_in_upper"),
            ("p_out", "pred_p_out", "actual_p_out", "baseline_prev_day_out", "p_out_lower", "p_out_upper"),
        ]:
            s_df = test_df[test_df["station"] == station]
            m_stats = _series_metrics(s_df[act_col], s_df[pred_col])
            b_stats = _series_metrics(s_df[act_col], s_df[base_col])

            valid_mask = s_df[act_col].notna() & (s_df[act_col] > 0)
            cov_rows = s_df[valid_mask]
            in_interval = (cov_rows[act_col] >= cov_rows[low_col]) & (cov_rows[act_col] <= cov_rows[high_col])
            coverage_rate = round(float(in_interval.mean()), 4) if len(cov_rows) else None

            monthly_metrics[f"{station}_{metric_name}"] = {
                "model": m_stats,
                "baseline_prev_day": b_stats,
                "interval_coverage_q90": coverage_rate,
                "passed_le_3pct": (m_stats["mape"] is not None and m_stats["mape"] <= 3.0 and m_stats["valid_hours"] >= int(0.98 * 744)),
            }

            for d_str, d_sub in s_df.groupby("target_date"):
                d_stats = _series_metrics(d_sub[act_col], d_sub[pred_col])
                d_base = _series_metrics(d_sub[act_col], d_sub[base_col])
                passed = (
                    d_stats["mape"] is not None
                    and d_stats["mape"] <= 5.0
                    and d_stats["valid_hours"] >= 22
                )
                rec = {
                    "date": d_str,
                    "station": station,
                    "series": metric_name,
                    "model_mape": d_stats["mape"],
                    "model_mae": d_stats["mae"],
                    "baseline_mape": d_base["mape"],
                    "valid_hours": d_stats["valid_hours"],
                    "missing_or_zero_hours": d_stats["missing_or_zero_hours"],
                    "passed_le_5pct": passed,
                }
                daily_records.append(rec)
                if not passed:
                    exceedances_daily.append(rec)

    report = {
        "period": "2023-12-01..2023-12-31",
        "forecast_rows": int(len(test_df)),
        "total_pressure_forecasts": int(total_forecasts),
        "blocked_dates": blocked_dates,
        "leakage_truncation_check": leakage_check,
        "stale_history_block_check": stale_check,
        "monthly_metrics": monthly_metrics,
        "daily_count": len(daily_records),
        "daily_exceedances_count": len(exceedances_daily),
        "daily_exceedances": exceedances_daily[:30],
    }

    (artifacts_dir / "eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово: {artifacts_dir / 'eval_report.json'}")
    print(f"Строк прогноза: {len(test_df)} (ожидалось 2976), значений: {total_forecasts} (ожидалось 5952)")
    print(f"Превышений суточного порога <=5%: {len(exceedances_daily)} из {len(daily_records)}")
    print(f"Тест обрезки (<=0.001): {report['leakage_truncation_check']}")
    print(f"Тест блокировки КС-15: {report['stale_history_block_check']}")


if __name__ == "__main__":
    run_evaluation()