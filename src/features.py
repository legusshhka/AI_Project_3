from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

STATIONS = ["КС-15", "КС-16", "КС-17", "КС-19"]
STATION_TO_ID = {s: i for i, s in enumerate(STATIONS)}

FEATURE_COLS = [
    "station_id",
    "horizon_h",
    "hour_of_day",
    "day_of_week",
    "day_of_year",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "p_in_last",
    "p_out_last",
    "p_diff_last",
    "p_in_ffill_flag",
    "p_out_ffill_flag",
    "p_in_lag_24",
    "p_out_lag_24",
    "p_diff_lag_24",
    "p_in_lag_168",
    "p_out_lag_168",
    "p_in_delta_24_vs_last",
    "p_out_delta_24_vs_last",
    "p_in_mean_6",
    "p_in_std_6",
    "p_out_mean_6",
    "p_out_std_6",
    "p_in_mean_24",
    "p_in_std_24",
    "p_out_mean_24",
    "p_out_std_24",
    "p_in_valid_ratio_24",
    "p_out_valid_ratio_24",
    "p_in_slope_6",
    "p_out_slope_6",
]


@dataclass
class HistoryCheck:
    station: str
    target_date: pd.Timestamp
    last_obs_ts: pd.Timestamp | None
    stale_hours: float | None
    ok: bool
    reason: str

def _safe_nanmean(values: np.ndarray) -> float:
    mask = np.isfinite(values)
    return float(values[mask].mean()) if np.any(mask) else np.nan


def _safe_nanstd(values: np.ndarray) -> float:
    mask = np.isfinite(values)
    if mask.sum() < 2:
        return 0.0 if mask.sum() == 1 else np.nan
    return float(values[mask].std(ddof=0))

def build_hourly_grid(panel: pd.DataFrame, max_ts: pd.Timestamp | None = None) -> pd.DataFrame:
    df = panel.copy()
    df["ts"] = pd.to_datetime(df["ts"]).dt.floor("h")
    df = df[df["station"].isin(STATIONS)]

    min_ts = df["ts"].min()
    end_ts = df["ts"].max() if max_ts is None else min(df["ts"].max(), max_ts.floor("h"))
    full_idx = pd.date_range(min_ts, end_ts, freq="h")

    parts = []
    for station in STATIONS:
        sub = (
            df[df["station"] == station]
            .groupby("ts", as_index=False)[["p_in", "p_out"]]
            .mean()
            .set_index("ts")
            .reindex(full_idx)
        )
        sub.index.name = "ts"
        sub["station"] = station
        sub["station_id"] = STATION_TO_ID[station]

        pos_in = sub["p_in"].where(sub["p_in"] > 0)
        pos_out = sub["p_out"].where(sub["p_out"] > 0)

        in_ff = pos_in.ffill(limit=2)
        out_ff = pos_out.ffill(limit=2)

        sub["p_in_feat"] = in_ff
        sub["p_out_feat"] = out_ff
        sub["p_in_ffill_flag"] = (pos_in.isna() & in_ff.notna()).astype(np.int8)
        sub["p_out_ffill_flag"] = (pos_out.isna() & out_ff.notna()).astype(np.int8)

        parts.append(sub.reset_index())

    return pd.concat(parts, ignore_index=True).sort_values(["station", "ts"]).reset_index(drop=True)


def check_freshness(
    grid: pd.DataFrame,
    target_date: pd.Timestamp,
    max_stale_hours: int = 3,
) -> list[HistoryCheck]:
    cutoff = target_date.floor("D") - pd.Timedelta(hours=1)
    min_allowed = cutoff - pd.Timedelta(hours=max_stale_hours - 1)
    checks: list[HistoryCheck] = []

    for station in STATIONS:
        sub = grid[(grid["station"] == station) & (grid["ts"] <= cutoff)]

        valid_in = sub[sub["p_in"] > 0]
        valid_out = sub[sub["p_out"] > 0]
        last_in_ts = valid_in["ts"].max() if not valid_in.empty else None
        last_out_ts = valid_out["ts"].max() if not valid_out.empty else None

        if last_in_ts is None or last_out_ts is None:
            checks.append(
                HistoryCheck(
                    station,
                    target_date,
                    None,
                    None,
                    False,
                    f"нет положительных измерений (last_in={last_in_ts}, last_out={last_out_ts})",
                )
            )
            continue

        last_both_ts = min(last_in_ts, last_out_ts)
        stale_h = (cutoff - last_both_ts).total_seconds() / 3600.0

        if last_both_ts < min_allowed:
            checks.append(
                HistoryCheck(
                    station,
                    target_date,
                    last_both_ts,
                    stale_h,
                    False,
                    (
                        f"устаревшие данные к {cutoff} "
                        f"(last_in={last_in_ts}, last_out={last_out_ts}, порог {max_stale_hours} ч)"
                    ),
                )
            )
        else:
            checks.append(HistoryCheck(station, target_date, last_both_ts, stale_h, True, "ok"))

    return checks


def _safe_slope(values: np.ndarray) -> float:
    mask = np.isfinite(values)
    if mask.sum() < 2:
        return 0.0
    x = np.arange(len(values), dtype=np.float64)[mask]
    y = values[mask]
    x_mean = x.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y.mean())) / denom)


def build_forecast_frame_for_date(grid: pd.DataFrame, target_date: pd.Timestamp) -> pd.DataFrame:
    day_start = target_date.floor("D")
    cutoff = day_start - pd.Timedelta(hours=1)
    hours = pd.date_range(day_start, day_start + pd.Timedelta(hours=23), freq="h")

    rows = []
    for station in STATIONS:
        sub = grid[(grid["station"] == station) & (grid["ts"] <= cutoff)].set_index("ts").sort_index()
        in_s = sub["p_in_feat"]
        out_s = sub["p_out_feat"]
        in_raw = sub["p_in"]
        out_raw = sub["p_out"]
        in_flag_s = sub["p_in_ffill_flag"]
        out_flag_s = sub["p_out_ffill_flag"]

        last_in = float(in_s.iloc[-1]) if len(in_s) else np.nan
        last_out = float(out_s.iloc[-1]) if len(out_s) else np.nan
        last_in_flag = int(in_flag_s.iloc[-1]) if len(in_flag_s) else 0
        last_out_flag = int(out_flag_s.iloc[-1]) if len(out_flag_s) else 0

        tail6_in = in_s.tail(6).to_numpy(dtype=np.float64)
        tail6_out = out_s.tail(6).to_numpy(dtype=np.float64)
        tail24_in = in_raw.tail(24).to_numpy(dtype=np.float64)
        tail24_out = out_raw.tail(24).to_numpy(dtype=np.float64)

        mean6_in = _safe_nanmean(tail6_in)
        std6_in = _safe_nanstd(tail6_in)
        mean6_out = _safe_nanmean(tail6_out)
        std6_out = _safe_nanstd(tail6_out)

        mean24_in = float(in_s.tail(24).mean()) if len(in_s) else np.nan
        std24_in = float(in_s.tail(24).std()) if len(in_s) else np.nan
        mean24_out = float(out_s.tail(24).mean()) if len(out_s) else np.nan
        std24_out = float(out_s.tail(24).std()) if len(out_s) else np.nan

        valid_ratio_in_24 = float(np.mean(np.isfinite(tail24_in) & (tail24_in > 0))) if len(tail24_in) else 0.0
        valid_ratio_out_24 = float(np.mean(np.isfinite(tail24_out) & (tail24_out > 0))) if len(tail24_out) else 0.0

        slope6_in = _safe_slope(tail6_in)
        slope6_out = _safe_slope(tail6_out)

        actual_sub = grid[(grid["station"] == station) & (grid["ts"].isin(hours))].set_index("ts")

        for h_idx, ts_target in enumerate(hours, start=1):
            ts_lag_24 = ts_target - pd.Timedelta(hours=24)
            ts_lag_168 = ts_target - pd.Timedelta(hours=168)

            in_lag_24 = float(in_s.get(ts_lag_24, np.nan))
            out_lag_24 = float(out_s.get(ts_lag_24, np.nan))
            in_lag_168 = float(in_s.get(ts_lag_168, np.nan))
            out_lag_168 = float(out_s.get(ts_lag_168, np.nan))

            act_in = float(actual_sub["p_in"].get(ts_target, np.nan)) if ts_target in actual_sub.index else np.nan
            act_out = float(actual_sub["p_out"].get(ts_target, np.nan)) if ts_target in actual_sub.index else np.nan

            hour_angle = 2.0 * np.pi * ts_target.hour / 24.0
            dow_angle = 2.0 * np.pi * ts_target.dayofweek / 7.0

            rows.append(
                {
                    "station": station,
                    "station_id": STATION_TO_ID[station],
                    "issue_ts": cutoff,
                    "target_ts": ts_target,
                    "target_date": day_start.strftime("%Y-%m-%d"),
                    "horizon_h": h_idx,
                    "hour_of_day": ts_target.hour,
                    "day_of_week": ts_target.dayofweek,
                    "day_of_year": ts_target.dayofyear,
                    "month": ts_target.month,
                    "is_weekend": int(ts_target.dayofweek >= 5),
                    "hour_sin": float(np.sin(hour_angle)),
                    "hour_cos": float(np.cos(hour_angle)),
                    "dow_sin": float(np.sin(dow_angle)),
                    "dow_cos": float(np.cos(dow_angle)),
                    "p_in_last": last_in,
                    "p_out_last": last_out,
                    "p_diff_last": (last_out - last_in) if (np.isfinite(last_in) and np.isfinite(last_out)) else np.nan,
                    "p_in_ffill_flag": last_in_flag,
                    "p_out_ffill_flag": last_out_flag,
                    "p_in_lag_24": in_lag_24,
                    "p_out_lag_24": out_lag_24,
                    "p_diff_lag_24": (out_lag_24 - in_lag_24) if (np.isfinite(in_lag_24) and np.isfinite(out_lag_24)) else np.nan,
                    "p_in_lag_168": in_lag_168,
                    "p_out_lag_168": out_lag_168,
                    "p_in_delta_24_vs_last": (in_lag_24 - last_in) if (np.isfinite(in_lag_24) and np.isfinite(last_in)) else np.nan,
                    "p_out_delta_24_vs_last": (out_lag_24 - last_out) if (np.isfinite(out_lag_24) and np.isfinite(last_out)) else np.nan,
                    "p_in_mean_6": mean6_in,
                    "p_in_std_6": std6_in,
                    "p_out_mean_6": mean6_out,
                    "p_out_std_6": std6_out,
                    "p_in_mean_24": mean24_in,
                    "p_in_std_24": std24_in,
                    "p_out_mean_24": mean24_out,
                    "p_out_std_24": std24_out,
                    "p_in_valid_ratio_24": valid_ratio_in_24,
                    "p_out_valid_ratio_24": valid_ratio_out_24,
                    "p_in_slope_6": slope6_in,
                    "p_out_slope_6": slope6_out,
                    "baseline_prev_day_in": in_lag_24,
                    "baseline_prev_day_out": out_lag_24,
                    "actual_p_in": act_in,
                    "actual_p_out": act_out,
                }
            )
    return pd.DataFrame(rows)


def build_dataset_for_range(grid: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    dates = pd.date_range(start_date, end_date, freq="D")
    frames = [build_forecast_frame_for_date(grid, d) for d in dates]
    return pd.concat(frames, ignore_index=True)