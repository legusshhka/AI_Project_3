from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

STATION_TO_OBJECT_HINT = {
    "КС-15": 1,
    "КС-16": 2,
    "КС-17": 3,
    "КС-19": 4,
}

STATION_FILES = {
    "КС-15": ("КС-15P_in_out.csv", 2010),
    "КС-16": ("КС-16P_in_out.csv", 6010),
    "КС-17": ("КС-17P_in_out.csv", 7010),
    "КС-19": ("КС-19P_in_out.csv", 9010),
}


@dataclass
class VerificationResult:
    passed: bool
    mapping: dict[str, dict[str, int]]
    details: list[dict]


def _read_semicolon_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1251", "utf-8"):
        try:
            return pd.read_csv(path, sep=";", encoding=enc, dtype=str, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, sep=";", encoding="cp1251", errors="replace", dtype=str, low_memory=False)


def _parse_decimal_series(s: pd.Series) -> pd.Series:
    cleaned = (
        s.astype(str)
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NULL": np.nan, "-": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_timestamp_series(s: pd.Series) -> pd.Series:
    raw = s.astype(str).str.strip()
    dt = pd.to_datetime(raw, format="%d.%m.%Y %H:%M", errors="coerce")
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(raw.loc[mask], errors="coerce", dayfirst=True)
    return dt.dt.floor("h")


def _find_col(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"Не найдены колонки {list(candidates)} в {list(df.columns)}")


def load_plan_fact(path: Path, value_name: str) -> tuple[pd.DataFrame, dict]:
    df = _read_semicolon_csv(path)
    obj_col = _find_col(df, ["Object", "ObjectID", "object_id", "id_object"])
    dt_col = _find_col(df, ["DateTime", "Data", "Date", "Дата", "Timestamp", "DT"])
    fact_col = _find_col(df, ["P_Fact", "Fact", "Value"])

    raw_rows = len(df)
    out = pd.DataFrame(
        {
            "object_id": pd.to_numeric(df[obj_col], errors="coerce").astype("Int64"),
            "ts": _parse_timestamp_series(df[dt_col]),
            value_name: _parse_decimal_series(df[fact_col]),
        }
    )
    out = out.dropna(subset=["object_id", "ts"]).copy()

    grp = out.groupby(["object_id", "ts"], dropna=False)[value_name]
    counts = grp.size()
    dup_keys = int((counts > 1).sum())

    def _resolve_vals(vals: pd.Series) -> float:
        non_na = vals.dropna().unique()
        if len(non_na) == 0:
            return np.nan
        if len(non_na) == 1:
            return float(non_na[0])
        if np.ptp(non_na) > 1e-6:
            return np.nan
        return float(non_na[0])

    n_unique_before = len(counts)
    resolved = grp.apply(_resolve_vals).reset_index(name=value_name)

    def _is_conflict(vals: pd.Series) -> bool:
        non_na = vals.dropna().unique()
        return len(non_na) > 1 and float(np.ptp(non_na)) > 1e-6

    conflict_keys = int(grp.apply(_is_conflict).sum())
    zero_count = int((resolved[value_name] == 0).sum())
    nan_count = int(resolved[value_name].isna().sum())

    stats = {
        "file": str(path),
        "raw_rows": raw_rows,
        "parsed_rows": len(out),
        "unique_keys": n_unique_before,
        "duplicate_keys": dup_keys,
        "conflict_keys_set_to_nan": conflict_keys,
        "zero_values": zero_count,
        "missing_values": nan_count,
    }
    return resolved, stats


def load_station_telemetry(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    frames = []
    stats = {}
    for station, (fname, expected_obj_id) in STATION_FILES.items():
        path = data_dir / fname
        df = _read_semicolon_csv(path)
        dt_col = _find_col(df, ["DateTime", "Data", "Date", "Дата", "Timestamp", "DT"])
        pin_col = _find_col(df, ["P_in", "Pin", "P_in_fact"])
        pout_col = _find_col(df, ["P_out", "Pout", "P_out_fact"])

        if "ObjectID" in df.columns:
            obj_ids = pd.to_numeric(df["ObjectID"], errors="coerce").dropna().unique()
            if len(obj_ids) and int(obj_ids[0]) != expected_obj_id:
                raise ValueError(
                    f"{station}: неожиданный ObjectID {obj_ids}, ожидался {expected_obj_id}"
                )

        sub = pd.DataFrame(
            {
                "station": station,
                "ts": _parse_timestamp_series(df[dt_col]),
                "tel_p_in": _parse_decimal_series(df[pin_col]),
                "tel_p_out": _parse_decimal_series(df[pout_col]),
            }
        ).dropna(subset=["ts"])

        dup_cnt = int(sub.duplicated(subset=["station", "ts"]).sum())
        sub = sub.groupby(["station", "ts"], as_index=False)[["tel_p_in", "tel_p_out"]].mean()
        frames.append(sub)
        stats[station] = {
            "file": str(path),
            "expected_object_id": expected_obj_id,
            "rows": len(sub),
            "duplicate_ts_merged": dup_cnt,
            "ts_min": str(sub["ts"].min()),
            "ts_max": str(sub["ts"].max()),
        }
    return pd.concat(frames, ignore_index=True), stats


def verify_object_mapping(
    p_in_df: pd.DataFrame,
    p_out_df: pd.DataFrame,
    tel_df: pd.DataFrame,
    min_match_ratio: float = 0.90,
    tol: float = 1e-2,
) -> VerificationResult:
    start_ts = pd.Timestamp("2021-01-01 00:00:00")
    end_ts = pd.Timestamp("2022-12-31 23:00:00")

    in_21_22 = p_in_df[(p_in_df["ts"] >= start_ts) & (p_in_df["ts"] <= end_ts)]
    out_21_22 = p_out_df[(p_out_df["ts"] >= start_ts) & (p_out_df["ts"] <= end_ts)]
    tel_21_22 = tel_df[(tel_df["ts"] >= start_ts) & (tel_df["ts"] <= end_ts)]

    objects = sorted(
        set(in_21_22["object_id"].dropna().unique()) | set(out_21_22["object_id"].dropna().unique())
    )
    details: list[dict] = []
    mapping: dict[str, dict[str, int]] = {}
    all_ok = True

    for station, expected_obj in STATION_TO_OBJECT_HINT.items():
        t_sub = tel_21_22[tel_21_22["station"] == station]

        scores_in: dict[int, tuple[int, int, float]] = {}
        scores_out: dict[int, tuple[int, int, float]] = {}

        for obj_id in objects:
            m_in = t_sub.merge(in_21_22[in_21_22["object_id"] == obj_id], on="ts", how="inner")
            valid_in = m_in.dropna(subset=["tel_p_in", "p_in"])
            exact_in = int((np.abs(valid_in["tel_p_in"] - valid_in["p_in"]) <= tol).sum())
            denom_in = int(len(valid_in))
            ratio_in = (exact_in / denom_in) if denom_in else 0.0
            scores_in[int(obj_id)] = (exact_in, denom_in, ratio_in)

            m_out = t_sub.merge(out_21_22[out_21_22["object_id"] == obj_id], on="ts", how="inner")
            valid_out = m_out.dropna(subset=["tel_p_out", "p_out"])
            exact_out = int((np.abs(valid_out["tel_p_out"] - valid_out["p_out"]) <= tol).sum())
            denom_out = int(len(valid_out))
            ratio_out = (exact_out / denom_out) if denom_out else 0.0
            scores_out[int(obj_id)] = (exact_out, denom_out, ratio_out)

        best_in_obj = max(scores_in, key=lambda k: scores_in[k][0]) if scores_in else -1
        best_out_obj = max(scores_out, key=lambda k: scores_out[k][0]) if scores_out else -1

        in_exact, in_denom, in_ratio = scores_in.get(best_in_obj, (0, 0, 0.0))
        out_exact, out_denom, out_ratio = scores_out.get(best_out_obj, (0, 0, 0.0))

        ok = (
            best_in_obj == expected_obj
            and best_out_obj == expected_obj
            and in_ratio >= min_match_ratio
            and out_ratio >= min_match_ratio
        )
        all_ok = all_ok and ok

        mapping[station] = {"object_id": expected_obj}
        details.append(
            {
                "station": station,
                "expected_object_id": expected_obj,
                "best_in_object_id": best_in_obj,
                "in_exact": in_exact,
                "in_common": in_denom,
                "in_ratio": round(in_ratio, 4),
                "best_out_object_id": best_out_obj,
                "out_exact": out_exact,
                "out_common": out_denom,
                "out_ratio": round(out_ratio, 4),
                "passed": ok,
            }
        )

    return VerificationResult(passed=all_ok, mapping=mapping, details=details)


def run_preparation(data_dir: Path, artifacts_dir: Path) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    p_in_df, in_stats = load_plan_fact(data_dir / "Автоплан давление" / "P_in_Plan_Fact.csv", "p_in")
    p_out_df, out_stats = load_plan_fact(data_dir / "Автоплан давление" / "P_out_Plan_Fact.csv", "p_out")
    tel_df, tel_stats = load_station_telemetry(data_dir)

    ver = verify_object_mapping(p_in_df, p_out_df, tel_df)

    report = {
        "p_in": in_stats,
        "p_out": out_stats,
        "telemetry": tel_stats,
        "verification_2021_2022": {
            "passed": ver.passed,
            "mapping": ver.mapping,
            "details": ver.details,
        },
    }
    (artifacts_dir / "data_audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not ver.passed:
        raise RuntimeError(
            "Проверка соответствия Object <-> КС на 2021-2022 не пройдена. "
            "См. artifacts/data_audit_report.json"
        )

    obj_to_station = {v["object_id"]: k for k, v in ver.mapping.items()}
    p_in_mapped = p_in_df[p_in_df["object_id"].isin(obj_to_station)].copy()
    p_out_mapped = p_out_df[p_out_df["object_id"].isin(obj_to_station)].copy()
    p_in_mapped["station"] = p_in_mapped["object_id"].map(obj_to_station)
    p_out_mapped["station"] = p_out_mapped["object_id"].map(obj_to_station)

    panel = (
        p_in_mapped[["station", "ts", "p_in"]]
        .merge(p_out_mapped[["station", "ts", "p_out"]], on=["station", "ts"], how="outer")
        .sort_values(["station", "ts"])
        .reset_index(drop=True)
    )
    panel.to_parquet(artifacts_dir / "pressure_panel.parquet", index=False)
    print("Готово: artifacts/pressure_panel.parquet и artifacts/data_audit_report.json")


if __name__ == "__main__":
    run_preparation(Path("data"), Path("artifacts"))