from __future__ import annotations

import json
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from src.features import STATIONS
from src.predict import load_bundle, predict_for_date

ARTIFACTS_DIR = Path("artifacts")
PANEL_PATH = ARTIFACTS_DIR / "pressure_panel.parquet"
EVAL_PATH = ARTIFACTS_DIR / "eval_report.json"

PANEL = (
    pd.read_parquet(PANEL_PATH)
    if PANEL_PATH.exists()
    else pd.DataFrame(columns=["station", "ts", "p_in", "p_out"])
)
BUNDLE = load_bundle(ARTIFACTS_DIR)


def _load_eval_summary() -> str:
    if not EVAL_PATH.exists():
        return "Отчёт оценки ещё не сформирован (`artifacts/eval_report.json` не найден)."
    rep = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    trunc = rep.get("leakage_truncation_check", {})
    stale = rep.get("stale_history_block_check", {})
    return (
        f"Период: {rep.get('period')} | Строк: {rep.get('forecast_rows')}/2976 "
        f"| Превышений >5%: {rep.get('daily_exceedances_count')}/{rep.get('daily_count')}\n"
        f"Тест обрезки: {trunc.get('passed_le_0_001')} "
        f"(diff_in={trunc.get('max_abs_diff_p_in')}, diff_out={trunc.get('max_abs_diff_p_out')})\n"
        f"Блокировка КС-15: {stale.get('passed')} (status={stale.get('status')})"
    )


def _make_plot(df: pd.DataFrame, station: str, target_date: str):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    sub = df[df["station"] == station].sort_values("horizon_h") if not df.empty else pd.DataFrame()

    specs = [
        (axes[0], f"{station} — P_in ({target_date})", "pred_p_in", "p_in_lower", "p_in_upper", "actual_p_in"),
        (axes[1], f"{station} — P_out ({target_date})", "pred_p_out", "p_out_lower", "p_out_upper", "actual_p_out"),
    ]
    for ax, title, pred_col, lo_col, hi_col, act_col in specs:
        if sub.empty:
            ax.set_title(f"{title}: нет данных")
            ax.set_ylabel("МПа")
            ax.grid(True, alpha=0.3)
            continue
        x = sub["horizon_h"]
        ax.plot(x, sub[pred_col], label="Прогноз (v2 residual)", linewidth=2)
        ax.fill_between(x, sub[lo_col], sub[hi_col], alpha=0.2, label="Коридор q90")
        if act_col in sub.columns and sub[act_col].notna().any():
            ax.plot(x, sub[act_col], linestyle="--", marker="o", markersize=3, label="Факт")
        ax.set_ylabel("МПа")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[-1].set_xlabel("Горизонт прогноза, ч")
    fig.tight_layout()
    return fig


def run_ui_forecast(target_date: str, station: str, allow_partial: bool):
    if PANEL.empty:
        return "Статус: ERROR — не найден artifacts/pressure_panel.parquet", None, pd.DataFrame(), None

    res = predict_for_date(
        PANEL,
        BUNDLE,
        target_date_str=target_date.strip(),
        allow_partial_export=allow_partial,
    )
    status_line = (
        f"Статус: {res['status'].upper()} | Версия: {res['model_version']} "
        f"| Выпуск: {res['issue_ts']}"
    )
    if res["warnings"]:
        status_line += "\nПредупреждения:\n- " + "\n- ".join(res["warnings"])

    df = res["forecast_df"]
    if df.empty:
        fig = _make_plot(pd.DataFrame(), station, target_date)
        return status_line, fig, pd.DataFrame(), None

    fig = _make_plot(df, station, target_date)
    view_df = df[df["station"] == station].copy() if station in STATIONS else df.copy()

    tmp_dir = Path(tempfile.mkdtemp(prefix="pressure_ui_"))
    csv_path = tmp_dir / f"forecast_{target_date}_{station}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return status_line, fig, view_df, str(csv_path)


with gr.Blocks(title="MVP — Прогноз давления КС") as demo:
    gr.Markdown("## MVP: Прогноз входного и выходного давления КС (горизонт 24 ч)")
    gr.Markdown(f"```text\n{_load_eval_summary()}\n```")

    with gr.Row():
        date_in = gr.Textbox(label="Дата прогноза (YYYY-MM-DD)", value="2023-11-13")
        station_in = gr.Dropdown(choices=STATIONS, value="КС-15", label="Станция")
        partial_in = gr.Checkbox(label="Разрешить частичный экспорт при устаревшей КС", value=False)
        btn = gr.Button("Рассчитать прогноз", variant="primary")

    status_out = gr.Textbox(label="Статус и проверки свежести", lines=5, interactive=False)
    plot_out = gr.Plot(label="График прогноза и коридора q90")
    table_out = gr.Dataframe(label="Таблица прогноза", interactive=False)
    file_out = gr.File(label="Скачать CSV (UTF-8 BOM)")

    btn.click(
        fn=run_ui_forecast,
        inputs=[date_in, station_in, partial_in],
        outputs=[status_out, plot_out, table_out, file_out],
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)