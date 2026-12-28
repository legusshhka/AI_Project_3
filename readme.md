# Проект 3: Прогнозирование давления на КС (MVP)

Локальный MVP для 24-часового прогнозирования `P_in` и `P_out` по станциям **КС-15, КС-16, КС-17, КС-19** с контролем свежести истории, проверками анти-утечки, коридорами `q90` и веб-интерфейсом на Gradio.

## Подготовка окружения

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

```

Если `requirements.txt` нет, минимальный набор: `pandas`, `numpy`, `pyarrow`, `lightgbm`, `gradio`, `matplotlib`.

## Обучение и оценка модели

1. Сборка панели из исходных CSV (`artifacts/pressure_panel.parquet`):

```powershell
python -m src.data_loader

```

2. Обучение моделей `v2` (`artifacts/lgbm_p_in.txt`, `artifacts/lgbm_p_out.txt`, `model_metadata.json`, `q90_intervals.json`):

```powershell
python -m src.train

```

3. Проверка метрик, обрезки архива и блокировки устаревшей истории (`artifacts/eval_report.json`):

```powershell
python -m src.evaluate

```

## Запуск приложения (Gradio UI)

```powershell
python -m ui.app

```

Откройте `[http://127.0.0.1:7860](http://127.0.0.1:7860)`, выберите дату (`YYYY-MM-DD`, например `2023-11-13`) и станцию.

## Основные файлы

- `src/data_loader.py` — загрузка телеметрии и планово-фактических таблиц, сборка панели.
- `src/features.py` — признаки на горизонт 1–24 ч из истории до `00:00` суток `D`, проверка свежести (≤ 3 ч).
- `src/train.py` — обучение LightGBM (residual относительно `lag_24` с fallback на `p_last`).
- `src/predict.py` — инференс, блокировка при устаревшей истории, расчёт `q90`.
- `src/evaluate.py` — оценка и тесты анти-утечки.
- `ui/app.py` — локальный веб-интерфейс и экспорт CSV (`utf-8-sig`).

## Статус MVP

- Валидация (`2023-01-01..2023-11-30`): `p_in` MAPE **8.1835%** (MAE `3.3219`), `p_out` MAPE **5.2503%** (MAE `2.3575`).
- Декабрь 2023: **1 152 / 2 976** строк, превышений суточного MAPE ≤ 5% — **54 / 96**.
- Анти-утечка и блокировка `КС-15`: **PASS** (`max_abs_diff = 0.0`, `status = blocked`).
- Формальные пороги ТЗ по качеству и полноте теста не достигнуты; подробности в отчёте об обучении модели.
