"""Локальное демо скоринга: данные, настройки, модели, карточка и агент."""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import ask
from card import human_reason, ping, score_and_explain, shap_figure
from model_server import install_exit_hook, model_status, start_model, stop_model
from pipeline import (
    DEFAULT_EXCLUDED,
    FEATURE_LABELS,
    LOCKED_OUT,
    TOGGLE_FEATURES,
    candidate_catalog,
    read_three,
    train_models,
    vacancy_catalog,
)

DATA_DIR = ROOT / "tasks" / "dataset"
RUNS_DIR = ROOT / "demo" / "runs"
HISTORY_LIMIT = 3
DEFAULT_LLM = {
    "base_url": "http://127.0.0.1:11434/v1",
    "api_key": "ollama",
    "model": "qwen2.5:3b",
}


def _init():
    """Заполнить session_state значениями по умолчанию.

    Признаки из LOCKED_OUT один раз добавляются в исключённые,
    чтобы по умолчанию они были выключены.
    """
    st.session_state.setdefault("tables", None)
    st.session_state.setdefault("run", None)
    st.session_state.setdefault("run_key", None)
    st.session_state.setdefault("question", "")
    st.session_state.setdefault("excluded", list(DEFAULT_EXCLUDED))
    st.session_state.setdefault("open_runs", [])
    st.session_state.setdefault("loaded_file", None)
    if not st.session_state.get("locked_seeded"):
        current = list(st.session_state.excluded)
        for name in LOCKED_OUT:
            if name not in current:
                current.append(name)
        st.session_state.excluded = current
        st.session_state.locked_seeded = True


def _settings():
    """Собрать настройки прогона с экрана.

    Returns:
        Словарь seed, долей и исключённых признаков.
    """
    return {
        "seed": int(st.session_state.seed),
        "train_share": st.session_state.train_share / 100,
        "val_share": st.session_state.val_share / 100,
        "test_share": st.session_state.test_share / 100,
        "excluded": list(st.session_state.excluded),
    }


def _run_key(tables, settings):
    """Ключ, по которому видно, что обучение устарело.

    Args:
        tables: Загруженные таблицы.
        settings: Текущие настройки.

    Returns:
        Кортеж из размеров файлов, первого id заявки и настроек.
    """
    apps = tables["applications"]
    first = "" if apps.empty else str(apps["application_id"].iloc[0])
    return (
        len(tables["candidates"]),
        len(tables["vacancies"]),
        len(apps),
        first,
        settings["seed"],
        round(settings["train_share"], 4),
        round(settings["val_share"], 4),
        round(settings["test_share"], 4),
        tuple(sorted(settings["excluded"])),
    )


def _load(candidates, vacancies, applications):
    """Проверить три файла и положить их в сессию.

    Args:
        candidates: Файл или путь соискателей.
        vacancies: Файл или путь вакансий.
        applications: Файл или путь заявок.
    """
    cand, vac, app = read_three(candidates, vacancies, applications)
    st.session_state.tables = {
        "candidates": cand,
        "vacancies": vac,
        "applications": app,
        "candidate_view": candidate_catalog(cand),
        "vacancy_view": vacancy_catalog(vac),
    }
    st.session_state.run = None
    st.session_state.run_key = None


def _filter_people(view, id_query, specialization, level, salary_min, salary_max, id_column):
    """Оставить строки каталога по фильтрам.

    Args:
        view: Каталог соискателей или вакансий.
        id_query: Часть id.
        specialization: Специализация или «все».
        level: Уровень или «все».
        salary_min: Нижняя граница в тысячах рублей. 0 значит без фильтра.
        salary_max: Верхняя граница в тысячах рублей. 0 значит без фильтра.
        id_column: Имя колонки id.

    Returns:
        Отфильтрованная таблица.
    """
    out = view
    if id_query.strip():
        out = out[out[id_column].astype(str).str.contains(id_query.strip(), case=False, na=False)]
    if specialization != "все":
        out = out[out["specialization"].fillna("").astype(str) == specialization]
    if level != "все":
        out = out[out["level"].fillna("").astype(str) == level]
    low = None if salary_min == 0 else salary_min
    high = None if salary_max == 0 else salary_max
    if id_column == "candidate_id":
        salary = out["salary_thousand"]
        if low is not None:
            out = out[salary >= low]
            salary = out["salary_thousand"]
        if high is not None:
            out = out[salary <= high]
    else:
        band_low = out["salary_from"]
        band_high = out["salary_to"]
        if low is not None:
            out = out[band_high.isna() | (band_high >= low)]
            band_low = out["salary_from"]
            band_high = out["salary_to"]
        if high is not None:
            out = out[band_low.isna() | (band_low <= high)]
    return out


def _paint_match(table):
    """Подсветить колонку совпало.

    Args:
        table: Таблица сопоставления.

    Returns:
        Styler с зелёным «да» и красным «нет».
    """
    def paint(value):
        if value == "да":
            return "background-color: #d9ead3; color: #000000"
        if value == "нет":
            return "background-color: #f4c7c3; color: #000000"
        return "color: #000000"

    return table.style.map(paint, subset=["совпало"])


def _metric_table(run):
    """Собрать таблицу сравнения моделей.

    Args:
        run: Результат обучения.

    Returns:
        Таблица порога, ROC-AUC, F1, precision и recall.
    """
    rows = []
    for name, metrics in run["metrics"].items():
        rows.append({
            "модель": name,
            "порог": metrics["threshold"],
            "ROC-AUC": round(metrics["roc_auc"], 3),
            "F1": round(metrics["f1"], 3),
            "precision": round(metrics["precision"], 3),
            "recall": round(metrics["recall"], 3),
        })
    return pd.DataFrame(rows)


def _roc_figure(run):
    """Нарисовать ROC обеих моделей на test.

    Args:
        run: Результат обучения.

    Returns:
        Фигура matplotlib.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, metrics in run["metrics"].items():
        ax.plot(metrics["fpr"], metrics["tpr"], label=f"{name}, AUC {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("доля отказов, отмеченных как прохождение")
    ax.set_ylabel("доля найденных прошедших")
    ax.set_title("ROC на test")
    ax.legend()
    fig.tight_layout()
    return fig


def _cm_figure(run):
    """Нарисовать матрицы ошибок обученных моделей.

    Args:
        run: Результат обучения.

    Returns:
        Фигура matplotlib.
    """
    items = list(run["metrics"].items())
    fig, axes = plt.subplots(1, len(items), figsize=(4 * len(items), 3.5), squeeze=False)
    axes = axes[0]
    for ax, (name, metrics) in zip(axes, items):
        matrix = metrics["cm"]
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], ["отказ", "прошёл"])
        ax.set_yticks([0, 1], ["отказ", "прошёл"])
        ax.set_xlabel("прогноз")
        ax.set_ylabel("факт")
        ax.set_title(f"{name}, порог {metrics['threshold']}")
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    return fig


def _shap_mean_figure(run):
    """Нарисовать средний модуль SHAP CatBoost.

    Args:
        run: Результат обучения.

    Returns:
        Фигура matplotlib.
    """
    series = run["shap_mean"].sort_values()
    labels = [FEATURE_LABELS.get(name, name) for name in series.index]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.38 * len(series))))
    ax.barh(labels, series.to_numpy(), color="#1f4e79")
    ax.set_xlabel("средний |SHAP| на test")
    ax.set_title("CatBoost")
    fig.tight_layout()
    return fig


def _show_figure(fig):
    """Показать фигуру и закрыть её.

    Args:
        fig: Фигура matplotlib.
    """
    st.pyplot(fig)
    plt.close(fig)


def tab_data():
    """Вкладка загрузки трёх CSV."""
    st.write("Три файла того же формата, что в ноутбуке. Пустые строки не удаляются.")
    if st.button("Файлы курса"):
        try:
            _load(
                DATA_DIR / "candidates.csv",
                DATA_DIR / "vacancies.csv",
                DATA_DIR / "applications.csv",
            )
        except (ValueError, FileNotFoundError, pd.errors.ParserError) as error:
            st.error(str(error))
    left, middle, right = st.columns(3)
    cand_file = left.file_uploader("candidates.csv", type="csv")
    vac_file = middle.file_uploader("vacancies.csv", type="csv")
    app_file = right.file_uploader("applications.csv", type="csv")
    if st.button("Загрузить выбранные файлы"):
        if not cand_file or not vac_file or not app_file:
            st.error("Нужны все три файла.")
        else:
            try:
                _load(cand_file, vac_file, app_file)
            except (ValueError, pd.errors.ParserError) as error:
                st.error(str(error))
    tables = st.session_state.tables
    if tables is None:
        st.info("Данные ещё не загружены.")
        return
    st.write(
        f"Соискателей: {len(tables['candidates'])}. "
        f"Вакансий: {len(tables['vacancies'])}. "
        f"Заявок: {len(tables['applications'])}."
    )
    st.caption("Комментарий рекрутера и дата техинтервью остаются в заявках и в модель не входят.")


def _toggle_excluded(name):
    """Перенести признак между моделью и списком убранных.

    Args:
        name: Английское имя столбца.
    """
    current = list(st.session_state.get("excluded", DEFAULT_EXCLUDED))
    if name in current:
        current = [item for item in current if item != name]
    else:
        current.append(name)
    st.session_state.excluded = current


def _feature_board():
    """Показать признаки кнопками в одну переносящуюся строку.

    Зелёная кнопка входит в модель. Красная убрана.
    Крестик на обеих переносит признак в другую группу.
    """
    st.markdown(
        """
        <style>
        .st-key-feature_chips button {
            border-radius: 999px;
            font-size: 0.78rem;
            min-height: 1.7rem;
            padding: 0.1rem 0.55rem;
            color: #111;
        }
        .st-key-feature_chips [class*="st-key-in_"] button {
            background-color: #b7e1cd;
            border: 1px solid #1b7f3a;
            color: #111;
        }
        .st-key-feature_chips [class*="st-key-out_"] button {
            background-color: #f4c7c3;
            border: 1px solid #b71c1c;
            color: #111;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    excluded = set(st.session_state.get("excluded", DEFAULT_EXCLUDED))
    st.caption("Зелёные в модели. Красные убраны. Крестик переносит признак.")
    with st.container(key="feature_chips", horizontal=True, wrap=True, gap="small"):
        for name in TOGGLE_FEATURES:
            removed = name in excluded
            st.button(
                FEATURE_LABELS.get(name, name),
                key=("out_" if removed else "in_") + name,
                icon=":material/close:",
                icon_position="right",
                width="content",
                on_click=_toggle_excluded,
                args=(name,),
            )


LOCKED_COMMENTS = {
    "gender": "В данных остаётся для среза.",
    "birth_date": "Фиктивную дату в возраст не переводим.",
    "graduation_year": "Косвенный возраст.",
    "university": "Много разных названий, в модель не кодировали.",
    "source": "Канал, откуда пришёл кандидат.",
    "recruiter_comment": "Утечка. В данных остаётся для разбора ошибок.",
    "tech_interview_date": "Утечка: дата есть почти только у прошедших скрининг.",
    "candidate_id": "Нужен, чтобы делить выборку по человеку.",
    "vacancy_id": "В числа не переводим.",
    "application_id": "В числа не переводим.",
    "recruiter_id": "Доля прохода у рекрутеров разная.",
}


def _locked_block():
    """Показать признаки вне модели и дать включить их чеком.

    Зелёная кнопка входит в модель. Красная выключена.
    По умолчанию все выключены. Чек переносит признак.
    """
    st.subheader("Признаки, исключенные из модели")
    st.caption("Чек зелёный — признак в модели. Красный — выключен. По умолчанию выключены.")
    st.markdown(
        """
        <style>
        .st-key-locked_chips button {
            border-radius: 999px;
            font-size: 0.78rem;
            min-height: 1.7rem;
            padding: 0.1rem 0.55rem;
            color: #111;
        }
        .st-key-locked_chips [class*="st-key-yes_"] button {
            background-color: #b7e1cd;
            border: 1px solid #1b7f3a;
            color: #111;
        }
        .st-key-locked_chips [class*="st-key-no_"] button {
            background-color: #f4c7c3;
            border: 1px solid #b71c1c;
            color: #111;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    excluded = set(st.session_state.get("excluded", DEFAULT_EXCLUDED))
    with st.container(key="locked_chips"):
        for name in LOCKED_OUT:
            on = name not in excluded
            left, right = st.columns([2, 5])
            left.button(
                FEATURE_LABELS.get(name, name),
                key=("yes_" if on else "no_") + name,
                icon=":material/check:",
                icon_position="left",
                width="content",
                on_click=_toggle_excluded,
                args=(name,),
            )
            right.write(LOCKED_COMMENTS[name])


def tab_settings():
    """Вкладка seed, разреза, признаков и языковой модели.

    Кнопки запускают и останавливают локальный сервер Ollama.
    """
    st.number_input("SEED", min_value=0, max_value=10_000, value=42, step=1, key="seed")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Train, % людей", min_value=1, max_value=98, value=70, step=1, key="train_share")
    c2.number_input("Val, % людей", min_value=1, max_value=98, value=15, step=1, key="val_share")
    c3.number_input("Test, % людей", min_value=1, max_value=98, value=15, step=1, key="test_share")
    total = st.session_state.train_share + st.session_state.val_share + st.session_state.test_share
    if total != 100:
        st.error(f"Доли людей должны дать 100%. Сейчас {total}.")
    st.caption("Разрез GroupShuffleSplit по candidate_id. Val — эта доля от всех людей, не от остатка после test.")
    _feature_board()
    _locked_block()
    st.text_input("Адрес модели", value=DEFAULT_LLM["base_url"], key="llm_base")
    st.text_input("Ключ", value=DEFAULT_LLM["api_key"], key="llm_key")
    st.text_input("Имя модели", value=DEFAULT_LLM["model"], key="llm_model")
    launch, halt, check = st.columns(3)
    if launch.button("Запустить модель"):
        with st.spinner("Запускаем модель."):
            st.session_state.model_notice = start_model()
    if halt.button("Остановить модель"):
        with st.spinner("Останавливаем модель."):
            st.session_state.model_notice = stop_model()
    if check.button("Проверить модель"):
        st.session_state.model_notice = ping(_llm())
    st.write("Модель: " + model_status() + ".")
    notice = st.session_state.get("model_notice")
    if notice:
        st.write(notice)
    st.caption("Когда процесс демо закрывается, модель тоже останавливается.")


def _llm():
    """Собрать подключение к языковой модели из полей вкладки.

    Returns:
        Словарь base_url, api_key и model.
    """
    return {
        "base_url": st.session_state.get("llm_base", DEFAULT_LLM["base_url"]),
        "api_key": st.session_state.get("llm_key", DEFAULT_LLM["api_key"]),
        "model": st.session_state.get("llm_model", DEFAULT_LLM["model"]),
    }


def _plain(value):
    """Привести значение к числам и спискам, которые пишет JSON.

    Args:
        value: Словарь, список, кортеж или число из прогона.

    Returns:
        Копия без кортежей и numpy-типов.
    """
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return value


def _read_history():
    """Прочитать список трёх последних прогонов.

    Returns:
        Список кратких описаний. Пустой, если файл ещё не создан
        или в нём не JSON.
    """
    path = RUNS_DIR / "index.json"
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save_run(run, key):
    """Записать прогон на диск и оставить только три последних.

    Args:
        run: Результат обучения.
        key: Ключ настроек, с которыми прогон посчитан.

    Returns:
        Имя файла pickle в каталоге прогонов.

    Notes:
        Старые файлы сверх трёх удаляются. Полный прогон лежит в pickle,
        краткое описание — в index.json.
    """
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".pkl"
    with (RUNS_DIR / filename).open("wb") as handle:
        pickle.dump(run, handle)
    summary = {
        "file": filename,
        "saved_at": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
        "run_key": _plain(key),
        "seed": int(run["seed"]),
        "excluded": list(run["excluded"]),
        "features": list(run["cb_columns"]),
        "loaded": _plain(run.get("loaded") or {}),
        "split": _plain(run["split"]),
        "logreg_error": run.get("logreg_error") or "",
        "positive_weight": float(run["positive_weight"]),
        "best_iteration": int(run["best_iteration"]),
        "metrics": {
            name: {
                "threshold": float(metrics["threshold"]),
                "roc_auc": float(metrics["roc_auc"]),
                "f1": float(metrics["f1"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
            }
            for name, metrics in run["metrics"].items()
        },
    }
    items = _read_history()
    items.append(summary)
    while len(items) > HISTORY_LIMIT:
        old = items.pop(0)
        path = RUNS_DIR / old["file"]
        if path.is_file():
            path.unlink()
    (RUNS_DIR / "index.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return filename


def _key_from_saved(raw):
    """Собрать ключ прогона из JSON.

    Args:
        raw: Список, который записала _save_run.

    Returns:
        Кортеж того же вида, что у _run_key.
    """
    restored = []
    for item in raw:
        if isinstance(item, list):
            restored.append(tuple(item))
        else:
            restored.append(item)
    return tuple(restored)


def _history_text(item):
    """Собрать текст карточки сохранённого прогона.

    Args:
        item: Краткое описание из index.json.

    Returns:
        Markdown: дата, объёмы, настройки, разрез и качество.
    """
    loaded = item.get("loaded") or {}
    excluded = [FEATURE_LABELS.get(name, name) for name in item.get("excluded") or []]
    features = [FEATURE_LABELS.get(name, name) for name in item.get("features") or []]
    key = item.get("run_key") or []
    if len(key) >= 8:
        shares = f"{round(float(key[5]) * 100)}/{round(float(key[6]) * 100)}/{round(float(key[7]) * 100)}"
    else:
        shares = "—"
    lines = [
        f"Дата прогона: **{item.get('saved_at', '')}**",
        (
            f"Соискателей: {loaded.get('candidates', '—')}. "
            f"Вакансий: {loaded.get('vacancies', '—')}. "
            f"Заявок: {loaded.get('applications', '—')}."
        ),
        f"SEED {item.get('seed')}. Доли людей train/val/test: {shares}.",
        "В модели: " + (", ".join(features) or "—") + ".",
        "Убраны: " + (", ".join(excluded) or "ничего") + ".",
    ]
    for part in item.get("split") or []:
        lines.append(
            f"{part['часть']}: строк {part['строк']}, людей {part['людей']}, "
            f"доля прохождений {float(part['доля прохождений']):.3f}."
        )
    for name, metrics in (item.get("metrics") or {}).items():
        lines.append(
            f"{name}: порог {metrics['threshold']}, ROC-AUC {metrics['roc_auc']:.3f}, "
            f"F1 {metrics['f1']:.3f}, precision {metrics['precision']:.3f}, "
            f"recall {metrics['recall']:.3f}."
        )
    if item.get("logreg_error"):
        lines.append("Ошибка логистической регрессии: " + item["logreg_error"])
    lines.append(
        f"CatBoost: вес позитива {float(item['positive_weight']):.3f}, "
        f"лучшая итерация {item['best_iteration']}."
    )
    return "\n\n".join(lines)


def _result_line(item):
    """Собрать короткую строку даты и качества сохранённого прогона.

    Args:
        item: Краткое описание из index.json. Ключ metrics, если он
            есть, содержит roc_auc и f1 по имени модели.

    Returns:
        Дата, затем для каждой модели ROC-AUC и F1.
        Если метрик нет, после даты стоит «метрик нет».

    Examples:
        >>> _result_line({
        ...     "saved_at": "14.12.2026 23:41:15",
        ...     "metrics": {
        ...         "CatBoost": {"roc_auc": 0.826, "f1": 0.569},
        ...     },
        ... })
        '14.12.2026 23:41:15 — CatBoost ROC-AUC 0.826, F1 0.569'
        >>> _result_line({"saved_at": "01.01.2026 00:00:00"})
        '01.01.2026 00:00:00 — метрик нет'
    """
    parts = []
    for name, metrics in (item.get("metrics") or {}).items():
        parts.append(
            f"{name} ROC-AUC {float(metrics['roc_auc']):.3f}, "
            f"F1 {float(metrics['f1']):.3f}"
        )
    body = "; ".join(parts) if parts else "метрик нет"
    return f"{item.get('saved_at', '')} — {body}"


def _render_saved_runs(tables):
    """Показать прогоны свёрнутыми до даты и результата.

    Args:
        tables: Загруженные таблицы. Нужны графикам раскрытого
            и уже подгруженного прогона.

    Notes:
        «Раскрыть» показывает карточку. «Подгрузить» кладёт этот
        прогон в session_state, и им пользуются вкладки пары и агента.
        После нажатия страница перезапускается, чтобы подпись кнопки
        совпала с новым состоянием.
    """
    items = list(reversed(_read_history()))
    st.subheader("Сохранённые прогоны")
    if not items:
        st.caption("Пока нет. После обучения здесь останутся три последних.")
        return
    for item in items:
        file_name = item["file"]
        line = _result_line(item)
        if file_name == st.session_state.get("loaded_file"):
            line += " · используется"
        text_col, open_col, load_col = st.columns([6, 1, 1])
        text_col.write(line)
        opened = file_name in st.session_state.open_runs
        if open_col.button("Свернуть" if opened else "Раскрыть", key="open_" + file_name):
            names = list(st.session_state.open_runs)
            if file_name in names:
                names = [name for name in names if name != file_name]
            else:
                names.append(file_name)
            st.session_state.open_runs = names
            st.rerun()
        if load_col.button("Подгрузить", key="load_" + file_name):
            path = RUNS_DIR / file_name
            if not path.is_file():
                st.error("Файл прогона не найден.")
            else:
                with path.open("rb") as handle:
                    st.session_state.run = pickle.load(handle)
                st.session_state.run_key = _key_from_saved(item["run_key"])
                st.session_state.loaded_file = file_name
                st.rerun()
        if file_name in st.session_state.open_runs:
            st.markdown(_history_text(item))
            if (
                file_name == st.session_state.get("loaded_file")
                and st.session_state.run is not None
            ):
                _show_run(st.session_state.run, tables)


def _show_run(run, tables):
    """Показать качество, объёмы и графики одного прогона.

    Args:
        run: Результат обучения.
        tables: Текущие загруженные таблицы. Нужны, если в прогоне
            нет сохранённых объёмов.
    """
    loaded = run.get("loaded")
    if loaded:
        st.write(
            f"Соискателей: {loaded['candidates']}. "
            f"Вакансий: {loaded['vacancies']}. "
            f"Заявок: {loaded['applications']}."
        )
    else:
        st.write(
            f"Соискателей: {len(tables['candidates'])}. "
            f"Вакансий: {len(tables['vacancies'])}. "
            f"Заявок: {len(tables['applications'])}."
        )
    if run.get("logreg_error"):
        st.error(run["logreg_error"])
    st.write(
        f"CatBoost: вес позитива {run['positive_weight']:.3f}, "
        f"лучшая итерация {run['best_iteration']}. Порог каждой модели — максимум F1 на val."
    )
    st.dataframe(pd.DataFrame(run["split"]), hide_index=True)
    st.dataframe(_metric_table(run), hide_index=True)
    if len(run["metrics"]) == 1:
        _show_figure(_roc_figure(run))
        _show_figure(_cm_figure(run))
    else:
        left, right = st.columns(2)
        with left:
            _show_figure(_roc_figure(run))
        with right:
            _show_figure(_cm_figure(run))
    _show_figure(_shap_mean_figure(run))


def tab_train():
    """Вкладка обучения baseline и CatBoost.

    Три последних прогона можно открыть без повторного обучения.
    """
    tables = st.session_state.tables
    if tables is None:
        st.info("Сначала загрузите три файла.")
        return
    settings = _settings()
    if round(settings["train_share"] + settings["val_share"] + settings["test_share"], 4) != 1:
        st.error("Сумма долей не равна 100%. Исправьте настройки.")
        return
    key = _run_key(tables, settings)
    if st.session_state.run is not None and st.session_state.run_key != key:
        st.warning("На экране другие настройки. Ниже открыт сохранённый прогон.")
    if st.button("Обучить"):
        try:
            with st.spinner("Учим логистическую регрессию и CatBoost. Это несколько минут."):
                run = train_models(
                    tables["candidates"], tables["vacancies"], tables["applications"], settings,
                )
                st.session_state.run = run
                st.session_state.run_key = key
                st.session_state.loaded_file = _save_run(run, key)
        except (ValueError, OSError, pickle.PickleError, ImportError, RuntimeError) as error:
            st.error(str(error))
    _render_saved_runs(tables)


def _relocation_text(value):
    """Вернуть готовность к переезду словами.

    Args:
        value: 1, если готов, 0, если нет. Пустое значение допустимо.

    Returns:
        «да», «нет» или «не указано».

    Examples:
        >>> _relocation_text(1)
        'да'
        >>> _relocation_text(0)
        'нет'
        >>> _relocation_text(None)
        'не указано'
    """
    if pd.isna(value):
        return "не указано"
    return "да" if float(value) == 1 else "нет"


def _experience_text(months):
    """Вернуть стаж в годах.

    Args:
        months: Стаж в месяцах. Пустое значение допустимо.

    Returns:
        Число лет и слово «лет», либо «не указано».

    Examples:
        >>> _experience_text(54)
        '4.5 лет'
        >>> _experience_text(None)
        'не указано'
    """
    if pd.isna(months):
        return "не указано"
    text = f"{float(months) / 12:.2f}".rstrip("0").rstrip(".")
    return f"{text} лет"


def _year_delta(months, required_years):
    """Вернуть разницу стажа соискателя и требования вакансии.

    Args:
        months: Стаж соискателя в месяцах.
        required_years: Минимальный стаж вакансии в годах.

    Returns:
        Разница в годах со знаком. «не указано», если одного из чисел нет.

    Examples:
        >>> _year_delta(54, 3)
        '+1.5 лет'
        >>> _year_delta(24, 3)
        '−1 лет'
        >>> _year_delta(None, 3)
        'не указано'
    """
    if pd.isna(months) or pd.isna(required_years):
        return "не указано"
    delta = round(float(months) / 12 - float(required_years), 2)
    text = f"{abs(delta):.2f}".rstrip("0").rstrip(".")
    if delta > 0:
        return f"+{text} лет"
    if delta < 0:
        return f"−{text} лет"
    return "0 лет"


def _person_picker(title, view, id_column, prefix):
    """Показать фильтры и выбранную карточку слева или справа.

    У соискателя в карточке есть переезд и стаж. У вакансии вилка
    от и до стоит двумя строками.

    Args:
        title: Заголовок колонки.
        view: Каталог.
        id_column: candidate_id или vacancy_id.
        prefix: Префикс ключей виджетов.

    Returns:
        Выбранный id или пустая строка.
    """
    st.subheader(title)
    specs = ["все"] + sorted(view["specialization"].dropna().astype(str).unique())
    levels = ["все"] + sorted(view["level"].dropna().astype(str).unique())
    st.text_input("ID", key=f"{prefix}_id")
    st.selectbox("Специализация", specs, key=f"{prefix}_spec")
    st.selectbox("Уровень", levels, key=f"{prefix}_level")
    c1, c2 = st.columns(2)
    c1.number_input("Зарплата от, тыс. руб.", min_value=0.0, value=0.0, step=10.0, key=f"{prefix}_min")
    c2.number_input("Зарплата до, тыс. руб.", min_value=0.0, value=0.0, step=10.0, key=f"{prefix}_max")
    st.button("Поиск", key=f"{prefix}_search")
    filtered = _filter_people(
        view,
        st.session_state[f"{prefix}_id"],
        st.session_state[f"{prefix}_spec"],
        st.session_state[f"{prefix}_level"],
        st.session_state[f"{prefix}_min"],
        st.session_state[f"{prefix}_max"],
        id_column,
    )
    st.caption(f"Найдено: {len(filtered)}")
    if filtered.empty:
        st.write("Никого нет по этим фильтрам.")
        return ""
    labels = []
    ids = []
    name_column = "current_position" if id_column == "candidate_id" else "title"
    for _, row in filtered.iterrows():
        ids.append(row[id_column])
        labels.append(f"{row[id_column]} — {row[name_column]}")
    choice_key = f"{prefix}_choice"
    if st.session_state.get(choice_key) not in labels:
        st.session_state[choice_key] = labels[0]
    choice = st.selectbox("Выбор", labels, key=choice_key)
    picked = ids[labels.index(choice)]
    row = view[view[id_column] == picked].iloc[0]
    if id_column == "candidate_id":
        salary = "" if pd.isna(row["salary_thousand"]) else round(float(row["salary_thousand"]), 1)
        st.write(f"**{row[id_column]}**  \n{row['current_position']}")
        st.write(f"Специализация: {row['specialization'] or 'не распознано'}")
        st.write(f"Уровень: {row['level'] or 'не указан'}")
        st.write(f"Город: {row['city']}")
        st.write(f"Зарплата, тыс. руб.: {salary}")
        person = st.session_state.tables["candidates"]
        person = person[person["candidate_id"] == picked].iloc[0]
        st.write(f"Готовность к переезду: {_relocation_text(person['relocation_ready'])}")
        st.write(f"Стаж работы: {_experience_text(person['experience_months'])}")
    else:
        low = "не указано" if pd.isna(row["salary_from"]) else row["salary_from"]
        high = "не указано" if pd.isna(row["salary_to"]) else row["salary_to"]
        st.write(f"**{row[id_column]}**  \n{row['title']}")
        st.write(f"Специализация: {row['specialization']}")
        st.write(f"Уровень: {row['level']}")
        st.write(f"Город: {row['city']}")
        st.write(f"Вилка от, тыс. руб.: {low}")
        st.write(f"Вилка до, тыс. руб.: {high}")
    return picked


def tab_pair():
    """Вкладка соискателя слева и вакансии справа.

    У соискателя показаны переезд, стаж и разница стажа с выбранной вакансией.
    Вилка вакансии стоит двумя строками: от и до.
    """
    tables = st.session_state.tables
    run = st.session_state.run
    if tables is None or run is None:
        st.info("Сначала загрузите данные и обучите модели.")
        return
    left, right = st.columns(2)
    with left:
        candidate_id = _person_picker("Соискатель", tables["candidate_view"], "candidate_id", "cand")
    with right:
        vacancy_id = _person_picker("Вакансия", tables["vacancy_view"], "vacancy_id", "vac")
    if candidate_id:
        person = tables["candidates"]
        person = person[person["candidate_id"] == candidate_id].iloc[0]
        required = pd.NA
        if vacancy_id:
            job = tables["vacancies"]
            job = job[job["vacancy_id"] == vacancy_id].iloc[0]
            required = job["min_experience_years"]
        with left:
            st.write(f"К вакансии: {_year_delta(person['experience_months'], required)}")
    st.session_state.picked_candidate = candidate_id
    st.session_state.picked_vacancy = vacancy_id
    if not candidate_id or not vacancy_id:
        return
    if st.button("Оценить"):
        with st.spinner("Считаем скор и пояснение."):
            card, table, explanation = score_and_explain(run, candidate_id, vacancy_id, _llm())
        st.session_state.last_card = card
        st.session_state.last_table = table
        st.session_state.last_explanation = explanation
    card = st.session_state.get("last_card")
    if card is None:
        return
    if card["candidate_id"] != candidate_id or card["vacancy_id"] != vacancy_id:
        return
    model = card["модель"]
    st.subheader(f"Скор {model['score']}. Порог {model['threshold']}. Решение: {model['decision']}.")
    st.write(human_reason(card["_source"], model["decision"]))
    explanation = st.session_state.last_explanation
    if explanation["error"]:
        st.error(f"Модель не ответила: {explanation['error']}")
    else:
        st.write(explanation["text"])
        if explanation["extra"]:
            st.warning("Выдуманные числа: " + ", ".join(str(item) for item in explanation["extra"]))
    _show_figure(shap_figure(card["_row"], run["model"], run["cat_features"]))
    st.dataframe(_paint_match(st.session_state.last_table), hide_index=True)


def tab_agent():
    """Вкладка свободных вопросов к агенту.

    На экране ответ модели обычным текстом. Имена инструментов не выводятся.
    """
    run = st.session_state.run
    if run is None:
        st.info("Сначала обучите модели.")
        return
    candidate_id = st.session_state.get("picked_candidate") or "C00684"
    vacancy_id = st.session_state.get("picked_vacancy") or "V0153"
    examples = {
        "Низкий скор": f"Почему у кандидата {candidate_id} низкий скор на вакансию {vacancy_id}?",
        "Кто сильнее": (
            f"Чем кандидат {candidate_id} сильнее кандидата C04378 на вакансию {vacancy_id}?"
        ),
        "Пять подходящих": f"Покажи пять самых подходящих кандидатов на вакансию {vacancy_id}",
    }
    cols = st.columns(3)
    for column, (label, text) in zip(cols, examples.items()):
        if column.button(label):
            st.session_state.question = text
    st.text_area("Вопрос", key="question")
    if st.button("Спросить"):
        question = st.session_state.question.strip()
        if not question:
            st.error("Напишите вопрос.")
        else:
            with st.spinner("Модель отвечает."):
                reply = ask(run, _llm(), question)
            st.session_state.agent_reply = reply
    reply = st.session_state.get("agent_reply")
    if not reply:
        return
    if reply["answer"]:
        st.write(reply["answer"])
    elif reply["error"]:
        st.error(reply["error"])
    if reply["error"] and reply["answer"]:
        st.error(reply["error"])
    if reply["answer"] and not reply.get("grounded"):
        st.warning("Этот текст не опирается на расчёт.")
    if reply["invented"]:
        st.warning("Выдуманные числа: " + ", ".join(str(item) for item in reply["invented"]))
    if reply["payloads"]:
        with st.expander("Расчёт"):
            st.json(reply["payloads"])


def main():
    """Открыть пять вкладок демо.

    При выходе процесса останавливает локальную модель.
    """
    st.set_page_config(page_title="Скоринг заявок", layout="wide")
    _init()
    install_exit_hook()
    st.title("Скоринг заявок")
    data, settings, train, pair, agent = st.tabs([
        "1. Данные",
        "2. Настройки",
        "3. Прогон",
        "4. Пара",
        "5. Агент",
    ])
    with data:
        tab_data()
    with settings:
        tab_settings()
    with train:
        tab_train()
    with pair:
        tab_pair()
    with agent:
        tab_agent()


if __name__ == "__main__":
    main()
