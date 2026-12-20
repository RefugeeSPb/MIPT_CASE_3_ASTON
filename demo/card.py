"""Карточка пары и запрос к локальной языковой модели."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import matplotlib.pyplot as plt
import pandas as pd

from pipeline import comparison_rows, missing_numbers, score_pair


def chat(llm, messages, tools=None, timeout=120, json_mode=True):
    """Отправить запрос в локальный OpenAI-совместимый сервер.

    Args:
        llm: Словарь base_url, api_key и model.
        messages: История сообщений.
        tools: Описание инструментов. Если они переданы, json_mode не используется.
        timeout: Сколько секунд ждать ответ.
        json_mode: Если True и инструментов нет, ответ просится JSON-объектом.
            Для обычного текста передайте False.

    Returns:
        Сообщение модели из choices[0].message.

    Raises:
        urllib.error.URLError: Если сервер не ответил.
    """
    body = {
        "model": llm["model"],
        "temperature": 0,
        "messages": messages,
    }
    if tools:
        body["tools"] = tools
    elif json_mode:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        llm["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + llm["api_key"],
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode())
    return payload["choices"][0]["message"]


def llm_error(error, llm):
    """Собрать короткий текст ошибки языковой модели.

    Args:
        error: Исключение запроса.
        llm: Подключение с именем модели.

    Returns:
        Текст для экрана. Для ответа 404 говорит, что модели нет в Ollama.
    """
    if isinstance(error, urllib.error.HTTPError) and error.code == 404:
        return f"модель {llm['model']} не найдена в Ollama"
    return str(error)


def ping(llm):
    """Проверить, что локальная модель отвечает.

    Args:
        llm: Словарь base_url, api_key и model.

    Returns:
        Короткий текст ответа или сообщение об ошибке.
    """
    try:
        message = chat(
            llm,
            [{"role": "user", "content": "Верни JSON {\"ответ\": \"да\"}"}],
            timeout=30,
        )
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
        return "нет ответа: " + llm_error(error, llm)
    return message.get("content") or "ответ пустой"


def contribution_lines(card):
    """Собрать готовые фразы по вкладам SHAP.

    Args:
        card: Карточка с блоком модель.вклады.

    Returns:
        Список фраз. Числа скопированы из карточки.
    """
    return [
        (
            f"{factor['признак']}: значение {factor['значение']}, "
            f"вклад {factor['shap']}, {factor['направление']}."
        )
        for factor in card["модель"]["вклады"]
    ]


def _explanation_text(content):
    """Достать поле объяснение из ответа модели.

    Args:
        content: Текст ответа. Это JSON или обычная строка.

    Returns:
        Текст объяснения.
    """
    content = (content or "").strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(content)["объяснение"]
    except (json.JSONDecodeError, KeyError, TypeError):
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(content[start:end + 1])["объяснение"]
            except (json.JSONDecodeError, KeyError):
                pass
        return content


def explain_card(card, llm):
    """Попросить модель пересказать готовые фразы карточки.

    Args:
        card: Карточка без длинных служебных полей.
        llm: Подключение к локальной модели.

    Returns:
        Словарь text, extra и error. extra — числа, которых нет в карточке.
    """
    public = {key: value for key, value in card.items() if not key.startswith("_")}
    lines = contribution_lines(public)
    system = (
        "Ты пишешь объяснение для рекрутера. Единственный источник — JSON заявки. "
        "Верни JSON с ключами application_id и объяснение. "
        "Первая фраза: скор, порог и решение. Числа копируй как в JSON. "
        "Дальше по одному короткому предложению на каждый элемент из модель.вклады: "
        "признак, значение, shap и направление. "
        "Не сравнивай резюме и вакансию сам. Не пиши, сколько было признаков. "
        "Не добавляй собеседование, шансы и любые числа, которых нет в JSON."
    )
    user = (
        json.dumps(public, ensure_ascii=False)
        + "\nОбъяснение собери только из этих фраз. Числа не округляй и не пропускай:\n"
        + "\n".join(lines)
    )
    try:
        message = chat(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}])
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
        return {"text": "", "extra": [], "error": llm_error(error, llm), "lines": lines}
    text = _explanation_text(message.get("content"))
    return {
        "text": text,
        "extra": missing_numbers(text, public),
        "error": "",
        "lines": lines,
    }


def shap_figure(row, model, cat_features):
    """Нарисовать вклады SHAP одной строки.

    Args:
        row: Одна строка признаков CatBoost.
        model: Обученный CatBoost.
        cat_features: Категориальные столбцы.

    Returns:
        Фигура matplotlib. Зелёный столбец тянет к прохождению, красный к отказу.
    """
    from catboost import Pool
    from pipeline import FEATURE_LABELS

    raw = model.get_feature_importance(Pool(row, cat_features=cat_features or None), type="ShapValues")
    contrib = list(zip(row.columns, raw[0, :-1]))
    contrib.sort(key=lambda item: abs(item[1]), reverse=True)
    top = contrib[:10][::-1]
    labels = [FEATURE_LABELS.get(name, name) for name, _ in top]
    values = [value for _, value in top]
    colors = ["#2e7d32" if value > 0 else "#c62828" for value in values]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("вклад SHAP, log-odds")
    ax.set_title("Что сдвинуло скор")
    fig.tight_layout()
    return fig


def human_reason(source, decision):
    """Собрать короткую фразу, почему пара прошла или получила отказ.

    Args:
        source: Строка признаков пары. Нужны same_role, шкалы
            английского, покрытие навыков и соседние поля сравнения.
        decision: «прошёл» или «отказ».

    Returns:
        Одно предложение для рекрутера. Берутся не больше трёх причин.

    Examples:
        Отказ при чужой роли, слабом английском и неполных навыках
        начинается с «Отказали, потому что». Точный текст проверяется
        запуском, а не фиксируется здесь: числа в строке зависят от
        переданной таблицы.
    """
    passed = decision == "прошёл"
    reasons = []
    role = _flag(source, "same_role")
    if role == 0:
        reasons.append((False, "не подходите по роли"))
    elif role == 1:
        reasons.append((True, "роль подходит"))
    english = _below_required(source, "english_level_ord", "english_required_ord")
    if english is True:
        reasons.append((False, "не хватает английского"))
    elif english is False:
        reasons.append((True, "английского хватает"))
    coverage = _number(source, "required_coverage")
    if coverage is not None and coverage < 1:
        reasons.append((False, "не хватает нужных навыков"))
    elif coverage == 1:
        reasons.append((True, "нужные навыки есть"))
    months = _number(source, "months_above_required")
    if months is not None and months < 0:
        reasons.append((False, "не хватает опыта"))
    elif months is not None and months >= 0:
        reasons.append((True, "опыта хватает"))
    gap = _number(source, "salary_gap_rub")
    if gap is not None and gap > 0:
        reasons.append((False, "зарплата выше вилки"))
    elif gap == 0:
        reasons.append((True, "зарплата в вилке"))
    city = _flag(source, "same_city")
    if city == 0:
        reasons.append((False, "другой город"))
    elif city == 1:
        reasons.append((True, "тот же город"))
    work_format = _flag(source, "same_format")
    if work_format == 0:
        reasons.append((False, "формат работы не подходит"))
    elif work_format == 1:
        reasons.append((True, "формат работы подходит"))
    move = _flag(source, "relocation_ready")
    if move == 0:
        reasons.append((False, "не готовы к переезду"))
    elif move == 1:
        reasons.append((True, "готовы к переезду"))
    picked = [text for ok, text in reasons if ok is passed][:3]
    if "не хватает английского" in picked and "не хватает нужных навыков" in picked:
        folded = []
        for text in picked:
            if text in {"не хватает английского", "не хватает нужных навыков"}:
                if "не хватает английского и нужных навыков" not in folded:
                    folded.append("не хватает английского и нужных навыков")
                continue
            folded.append(text)
        picked = folded
    if passed:
        body = _join_reasons(picked) or "совпадение с вакансией выше порога"
        return "Прошёл, потому что " + body + "."
    body = _join_reasons(picked) or "совпадение с вакансией слабее порога"
    return "Отказали, потому что " + body + "."


def _flag(source, name):
    """Прочитать признак 0 или 1.

    Args:
        source: Строка пары.
        name: Имя столбца.

    Returns:
        0, 1 или None, если значения нет.
    """
    value = _number(source, name)
    if value is None:
        return None
    return int(value)


def _number(source, name):
    """Прочитать число из строки пары.

    Args:
        source: Строка пары.
        name: Имя столбца.

    Returns:
        Число или None, если столбца нет или значение пустое.
    """
    if name not in source.index:
        return None
    value = source[name]
    if pd.isna(value):
        return None
    return float(value)


def _below_required(source, left, right):
    """Сравнить шкалу соискателя с требованием вакансии.

    Args:
        source: Строка пары.
        left: Столбец соискателя.
        right: Столбец требования.

    Returns:
        True, если соискатель ниже требования. False, если не ниже.
        None, если одного из чисел нет.
    """
    candidate = _number(source, left)
    required = _number(source, right)
    if candidate is None or required is None:
        return None
    return candidate < required


def _join_reasons(parts):
    """Склеить причины в одну фразу.

    Args:
        parts: Короткие причины по порядку.

    Returns:
        Пустая строка, одна причина или перечисление через запятую и «и».
    """
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " и " + parts[-1]


def score_and_explain(result, candidate_id, vacancy_id, llm):
    """Посчитать карточку и попросить пояснение.

    Args:
        result: Результат обучения.
        candidate_id: Id соискателя.
        vacancy_id: Id вакансии.
        llm: Подключение к локальной модели.

    Returns:
        Карточка, таблица сопоставления и ответ модели.
    """
    card = score_pair(result, candidate_id, vacancy_id)
    table = comparison_rows(card["_source"])
    explanation = explain_card(card, llm)
    return card, table, explanation
