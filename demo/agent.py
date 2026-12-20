"""Агент рекрутера. Ответ собирается только из инструментов."""

from __future__ import annotations

import json

import urllib.error

from card import chat, human_reason, llm_error
from pipeline import compare_pairs, missing_numbers, score_pair, top_k_for_vacancy

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "score_pair",
            "description": "Скор CatBoost, порог и решение для пары соискатель-вакансия.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "vacancy_id": {"type": "string"},
                },
                "required": ["candidate_id", "vacancy_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_pair",
            "description": "Пять крупнейших вкладов SHAP для пары соискатель-вакансия.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "vacancy_id": {"type": "string"},
                },
                "required": ["candidate_id", "vacancy_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_k_for_vacancy",
            "description": "Соискатели с наибольшим скором на вакансию. По всей таблице, не только по откликам.",
            "parameters": {
                "type": "object",
                "properties": {
                    "vacancy_id": {"type": "string"},
                    "k": {"type": "integer"},
                },
                "required": ["vacancy_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_pairs",
            "description": "Сравнить двух соискателей на одной вакансии: скоры и вклады SHAP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_a": {"type": "string"},
                    "candidate_b": {"type": "string"},
                    "vacancy_id": {"type": "string"},
                },
                "required": ["candidate_a", "candidate_b", "vacancy_id"],
            },
        },
    },
]


def _public_card(card):
    """Убрать служебные поля перед отдачей модели.

    Args:
        card: Карточка score_pair.

    Returns:
        Словарь без таблицы признаков и длинного текста резюме.
    """
    public = {key: value for key, value in card.items() if not key.startswith("_")}
    public.get("резюме", {}).pop("описание", None)
    public.get("вакансия", {}).pop("описание", None)
    return public


def _call_tool(result, name, arguments):
    """Выполнить один инструмент.

    Args:
        result: Результат обучения.
        name: Имя инструмента.
        arguments: Аргументы от модели.

    Returns:
        JSON-словарь с результатом или полем error.
    """
    try:
        if name == "score_pair":
            card = score_pair(result, arguments["candidate_id"], arguments["vacancy_id"])
            return _pair_facts(card)
        if name == "explain_pair":
            card = score_pair(result, arguments["candidate_id"], arguments["vacancy_id"])
            return _pair_facts(card)
        if name == "top_k_for_vacancy":
            k = int(arguments.get("k") or 5)
            return {"кандидаты": top_k_for_vacancy(result, arguments["vacancy_id"], k=min(k, 20))}
        if name == "compare_pairs":
            compared = compare_pairs(
                result,
                arguments["candidate_a"],
                arguments["candidate_b"],
                arguments["vacancy_id"],
            )
            for person in compared.get("соискатели") or []:
                factors = (person.get("модель") or {}).get("вклады") or []
                person["слабее_из_за"] = _weaker_because(factors)
            return compared
    except (KeyError, ValueError, TypeError) as error:
        return {"error": str(error)}
    return {"error": f"неизвестный инструмент {name}"}


def _pair_facts(card):
    """Собрать скор и причины одной пары для ответа модели.

    Args:
        card: Карточка score_pair, включая служебное поле _source.

    Returns:
        Скор, порог, решение, фразу причин и вклады.
        слабее_из_за — до трёх параметров с направлением «к отказу».
    """
    public = _public_card(card)
    factors = public["модель"]["вклады"]
    decision = public["модель"]["decision"]
    return {
        "candidate_id": public["candidate_id"],
        "vacancy_id": public["vacancy_id"],
        "score": public["модель"]["score"],
        "threshold": public["модель"]["threshold"],
        "decision": decision,
        "passed_screening": public["модель"]["passed_screening"],
        "причины": human_reason(card["_source"], decision),
        "слабее_из_за": _weaker_because(factors),
        "вклады": factors,
    }


def _weaker_because(factors):
    """Вернуть параметры, которые тянут скор к отказу.

    Args:
        factors: Список вкладов с ключами признак и направление.

    Returns:
        До трёх названий с направлением «к отказу», без повторов.

    Examples:
        >>> _weaker_because([
        ...     {"признак": "совпадение роли", "направление": "к отказу"},
        ...     {"признак": "один город", "направление": "к прохождению"},
        ...     {"признак": "совпадение роли", "направление": "к отказу"},
        ... ])
        ['совпадение роли']
    """
    names = []
    for factor in factors:
        if factor.get("направление") != "к отказу":
            continue
        name = str(factor.get("признак") or "")
        if name and name not in names:
            names.append(name)
        if len(names) == 3:
            break
    return names


def _refusal_features(payloads):
    """Найти параметры, из-за которых более слабый соискатель проигрывает.

    Args:
        payloads: Результаты инструментов. У пары есть score и вклады.

    Returns:
        До трёх названий. Если скоров несколько, берутся вклады
        с наименьшим скором.

    Examples:
        >>> _refusal_features([
        ...     {"модель": {"score": 0.8, "вклады": [
        ...         {"признак": "город", "направление": "к отказу"},
        ...     ]}},
        ...     {"модель": {"score": 0.2, "вклады": [
        ...         {"признак": "роль", "направление": "к отказу"},
        ...     ]}},
        ... ])
        ['роль']
    """
    people = []

    def walk(node):
        if isinstance(node, dict):
            model = node.get("модель")
            if isinstance(model, dict) and "score" in model and "вклады" in model:
                people.append(model)
            elif "score" in node and "вклады" in node:
                people.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payloads)
    if not people:
        return []
    chosen = people[0] if len(people) == 1 else min(people, key=lambda item: float(item["score"]))
    return _weaker_because(chosen.get("вклады") or [])


def _mentions_reason(answer, reasons):
    """Проверить, что в ответе назван хотя бы один параметр.

    Args:
        answer: Текст модели.
        reasons: Названия параметров.

    Returns:
        True, если название или основа его самого длинного слова
        входит в текст. Так находится и другой падеж.

    Examples:
        >>> _mentions_reason("Слабее из-за совпадения роли.", ["совпадение роли"])
        True
        >>> _mentions_reason("Низкий скор.", ["совпадение роли"])
        False
    """
    folded = answer.casefold().replace("ё", "е")
    for name in reasons:
        label = name.casefold().replace("ё", "е")
        if label in folded:
            return True
        words = [word for word in label.split() if len(word) >= 5]
        stem = (max(words, key=len) if words else label)[:6]
        if stem and stem in folded:
            return True
    return False


def _plain_answer(llm, messages, reasons):
    """Попросить обычный текст с причинами по уже полученным фактам.

    Args:
        llm: Подключение к локальной модели.
        messages: История с результатами инструментов.
        reasons: Параметры, которые нужно назвать. Пустой список
            оставляет просьбу без перечисления.

    Returns:
        Текст ответа. Пустая строка, если модель ничего не написала.

    Raises:
        urllib.error.URLError: Если сервер не ответил.
        TimeoutError: Если ожидание превысило лимит chat.
        KeyError: Если в ответе нет сообщения.
        json.JSONDecodeError: Если тело ответа не JSON.

    Notes:
        Пример не приведён: функция обращается к локальной модели.
    """
    listed = ""
    if reasons:
        listed = " Обязательно назови эти параметры и почему из-за них слабее: " + ", ".join(reasons) + "."
    history = list(messages)
    history.append({
        "role": "user",
        "content": (
            "Ответь рекрутеру обычными предложениями на русском. "
            "Напиши, из-за каких параметров соискатель проиграл или слабее. "
            "Для параметра с направлением «к отказу» напиши его название. "
            "Используй только факты из результатов выше. "
            "Не называй инструменты, не пиши JSON и не добавляй собеседование."
            + listed
        ),
    })
    message = chat(llm, history, json_mode=False)
    return (message.get("content") or "").strip()


def _with_reasons(llm, messages, answer, payloads):
    """Добить ответ, если в нём нет параметров поражения.

    Args:
        llm: Подключение к локальной модели.
        messages: История с результатами инструментов.
        answer: Уже полученный текст.
        payloads: Результаты инструментов.

    Returns:
        Текст, в котором есть хотя бы одно название из вкладов «к отказу».
        Если таких вкладов нет, возвращает answer как есть.

    Raises:
        urllib.error.URLError: Если повторный запрос к модели не прошёл.
        TimeoutError: Если ожидание превысило лимит chat.
        KeyError: Если в ответе нет сообщения.
        json.JSONDecodeError: Если тело ответа не JSON.

    Notes:
        Пример не приведён: при пустом ответе функция вызывает модель.
    """
    reasons = _refusal_features(payloads)
    if not reasons or _mentions_reason(answer, reasons):
        return answer
    rewritten = _plain_answer(llm, messages, reasons)
    if _mentions_reason(rewritten, reasons):
        return rewritten
    tail = "Слабее из-за параметров: " + ", ".join(reasons) + "."
    body = rewritten or answer
    if not body:
        return tail
    return body.rstrip() + " " + tail


def ask(result, llm, question):
    """Ответить на вопрос рекрутера через инструменты.

    Args:
        result: Результат обучения.
        llm: Подключение к локальной модели.
        question: Свободная формулировка.

    Returns:
        Словарь answer, tools и invented. answer — обычный текст
        с параметрами, из-за которых соискатель слабее.
        Если после инструментов текст пустой или без этих параметров,
        модель просят написать его ещё раз.
        invented — числа, которых нет в результатах инструментов.
        Если инструмент не вызван, grounded ложно.
    """
    system = (
        "Ты агент рекрутера. На вопрос о скоре, причине скора, сравнении соискателей "
        "или поиске подходящих сначала вызови инструмент. "
        "После результатов напиши ответ обычными предложениями на русском, как рекрутеру. "
        "Обязательно назови параметры, из-за которых соискатель проиграл или слабее: "
        "это вклады с направлением «к отказу» и список слабее_из_за. "
        "Не называй инструменты и не пиши JSON. "
        "Используй только числа и факты из результатов инструментов. "
        "Если инструмента не хватило, так и напиши. Не добавляй собеседование и шансы."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    used = []
    payloads = []
    try:
        for _ in range(4):
            message = chat(llm, messages, tools=TOOLS)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                answer = (message.get("content") or "").strip()
                if not answer and payloads:
                    answer = _plain_answer(llm, messages, _refusal_features(payloads))
                if payloads:
                    answer = _with_reasons(llm, messages, answer, payloads)
                invented = missing_numbers(answer, payloads) if payloads else numbers_if_any(answer)
                return {
                    "answer": answer,
                    "tools": used,
                    "payloads": payloads,
                    "invented": invented,
                    "grounded": bool(payloads),
                    "error": "",
                }
            messages.append({
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": tool_calls,
            })
            for call in tool_calls:
                name = call.get("function", {}).get("name", "")
                raw_args = call.get("function", {}).get("arguments") or "{}"
                if isinstance(raw_args, str):
                    try:
                        arguments = json.loads(raw_args)
                    except json.JSONDecodeError:
                        arguments = {}
                else:
                    arguments = raw_args
                payload = _call_tool(result, name, arguments)
                used.append(name)
                payloads.append({"tool": name, "result": payload})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", name),
                    "content": json.dumps(payload, ensure_ascii=False),
                })
        answer = _plain_answer(llm, messages, _refusal_features(payloads)) if payloads else ""
        if payloads:
            answer = _with_reasons(llm, messages, answer, payloads)
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
        return {
            "answer": "",
            "tools": used,
            "payloads": payloads,
            "invented": [],
            "grounded": False,
            "error": llm_error(error, llm),
        }
    if not answer:
        return {
            "answer": "",
            "tools": used,
            "payloads": payloads,
            "invented": [],
            "grounded": False,
            "error": "модель не закончила ответ",
        }
    return {
        "answer": answer,
        "tools": used,
        "payloads": payloads,
        "invented": missing_numbers(answer, payloads),
        "grounded": True,
        "error": "",
    }


def numbers_if_any(text):
    """Вернуть числа текста, если инструмент не вызывался.

    Args:
        text: Ответ модели.

    Returns:
        Список чисел. Без инструмента любое число считается выдуманным.
    """
    from pipeline import numbers_of
    return numbers_of(text)
