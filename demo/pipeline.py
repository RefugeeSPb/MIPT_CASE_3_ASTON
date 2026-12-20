"""Признаки, разрез и модели демо. Правила те же, что в ноутбуке."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
RUB_PER_UNIT = {"RUB": 1, "USD": 90, "BYN": 28}
HIGH_SALARY = 1_000_000

CANDIDATE_COLUMNS = [
    "candidate_id",
    "gender",
    "birth_date",
    "city",
    "relocation_ready",
    "desired_format",
    "current_position",
    "grade_self_reported",
    "experience_months",
    "skills",
    "english_level",
    "education_level",
    "education_field",
    "university",
    "graduation_year",
    "desired_salary",
    "salary_currency",
    "n_jobs",
    "last_job_tenure_months",
    "employment_gap_months",
    "github_url",
    "certificates_count",
    "source",
    "resume_updated_at",
    "resume_text",
]
VACANCY_COLUMNS = [
    "vacancy_id",
    "title",
    "specialization",
    "grade",
    "domain",
    "city",
    "work_format",
    "required_skills",
    "nice_to_have_skills",
    "min_experience_years",
    "salary_from",
    "salary_to",
    "english_required",
    "is_hot",
    "posted_at",
    "description",
]
APPLICATION_COLUMNS = [
    "application_id",
    "candidate_id",
    "vacancy_id",
    "applied_at",
    "recruiter_id",
    "cover_letter",
    "recruiter_comment",
    "tech_interview_date",
    "passed_screening",
]
MODEL_COLS = [
    "relocation_ready",
    "education_level_ord",
    "education_field",
    "experience_months",
    "n_jobs",
    "last_job_tenure_months",
    "employment_gap_months",
    "certificates_count",
    "grade_self_reported_ord",
    "grade_ord",
    "english_level_ord",
    "english_required_ord",
    "same_city",
    "has_cover_letter",
    "has_github",
    "same_format",
    "same_role",
    "required_coverage",
    "nice_coverage",
    "skills_jaccard",
    "months_above_required",
    "desired_salary_rub",
    "salary_gap_rub",
]
TOGGLE_FEATURES = MODEL_COLS + ["resume_cosine", "resume_embed_cosine"]
DEFAULT_EXCLUDED = ["same_format", "resume_embed_cosine"]
LOCKED_OUT = [
    "gender",
    "birth_date",
    "graduation_year",
    "university",
    "source",
    "recruiter_comment",
    "tech_interview_date",
    "candidate_id",
    "vacancy_id",
    "application_id",
    "recruiter_id",
]
LOCKED_CATS = [name for name in LOCKED_OUT if name != "graduation_year"]
LOGREG_MAX_LEVELS = 400
MEDIAN_COLS = [
    "education_level_ord",
    "experience_months",
    "n_jobs",
    "last_job_tenure_months",
    "employment_gap_months",
    "certificates_count",
    "grade_self_reported_ord",
    "grade_ord",
    "english_level_ord",
    "english_required_ord",
    "same_city",
    "has_cover_letter",
    "has_github",
    "same_role",
    "required_coverage",
    "nice_coverage",
    "skills_jaccard",
    "months_above_required",
    "desired_salary_rub",
    "salary_gap_rub",
    "resume_cosine",
    "resume_embed_cosine",
]
FEATURE_LABELS = {
    "required_coverage": "покрытие обязательных навыков",
    "nice_coverage": "покрытие желательных навыков",
    "skills_jaccard": "сходство навыков",
    "same_role": "совпадение роли",
    "same_city": "один город",
    "resume_cosine": "близость резюме и вакансии",
    "months_above_required": "опыт сверх требования, мес.",
    "experience_months": "опыт, мес.",
    "grade_self_reported_ord": "грейд соискателя",
    "grade_ord": "грейд вакансии",
    "english_level_ord": "английский соискателя",
    "english_required_ord": "английский вакансии",
    "salary_gap_rub": "разрыв зарплаты, руб.",
    "desired_salary_rub": "желаемая зарплата, руб.",
    "relocation_ready": "готовность к переезду",
    "employment_gap_months": "перерыв в работе, мес.",
    "education_field": "направление образования",
    "education_level_ord": "уровень образования",
    "has_cover_letter": "сопроводительное письмо",
    "has_github": "ссылка на GitHub",
    "n_jobs": "число мест работы",
    "last_job_tenure_months": "срок на последнем месте, мес.",
    "certificates_count": "число сертификатов",
    "same_format": "формат работы совпал",
    "resume_embed_cosine": "близость по эмбеддингу",
    "gender": "пол",
    "birth_date": "дата рождения",
    "graduation_year": "год выпуска",
    "university": "вуз",
    "source": "канал привлечения",
    "recruiter_comment": "комментарий рекрутера",
    "tech_interview_date": "дата техинтервью",
    "candidate_id": "идентификатор кандидата",
    "vacancy_id": "идентификатор вакансии",
    "application_id": "идентификатор отклика",
    "recruiter_id": "идентификатор рекрутера",
}


def feature_title(name):
    """Вернуть подпись признака в две строки.

    Args:
        name: Английское имя столбца.

    Returns:
        Русское название, перевод строки и английское имя.
        Если русского названия нет, обе строки совпадают с name.

    Examples:
        >>> feature_title("same_role")
        'совпадение роли\\nsame_role'
    """
    return FEATURE_LABELS.get(name, name) + "\n" + name
GRADE_MAP = {
    "Стажер/Junior": 1,
    "Junior": 1,
    "junior": 1,
    "Джуниор": 1,
    "Младший разработчик": 1,
    "Middle-": 2,
    "Middle": 2,
    "middle": 2,
    "Мидл": 2,
    "Middle+": 2,
    "Senior": 3,
    "senior": 3,
    "Сеньор": 3,
    "Старший": 3,
    "Lead": 4,
    "Team Lead": 4,
    "Tech Lead": 4,
    "Тимлид": 4,
    "Руководитель группы": 4,
    "Ведущий": 4,
}
ENGLISH_MAP = {
    "нет": 0,
    "не владею": 0,
    "A1": 1,
    "начальный": 1,
    "Elementary": 1,
    "Basic": 1,
    "A2": 2,
    "базовый": 2,
    "Pre-Intermediate": 2,
    "pre-intermediate": 2,
    "B1": 3,
    "b1": 3,
    "Intermediate": 3,
    "intermediate": 3,
    "средний": 3,
    "технический": 3,
    "читаю документацию": 3,
    "B2": 4,
    "B2+": 4,
    "Upper-Intermediate": 4,
    "upper intermediate": 4,
    "разговорный": 4,
    "C1": 5,
    "Advanced": 5,
    "fluent": 5,
    "свободный": 5,
    "C2": 6,
}
EDUCATION_MAP = {
    "Среднее специальное": 1,
    "Неоконченное высшее": 2,
    "Высшее (бакалавр)": 3,
    "Высшее (специалист)": 4,
    "Высшее (магистр)": 5,
    "Кандидат наук": 6,
}
CITY_ALIAS = {
    "Minsk": "Минск",
    "г. Минск": "Минск",
    "Moscow": "Москва",
    "МСК": "Москва",
    "г. Москва": "Москва",
    "москва": "Москва",
    "Saint Petersburg": "Санкт-Петербург",
    "Питер": "Санкт-Петербург",
    "С.-Петербург": "Санкт-Петербург",
    "СПб": "Санкт-Петербург",
    "Н. Новгород": "Нижний Новгород",
    "НН": "Нижний Новгород",
    "Ростов": "Ростов-на-Дону",
    "ростов-на-дону": "Ростов-на-Дону",
    "Москва и МО": "Москва",
}
GRADE_LABEL = {1: "Junior", 2: "Middle", 3: "Senior", 4: "Lead"}
ENGLISH_LABEL = {0: "нет", 1: "A1", 2: "A2", 3: "B1", 4: "B2", 5: "C1", 6: "C2"}
_SKILL_SEP = re.compile(r"\s*\|\s*|\s+/\s+|\s*;\s*|,")
_GRADE_PREFIX = re.compile(
    r"^(руководител[ья] группы,\s*|тимлид,\s*|стажер-|"
    r"junior |middle |senior |lead |ведущий |младший |старший )",
    re.IGNORECASE,
)
_GRADE_FROM_TITLE = re.compile(
    r"^(?:"
    r"(?P<lead>руководител[ья] группы|тимлид|ведущий|lead)|"
    r"(?P<senior>senior|старший)|"
    r"(?P<middle>middle)|"
    r"(?P<junior>стажер-|junior|младший)"
    r")\b",
    re.IGNORECASE,
)
_ROLE_RULES = [
    ("systems", ("системный инженер",)),
    ("data_science", ("data scientist", "machine learning", "ml-инженер", "аналитик данных")),
    ("analyst", ("business analyst", "бизнес-аналитик", "системный аналитик", "системный/бизнес-аналитик")),
    ("devops", ("devops", "sre")),
    ("qa", ("qa", "тестировщик", "инженер по тестированию")),
    ("android", ("android",)),
    ("ios", ("ios",)),
    ("dotnet", (".net", "c#")),
    ("frontend", ("frontend", "react", "веб-разработчик")),
    ("golang", ("golang", "go-разработчик", "(go)")),
    ("java", ("java",)),
    ("python_backend", ("python",)),
]


def skill_set(text):
    """Вернуть набор навыков из одной строки.

    Args:
        text: Строка навыков. Пустая строка и None дают пустой набор.

    Returns:
        Набор непустых фрагментов в нижнем регистре.
        Разделители: запятая, вертикальная черта и « / ».
    """
    if pd.isna(text) or not str(text).strip():
        return set()
    parts = _SKILL_SEP.split(str(text).strip())
    return {part.strip().casefold() for part in parts if part.strip()}


def salary_gap(desired, band_low, band_high):
    """Вернуть, на сколько рублей желаемая зарплата вне вилки.

    Args:
        desired: Желаемая зарплата в рублях. Пустое значение допустимо.
        band_low: Нижняя граница вилки в рублях. Пустое значение допустимо.
        band_high: Верхняя граница вилки в рублях. Пустое значение допустимо.

    Returns:
        0, если сумма внутри известных границ. Отрицательное число,
        если сумма ниже нижней границы. Положительное, если выше верхней.
        Пустое значение, если нет суммы или нет ни одной границы.
    """
    if pd.isna(desired) or (pd.isna(band_low) and pd.isna(band_high)):
        return pd.NA
    if pd.notna(band_low) and desired < band_low:
        return desired - band_low
    if pd.notna(band_high) and desired > band_high:
        return desired - band_high
    return 0


def position_to_spec(title):
    """Вернуть код специализации по названию должности.

    Args:
        title: Должность кандидата. None остаётся пустым.

    Returns:
        Один из кодов вакансии либо None, если роль не распознана.
        Грейд из названия отбрасывается.
    """
    if pd.isna(title):
        return None
    stem = str(title).strip()
    while True:
        cleaned = _GRADE_PREFIX.sub("", stem).strip()
        if cleaned == stem:
            break
        stem = cleaned
    stem = stem.casefold()
    for spec, keys in _ROLE_RULES:
        if any(key in stem for key in keys):
            return spec
    return None


def grade_from_position(title):
    """Вернуть грейд из начала должности.

    Args:
        title: Должность кандидата. None остаётся пустым.

    Returns:
        1 Junior, 2 Middle, 3 Senior, 4 Lead либо пусто,
        если должность не начинается с грейда.
    """
    if pd.isna(title):
        return pd.NA
    match = _GRADE_FROM_TITLE.match(str(title).strip())
    if match is None:
        return pd.NA
    if match.group("lead"):
        return 4
    if match.group("senior"):
        return 3
    if match.group("middle"):
        return 2
    return 1


def json_value(value):
    """Привести ячейку к числу, строке или None для JSON.

    Args:
        value: Значение из таблицы или вклада SHAP.

    Returns:
        None для пустой ячейки, int или float для числа, иначе строка.
    """
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer():
            return int(number)
        return number
    return value if isinstance(value, (int, str)) else str(value)


def _map_ordinal(series, mapping):
    """Перевести подписи шкалы в числа. Пустое остаётся пустым."""
    return series.str.strip().map(mapping).astype("Int64")


def _coverage(left_sets, right_sets):
    """Доля пересечения. Пустой список вакансии даёт пустое значение."""
    values = []
    for left, right in zip(left_sets, right_sets):
        values.append(len(left & right) / len(right) if right else pd.NA)
    return values


def check_columns(frame, required, filename):
    """Проверить, что в файле есть колонки курса.

    Args:
        frame: Прочитанная таблица.
        required: Ожидаемые имена колонок.
        filename: Имя файла для текста ошибки.

    Returns:
        Та же таблица.

    Raises:
        ValueError: Если не хватает колонки из формата курса.
    """
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{filename}: нет колонок {', '.join(missing)}")
    return frame


def read_three(candidates, vacancies, applications):
    """Прочитать три таблицы и проверить шапки.

    Args:
        candidates: Путь, буфер или уже готовая таблица соискателей.
        vacancies: Путь, буфер или таблица вакансий.
        applications: Путь, буфер или таблица заявок.

    Returns:
        Три таблицы в порядке соискатели, вакансии, заявки.
    """
    cand = candidates if isinstance(candidates, pd.DataFrame) else pd.read_csv(candidates)
    vac = vacancies if isinstance(vacancies, pd.DataFrame) else pd.read_csv(vacancies)
    app = applications if isinstance(applications, pd.DataFrame) else pd.read_csv(applications)
    check_columns(cand, CANDIDATE_COLUMNS, "candidates.csv")
    check_columns(vac, VACANCY_COLUMNS, "vacancies.csv")
    check_columns(app, APPLICATION_COLUMNS, "applications.csv")
    return cand, vac, app


def merge_tables(applications, candidates, vacancies):
    """Склеить заявку с соискателем и вакансией.

    Args:
        applications: Заявки.
        candidates: Соискатели.
        vacancies: Вакансии.

    Returns:
        Таблица заявок. Общий столбец city становится city_cand и city_vac.
        Строки с пустыми полями не удаляются.
    """
    frame = applications.merge(candidates, on="candidate_id", how="left")
    return frame.merge(vacancies, on="vacancy_id", how="left", suffixes=("_cand", "_vac"))


def build_features(frame):
    """Посчитать признаки заявки до разреза.

    Пустые months_above_required и salary_gap_rub нулём не заполняются.
    Зарплата ниже 1 000 умножается на 1 000, выше 1 000 000 делится на 12.

    Args:
        frame: Склеенная таблица заявок.

    Returns:
        Копия с признаками модели и полями карточки.
    """
    df = frame.copy()
    df["grade_self_reported_ord"] = _map_ordinal(df["grade_self_reported"], GRADE_MAP)
    df["grade_ord"] = _map_ordinal(df["grade"], GRADE_MAP)
    df["english_level_ord"] = _map_ordinal(df["english_level"], ENGLISH_MAP)
    df["english_required_ord"] = _map_ordinal(df["english_required"], ENGLISH_MAP)
    df["education_level_ord"] = _map_ordinal(df["education_level"], EDUCATION_MAP)

    from_title = df["current_position"].map(grade_from_position)
    missing_grade = df["grade_self_reported_ord"].isna()
    df.loc[missing_grade, "grade_self_reported_ord"] = from_title[missing_grade].astype("Int64")

    for column in ("city_cand", "city_vac"):
        df[column + "_norm"] = df[column].str.strip().replace(CITY_ALIAS)
    df["same_city"] = (df["city_cand_norm"] == df["city_vac_norm"]).astype("int8")

    cover = df["cover_letter"] if "cover_letter" in df.columns else pd.Series("", index=df.index)
    df["has_cover_letter"] = cover.fillna("").str.strip().ne("").astype("int8")
    df["has_github"] = df["github_url"].fillna("").str.strip().ne("").astype("int8")

    both_format = df["desired_format"].notna() & df["work_format"].notna()
    df["same_format"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    df.loc[both_format, "same_format"] = (
        df.loc[both_format, "desired_format"].str.strip() == df.loc[both_format, "work_format"].str.strip()
    ).astype("Int8")

    df["role_spec"] = df["current_position"].map(position_to_spec)
    both_role = df["role_spec"].notna() & df["specialization"].notna()
    df["same_role"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    df.loc[both_role, "same_role"] = (df.loc[both_role, "role_spec"] == df.loc[both_role, "specialization"]).astype("Int8")

    cand_skills = df["skills"].map(skill_set)
    required = df["required_skills"].map(skill_set)
    nice = df["nice_to_have_skills"].map(skill_set)
    df["required_coverage"] = _coverage(cand_skills, required)
    df["nice_coverage"] = _coverage(cand_skills, nice)
    df["skills_jaccard"] = [
        len(left & right) / len(left | right) if right else pd.NA
        for left, right in zip(cand_skills, required)
    ]
    df["months_above_required"] = df["experience_months"] - df["min_experience_years"] * 12
    df["desired_salary_rub"] = df["desired_salary"] * df["salary_currency"].map(RUB_PER_UNIT)
    low_salary = df["desired_salary_rub"] < 1_000
    high_salary = df["desired_salary_rub"] > HIGH_SALARY
    df.loc[low_salary, "desired_salary_rub"] = df.loc[low_salary, "desired_salary_rub"] * 1_000
    df.loc[high_salary, "desired_salary_rub"] = df.loc[high_salary, "desired_salary_rub"] / 12
    band_low = df["salary_from"] * 1000
    band_high = df["salary_to"] * 1000
    df["salary_gap_rub"] = [
        salary_gap(desired, low_edge, high_edge)
        for desired, low_edge, high_edge in zip(df["desired_salary_rub"], band_low, band_high)
    ]
    for column in ("required_coverage", "nice_coverage", "skills_jaccard", "salary_gap_rub"):
        df[column] = pd.to_numeric(df[column])
    return df


def candidate_catalog(candidates):
    """Собрать список соискателей для поиска на вкладке пары.

    Args:
        candidates: Таблица соискателей.

    Returns:
        Таблица с id, специализацией, уровнем и зарплатой в тысячах рублей.
    """
    view = candidates.copy()
    stated = _map_ordinal(view["grade_self_reported"], GRADE_MAP)
    from_title = view["current_position"].map(grade_from_position)
    level = stated.copy()
    level = level.fillna(from_title)
    rub = view["desired_salary"] * view["salary_currency"].map(RUB_PER_UNIT)
    rub = rub.mask(rub < 1_000, rub * 1_000)
    rub = rub.mask(rub > HIGH_SALARY, rub / 12)
    return pd.DataFrame({
        "candidate_id": view["candidate_id"],
        "current_position": view["current_position"],
        "specialization": view["current_position"].map(position_to_spec),
        "level": level.map(GRADE_LABEL),
        "salary_thousand": rub / 1000,
        "city": view["city"],
    })


def vacancy_catalog(vacancies):
    """Собрать список вакансий для поиска на вкладке пары.

    Args:
        vacancies: Таблица вакансий.

    Returns:
        Таблица с id, специализацией, уровнем и границами вилки в тысячах рублей.
    """
    view = vacancies.copy()
    return pd.DataFrame({
        "vacancy_id": view["vacancy_id"],
        "title": view["title"],
        "specialization": view["specialization"],
        "level": view["grade"],
        "salary_from": pd.to_numeric(view["salary_from"]),
        "salary_to": pd.to_numeric(view["salary_to"]),
        "city": view["city"],
    })


class GradeMedianImputer(BaseEstimator, TransformerMixin):
    """Заполнить стаж и желаемую зарплату медианой грейда.

    Медианы считаются по train. Если у строки грейд пустой или такого
    грейда в train не было, берётся общая медиана столбца.
    """

    def __init__(self, cols=("experience_months", "desired_salary_rub"), grade="grade_self_reported_ord"):
        """Запомнить столбцы, которые заполняются медианой грейда.

        Args:
            cols: Столбцы стажа и зарплаты.
            grade: Столбец грейда соискателя.
        """
        self.cols = cols
        self.grade = grade

    def fit(self, X, y=None):
        """Посчитать медианы по train.

        Args:
            X: Таблица признаков train.
            y: Не используется. Нужен для интерфейса sklearn.

        Returns:
            Обученный преобразователь.
        """
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = list(frame.columns)
        present = [column for column in self.cols if column in frame.columns]
        self.present_cols_ = present
        grade = pd.to_numeric(frame[self.grade], errors="coerce") if self.grade in frame.columns else None
        self.global_median_ = {}
        self.by_grade_ = {}
        for column in present:
            values = pd.to_numeric(frame[column], errors="coerce")
            self.global_median_[column] = values.median()
            if grade is not None:
                self.by_grade_[column] = values.groupby(grade).median()
        return self

    def transform(self, X):
        """Подставить медианы, не меняя остальные столбцы.

        Args:
            X: Таблица признаков той же структуры, что на fit.

        Returns:
            Копия таблицы. В столбцах стажа и зарплаты пустые значения заменены числами.
        Текстовые столбцы остаются строками.
        """
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        text = set(_text_columns(frame.columns))
        for column in frame.columns:
            if column not in text:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if self.grade not in frame.columns:
            for column in self.present_cols_:
                frame[column] = frame[column].fillna(float(self.global_median_[column]))
            return frame
        grade = frame[self.grade]
        for column in self.present_cols_:
            if column not in self.by_grade_:
                frame[column] = frame[column].fillna(float(self.global_median_[column]))
                continue
            by_grade = grade.map(self.by_grade_[column]).to_numpy(dtype="float64")
            by_grade = pd.Series(by_grade, index=frame.index)
            frame[column] = frame[column].fillna(by_grade).fillna(float(self.global_median_[column]))
        return frame


def _split_positions(frame, y, groups, seed, test_share, val_share):
    """Разбить людей на train, val и test.

    Args:
        frame: Матрица признаков.
        y: Целевая колонка.
        groups: candidate_id на каждой строке.
        seed: Зерно разреза.
        test_share: Доля людей в test.
        val_share: Доля людей в val от всех людей.

    Returns:
        Три массива позиций: train, val, test.
    """
    holdout = GroupShuffleSplit(n_splits=1, test_size=test_share, random_state=seed)
    train_val_pos, test_pos = next(holdout.split(frame, y, groups))
    inner_size = val_share / (1 - test_share)
    inner = GroupShuffleSplit(n_splits=1, test_size=inner_size, random_state=seed)
    train_rel, val_rel = next(inner.split(frame.iloc[train_val_pos], y.iloc[train_val_pos], groups.iloc[train_val_pos]))
    return train_val_pos[train_rel], train_val_pos[val_rel], test_pos


def _cosine_column(vectorizer, frame):
    """Посчитать косинус TF-IDF. Пустой вектор даёт 0.

    Args:
        vectorizer: Векторизатор, обученный на train.
        frame: Строки с resume_text и description.

    Returns:
        Массив косинусов в порядке frame.
    """
    resume = frame["resume_text"].fillna("")
    description = frame["description"].fillna("")
    left = vectorizer.transform(resume)
    right = vectorizer.transform(description)
    product = np.asarray(left.multiply(right).sum(axis=1)).ravel()
    left_norm = np.sqrt(np.asarray(left.multiply(left).sum(axis=1))).ravel()
    right_norm = np.sqrt(np.asarray(right.multiply(right).sum(axis=1))).ravel()
    denom = left_norm * right_norm
    cosine = np.zeros(len(frame), dtype=float)
    known = denom > 0
    cosine[known] = product[known] / denom[known]
    return cosine


EMBED_CACHE = Path(__file__).resolve().parents[1] / "code" / "resume_embed_cosine.pkl"


def _cached_embed(index):
    """Взять косинусы эмбеддингов из файла ноутбука.

    Args:
        index: Индекс строк текущего файла заявок.

    Returns:
        Series в порядке index, если файл есть и индекс совпал целиком.
        None, если файла нет или это другой набор строк.
    """
    if not EMBED_CACHE.is_file():
        return None
    saved = pd.read_pickle(EMBED_CACHE)["resume_embed_cosine"]
    if len(index) != len(saved) or not index.equals(saved.index):
        return None
    return saved


def _compute_embed(frame):
    """Посчитать косинус multilingual-e5-small между резюме и описанием.

    Args:
        frame: Строки с candidate_id, vacancy_id, resume_text и description.

    Returns:
        Массив косинусов. Пустое резюме даёт 0. Векторы нормированы,
        поэтому косинус — это скалярное произведение.

    Notes:
        Модель читается только с диска, без скачивания.
        Один и тот же candidate_id или vacancy_id кодируется один раз.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
    resume = frame["resume_text"].fillna("")
    description = frame["description"].fillna("")
    resume_cache = _encode_unique(model, frame["candidate_id"], resume)
    vacancy_cache = _encode_unique(model, frame["vacancy_id"], description)
    left = np.vstack([resume_cache[item] for item in frame["candidate_id"]])
    right = np.vstack([vacancy_cache[item] for item in frame["vacancy_id"]])
    cosine = (left * right).sum(axis=1).astype(float)
    cosine = cosine.copy()
    cosine[resume.eq("").to_numpy()] = 0
    return cosine


def _encode_unique(model, ids, texts):
    """Закодировать каждый id один раз.

    Args:
        model: Загруженный SentenceTransformer.
        ids: Идентификаторы в порядке строк.
        texts: Тексты в том же порядке.

    Returns:
        Словарь id → нормированный вектор.
    """
    pending_ids = []
    pending_texts = []
    seen = set()
    for item_id, text in zip(ids, texts):
        if item_id in seen:
            continue
        seen.add(item_id)
        pending_ids.append(item_id)
        pending_texts.append("" if pd.isna(text) else str(text))
    encoded = model.encode(
        ["query: " + text for text in pending_texts],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    )
    return {item_id: vector for item_id, vector in zip(pending_ids, encoded)}


def attach_embed(frame, compute):
    """Добавить колонку близости по эмбеддингу.

    Args:
        frame: Таблица заявок с текстами резюме и вакансии.
        compute: Считать векторы, если готового файла нет.
            Если False и файл не подошёл, колонка не добавляется.

    Returns:
        Исходный frame, если колонку не из чего взять.
        Иначе копия с resume_embed_cosine.
    """
    cached = _cached_embed(frame.index)
    if cached is not None:
        out = frame.copy()
        out["resume_embed_cosine"] = cached.to_numpy(dtype=float)
        return out
    if not compute:
        return frame
    out = frame.copy()
    out["resume_embed_cosine"] = _compute_embed(out)
    return out


def _ensure_embed(frame, columns):
    """Дописать эмбеддинг, если модель его ждёт, а в строке его нет.

    Args:
        frame: Одна или несколько собранных пар.
        columns: Столбцы CatBoost.

    Returns:
        frame с колонкой, если она входит в columns.
    """
    if "resume_embed_cosine" not in columns or "resume_embed_cosine" in frame.columns:
        return frame
    return attach_embed(frame, compute=True)


def _threshold(y_true, proba):
    """Выбрать порог по максимуму F1.

    Args:
        y_true: Метки val.
        proba: Вероятности val.

    Returns:
        Порог из сетки 0,05–0,95 с шагом 0,01.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y_true, proba >= threshold) for threshold in grid]
    return float(grid[int(np.argmax(scores))])


def _binary_metrics(y_true, proba, threshold):
    """Посчитать метрики одной модели на test.

    Args:
        y_true: Метки test.
        proba: Вероятности test.
        threshold: Порог, выбранный на val.

    Returns:
        Словарь с порогом, ROC-AUC, F1, precision, recall и матрицей ошибок.
    """
    pred = proba >= threshold
    fpr, tpr, _ = roc_curve(y_true, proba)
    matrix = confusion_matrix(y_true, pred)
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "fpr": fpr,
        "tpr": tpr,
        "cm": matrix,
    }


def _text_columns(columns):
    """Вернуть текстовые столбцы из переданного списка.

    Args:
        columns: Имена столбцов модели.

    Returns:
        education_field и категориальные столбцы из LOCKED_OUT,
        которые есть в columns. Числовой graduation_year не входит.

    Examples:
        >>> _text_columns(["experience_months", "gender", "graduation_year", "education_field"])
        ['education_field', 'gender']
    """
    ordered = ["education_field"] + list(LOCKED_CATS)
    return [name for name in ordered if name in columns]


def _logreg_pipeline(columns):
    """Собрать пайплайн логистической регрессии по включённым столбцам.

    Args:
        columns: Столбцы, которые входят в модель.

    Returns:
        Пайплайн с медианой грейда, масштабом и логистической регрессией.
        Текстовые столбцы кодируются one-hot.
    """
    text_columns = _text_columns(columns)
    numeric = [column for column in MEDIAN_COLS if column in columns]
    extra = [
        column for column in columns
        if column not in numeric and column not in text_columns and column != "relocation_ready"
    ]
    numeric = numeric + extra
    transformers = []
    if numeric:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if "relocation_ready" in columns:
        transformers.append((
            "reloc",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
                ("scaler", StandardScaler()),
            ]),
            ["relocation_ready"],
        ))
    if text_columns:
        transformers.append((
            "field",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="не указано")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            text_columns,
        ))
    grade_cols = tuple(column for column in ("experience_months", "desired_salary_rub") if column in columns)
    return Pipeline([
        ("grade_median", GradeMedianImputer(cols=grade_cols or ("experience_months",))),
        ("preprocess", ColumnTransformer(transformers=transformers, remainder="drop")),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
    ])


def _cb_frame(frame, columns):
    """Подготовить копию для CatBoost.

    Args:
        frame: Кусок train, val или test.
        columns: Столбцы модели.

    Returns:
        Копия. Числа приведены к numeric. Пустые текстовые столбцы заменены
        на «не указано» только в этой копии.

    Examples:
        >>> sample = pd.DataFrame({"gender": ["М", None], "graduation_year": [2020, None]})
        >>> ready = _cb_frame(sample, ["gender", "graduation_year"])
        >>> ready["gender"].tolist()
        ['М', 'не указано']
    """
    out = frame.loc[:, columns].copy()
    text = set(_text_columns(out.columns))
    for column in out.columns:
        if column in text:
            out[column] = out[column].fillna("не указано").astype(str)
        else:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _shap_factors(model, row, cat_features, limit=5):
    """Взять крупнейшие вклады SHAP одной строки.

    Args:
        model: Обученный CatBoost.
        row: Одна строка признаков.
        cat_features: Категориальные столбцы.
        limit: Сколько вкладов оставить.

    Returns:
        Список словарей признак, значение, shap, направление.
        Последний столбец ShapValues — базовое значение, в список не входит.
    """
    raw = model.get_feature_importance(Pool(row, cat_features=cat_features or None), type="ShapValues")
    contrib = pd.Series(raw[0, :-1], index=row.columns)
    factors = []
    for feature in contrib.abs().sort_values(ascending=False).head(limit).index:
        shap_value = round(float(contrib[feature]), 4)
        if shap_value > 0:
            direction = "к прохождению"
        elif shap_value < 0:
            direction = "к отказу"
        else:
            direction = "ноль"
        factors.append({
            "признак": FEATURE_LABELS.get(feature, feature),
            "значение": json_value(row.iloc[0][feature]),
            "shap": shap_value,
            "направление": direction,
        })
    return factors


def _card_from_row(source, score, threshold, factors):
    """Собрать карточку пары.

    Args:
        source: Строка склеенной таблицы.
        score: Вероятность CatBoost.
        threshold: Порог с val.
        factors: Вклады SHAP.

    Returns:
        Словарь резюме, вакансия и модель.
    """
    passed = source["passed_screening"] if "passed_screening" in source.index else pd.NA
    application_id = source["application_id"] if "application_id" in source.index else None
    return {
        "application_id": None if pd.isna(application_id) else application_id,
        "candidate_id": source["candidate_id"],
        "vacancy_id": source["vacancy_id"],
        "резюме": {
            "должность": json_value(source["current_position"]),
            "специализация": json_value(source["role_spec"]),
            "грейд": json_value(source["grade_self_reported"]),
            "опыт_месяцев": json_value(source["experience_months"]),
            "город": json_value(source["city_cand"]),
            "формат": json_value(source["desired_format"]),
            "английский": json_value(source["english_level"]),
            "переезд": json_value(source["relocation_ready"]),
            "навыки": json_value(source["skills"]),
            "зарплата_руб": json_value(source["desired_salary_rub"]),
            "описание": json_value(source["resume_text"]),
        },
        "вакансия": {
            "должность": json_value(source["title"]),
            "специализация": json_value(source["specialization"]),
            "грейд": json_value(source["grade"]),
            "город": json_value(source["city_vac"]),
            "формат": json_value(source["work_format"]),
            "английский": json_value(source["english_required"]),
            "навыки": json_value(source["required_skills"]),
            "опыт_лет": json_value(source["min_experience_years"]),
            "вилка_от_тыс": json_value(source["salary_from"]),
            "вилка_до_тыс": json_value(source["salary_to"]),
            "описание": json_value(source["description"]),
        },
        "модель": {
            "score": round(float(score), 3),
            "threshold": float(threshold),
            "decision": "прошёл" if score >= threshold else "отказ",
            "passed_screening": None if pd.isna(passed) else int(passed),
            "вклады": factors,
        },
        "_source_index": source.name,
    }


def train_models(candidates, vacancies, applications, settings):
    """Обучить логистическую регрессию и CatBoost.

    Args:
        candidates: Таблица соискателей.
        vacancies: Таблица вакансий.
        applications: Таблица заявок.
        settings: seed, train_share, val_share, test_share и excluded.

    Returns:
        Словарь с моделью CatBoost, метриками, средним |SHAP| и таблицей признаков.
        Ключ logreg_error непустой, если логистическая регрессия не обучилась
        или не взяла текстовый столбец, у которого на train больше
        LOGREG_MAX_LEVELS разных значений. CatBoost такой столбец берёт.
        Признаки из LOCKED_OUT входят только когда их нет в excluded.

    Raises:
        ValueError: Если не осталось признаков или в train только один класс.
    """
    excluded = set(settings["excluded"])
    logreg_error = ""
    seed = int(settings["seed"])
    frame = attach_embed(
        build_features(merge_tables(applications, candidates, vacancies)),
        compute="resume_embed_cosine" not in excluded,
    )
    y = frame["passed_screening"].astype(int)
    groups = frame["candidate_id"]
    model_frame = frame[MODEL_COLS].copy()
    train_pos, val_pos, test_pos = _split_positions(
        model_frame, y, groups, seed, settings["test_share"], settings["val_share"],
    )
    parts = {}
    for name, pos in ("train", train_pos), ("val", val_pos), ("test", test_pos):
        parts[name] = model_frame.iloc[pos].copy()
    y_parts = {name: y.iloc[pos] for name, pos in (("train", train_pos), ("val", val_pos), ("test", test_pos))}

    vectorizer = None
    if "resume_cosine" not in excluded:
        resume_train = frame.loc[parts["train"].index, "resume_text"].fillna("")
        desc_train = frame.loc[parts["train"].index, "description"].fillna("")
        vectorizer = TfidfVectorizer()
        vectorizer.fit(pd.concat([resume_train, desc_train], ignore_index=True))
        frame["resume_cosine"] = _cosine_column(vectorizer, frame)
        for name in parts:
            parts[name] = parts[name].copy()
            parts[name]["resume_cosine"] = frame.loc[parts[name].index, "resume_cosine"].to_numpy()

    if "resume_embed_cosine" in frame.columns:
        for name in parts:
            parts[name] = parts[name].copy()
            parts[name]["resume_embed_cosine"] = frame.loc[parts[name].index, "resume_embed_cosine"].to_numpy()

    for column in LOCKED_OUT:
        if column in excluded or column not in frame.columns:
            continue
        for name in parts:
            parts[name] = parts[name].copy()
            parts[name][column] = frame.loc[parts[name].index, column].to_numpy()

    optional = ["resume_cosine", "resume_embed_cosine"] + list(LOCKED_OUT)
    cb_columns = [
        column for column in list(MODEL_COLS) + optional
        if column not in excluded and column in parts["train"].columns
    ]
    log_columns = []
    skipped = []
    for column in cb_columns:
        wide = column in LOCKED_CATS and parts["train"][column].nunique(dropna=True) > LOGREG_MAX_LEVELS
        if wide:
            skipped.append(column)
        else:
            log_columns.append(column)
    if skipped:
        names = ", ".join(FEATURE_LABELS.get(name, name) for name in skipped)
        note = "Логистическая регрессия не берёт признаки с большим числом значений: " + names + "."
        logreg_error = (logreg_error + " " + note).strip()
    if not cb_columns:
        raise ValueError(logreg_error or "Нет признаков. Верните хотя бы один в модель.")
    cat_features = _text_columns(cb_columns)
    cb = {name: _cb_frame(parts[name], cb_columns) for name in parts}

    if y_parts["train"].nunique() < 2:
        raise ValueError("В train только один класс. Смените seed или доли разреза.")
    metrics = {}
    baseline = None
    try:
        baseline = _logreg_pipeline(log_columns)
        baseline.fit(parts["train"][log_columns], y_parts["train"])
        base_val = baseline.predict_proba(parts["val"][log_columns])[:, 1]
        base_test = baseline.predict_proba(parts["test"][log_columns])[:, 1]
        base_threshold = _threshold(y_parts["val"], base_val)
        metrics["Логистическая регрессия"] = _binary_metrics(y_parts["test"], base_test, base_threshold)
    except Exception as error:
        baseline = None
        detail = str(error).strip() or error.__class__.__name__
        logreg_error = (logreg_error + " " + detail).strip()

    pos_weight = float((y_parts["train"] == 0).sum() / (y_parts["train"] == 1).sum())
    catboost = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        scale_pos_weight=pos_weight,
        random_seed=seed,
        early_stopping_rounds=50,
        use_best_model=True,
        allow_writing_files=False,
        verbose=False,
    )
    catboost.fit(cb["train"], y_parts["train"], cat_features=cat_features or None, eval_set=(cb["val"], y_parts["val"]))
    cb_val = catboost.predict_proba(cb["val"])[:, 1]
    cb_test = catboost.predict_proba(cb["test"])[:, 1]
    cb_threshold = _threshold(y_parts["val"], cb_val)
    metrics["CatBoost"] = _binary_metrics(y_parts["test"], cb_test, cb_threshold)

    pool = Pool(cb["test"], cat_features=cat_features or None)
    shap_matrix = catboost.get_feature_importance(pool, type="ShapValues")
    mean_abs = pd.Series(np.abs(shap_matrix[:, :-1]).mean(axis=0), index=cb_columns).sort_values(ascending=False)

    split_rows = []
    n_rows = len(frame)
    n_people = groups.nunique()
    for name, pos in ("train", train_pos), ("val", val_pos), ("test", test_pos):
        people = groups.iloc[pos]
        split_rows.append({
            "часть": name,
            "строк": int(len(pos)),
            "доля строк": len(pos) / n_rows,
            "людей": int(people.nunique()),
            "доля людей": people.nunique() / n_people,
            "доля прохождений": float(y.iloc[pos].mean()),
        })
    return {
        "frame": frame,
        "candidates": candidates,
        "vacancies": vacancies,
        "vectorizer": vectorizer,
        "model": catboost,
        "baseline": baseline,
        "cb_columns": cb_columns,
        "log_columns": log_columns,
        "cat_features": cat_features,
        "threshold": cb_threshold,
        "excluded": sorted(excluded),
        "seed": seed,
        "split": split_rows,
        "logreg_error": logreg_error,
        "loaded": {
            "candidates": int(len(candidates)),
            "vacancies": int(len(vacancies)),
            "applications": int(len(applications)),
        },
        "metrics": metrics,
        "shap_mean": mean_abs,
        "positive_weight": pos_weight,
        "best_iteration": int(catboost.best_iteration_),
    }


def _lookup_row(result, candidate_id, vacancy_id):
    """Найти первую заявку пары в обученной таблице.

    Args:
        result: Результат train_models.
        candidate_id: Id соискателя.
        vacancy_id: Id вакансии.

    Returns:
        Индекс строки или None, если такой заявки нет.
    """
    frame = result["frame"]
    found = frame.index[(frame["candidate_id"] == candidate_id) & (frame["vacancy_id"] == vacancy_id)]
    if len(found) == 0:
        return None
    return found[0]


def _synthetic_source(result, candidate_id, vacancy_id):
    """Собрать признаки пары, которой нет среди заявок.

    Args:
        result: Результат train_models.
        candidate_id: Id соискателя.
        vacancy_id: Id вакансии.

    Returns:
        Одна строка с теми же признаками, что у заявки.
        У пары без заявки идентификатор рекрутера, комментарий и дата
        техинтервью пустые.

    Raises:
        ValueError: Если id нет в загруженных таблицах.
    """
    candidates = result["candidates"]
    vacancies = result["vacancies"]
    cand = candidates[candidates["candidate_id"] == candidate_id]
    vac = vacancies[vacancies["vacancy_id"] == vacancy_id]
    if cand.empty or vac.empty:
        raise ValueError("Такого соискателя или вакансии нет в загруженных файлах")
    application = pd.DataFrame([{
        "application_id": None,
        "candidate_id": candidate_id,
        "vacancy_id": vacancy_id,
        "recruiter_id": pd.NA,
        "cover_letter": "",
        "recruiter_comment": pd.NA,
        "tech_interview_date": pd.NA,
        "passed_screening": pd.NA,
    }])
    source = build_features(merge_tables(application, cand, vacancies))
    if result["vectorizer"] is not None:
        source = source.copy()
        source["resume_cosine"] = _cosine_column(result["vectorizer"], source)
    source = _ensure_embed(source, result["cb_columns"])
    return source.iloc[0]


def score_pair(result, candidate_id, vacancy_id):
    """Посчитать скор CatBoost и карточку пары.

    Если заявка уже есть в файле, берётся её строка признаков.
    Иначе строка собирается из соискателя и вакансии тем же векторизатором.

    Args:
        result: Результат train_models.
        candidate_id: Id соискателя.
        vacancy_id: Id вакансии.

    Returns:
        Карточка со скором, решением и пятью вкладами SHAP.

    Raises:
        ValueError: Если id нет в загруженных таблицах.
    """
    index = _lookup_row(result, candidate_id, vacancy_id)
    if index is None:
        source = _synthetic_source(result, candidate_id, vacancy_id)
    else:
        source = result["frame"].loc[index]
    row = _cb_frame(pd.DataFrame([source]), result["cb_columns"])
    score = float(result["model"].predict_proba(row)[0, 1])
    factors = _shap_factors(result["model"], row, result["cat_features"], limit=5)
    card = _card_from_row(source, score, result["threshold"], factors)
    card["_row"] = row
    card["_source"] = source
    return card


def top_k_for_vacancy(result, vacancy_id, k=5):
    """Найти соискателей с наибольшим скором на вакансию.

    Считаются все соискатели загруженной таблицы. Если человек уже откликался,
    берётся его заявка. Иначе признаки собираются заново.

    Args:
        result: Результат train_models.
        vacancy_id: Id вакансии.
        k: Сколько соискателей вернуть.

    Returns:
        Список словарей candidate_id, должность и score.

    Raises:
        ValueError: Если вакансии нет в файле.
    """
    vacancies = result["vacancies"]
    if vacancy_id not in set(vacancies["vacancy_id"]):
        raise ValueError("Такой вакансии нет в загруженных файлах")
    k = int(k)
    frame = result["frame"]
    existing = frame[frame["vacancy_id"] == vacancy_id]
    scores = {}
    if len(existing):
        rows = _cb_frame(existing, result["cb_columns"])
        proba = result["model"].predict_proba(rows)[:, 1]
        for candidate_id, score in zip(existing["candidate_id"], proba):
            scores[candidate_id] = max(scores.get(candidate_id, 0.0), float(score))
    known = set(scores)
    missing_ids = [item for item in result["candidates"]["candidate_id"] if item not in known]
    if missing_ids:
        cand = result["candidates"][result["candidates"]["candidate_id"].isin(missing_ids)]
        application = cand[["candidate_id"]].copy()
        application["vacancy_id"] = vacancy_id
        application["application_id"] = None
        application["recruiter_id"] = pd.NA
        application["cover_letter"] = ""
        application["recruiter_comment"] = pd.NA
        application["tech_interview_date"] = pd.NA
        application["passed_screening"] = pd.NA
        built = build_features(merge_tables(application, cand, vacancies))
        if result["vectorizer"] is not None:
            built = built.copy()
            built["resume_cosine"] = _cosine_column(result["vectorizer"], built)
        built = _ensure_embed(built, result["cb_columns"])
        rows = _cb_frame(built, result["cb_columns"])
        proba = result["model"].predict_proba(rows)[:, 1]
        for candidate_id, score in zip(built["candidate_id"], proba):
            scores[candidate_id] = float(score)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
    positions = result["candidates"].set_index("candidate_id")["current_position"]
    return [
        {
            "candidate_id": candidate_id,
            "должность": json_value(positions.get(candidate_id)),
            "score": round(score, 3),
            "decision": "прошёл" if score >= result["threshold"] else "отказ",
        }
        for candidate_id, score in ordered
    ]


def compare_pairs(result, candidate_a, candidate_b, vacancy_id):
    """Сравнить двух соискателей на одной вакансии.

    Args:
        result: Результат train_models.
        candidate_a: Id первого соискателя.
        candidate_b: Id второго соискателя.
        vacancy_id: Id вакансии.

    Returns:
        Две карточки без длинных текстов резюме.
    """
    cards = []
    for candidate_id in (candidate_a, candidate_b):
        card = score_pair(result, candidate_id, vacancy_id)
        card.pop("_row", None)
        card.pop("_source", None)
        card.pop("_source_index", None)
        card["резюме"].pop("описание", None)
        card["резюме"]["навыки"] = _clip(card["резюме"].get("навыки"), 180)
        card["вакансия"].pop("описание", None)
        cards.append(card)
    return {"вакансия": vacancy_id, "соискатели": cards}


def _clip(value, limit):
    """Обрезать длинный текст.

    Args:
        value: Текст или пустое значение.
        limit: Сколько символов оставить.

    Returns:
        Строка. Пустое значение даёт пустую строку.
    """
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _embed_text(source):
    """Отформатировать косинус эмбеддинга для таблицы пары.

    Args:
        source: Строка пары.

    Returns:
        Три знака после запятой или пустая строка, если колонки нет.
    """
    if "resume_embed_cosine" not in source.index:
        return ""
    value = source["resume_embed_cosine"]
    if pd.isna(value):
        return ""
    return f"{float(value):.3f}"


def comparison_rows(source):
    """Собрать строки сопоставления соискателя и вакансии.

    Args:
        source: Строка склеенной таблицы с признаками.

    Returns:
        Таблица с колонками поле, соискатель, вакансия, совпало.
    """
    def years(months):
        if pd.isna(months):
            return ""
        text = f"{float(months) / 12:.2f}".rstrip("0").rstrip(".")
        return text

    def scale(value, labels):
        if pd.isna(value):
            return ""
        return labels.get(int(value), str(int(value)))

    def same_text(left, right):
        if pd.isna(left) or pd.isna(right) or left == "" or right == "":
            return ""
        return "да" if str(left).casefold().strip() == str(right).casefold().strip() else "нет"

    def yes_no(flag):
        if pd.isna(flag):
            return ""
        return "да" if int(flag) == 1 else "нет"

    cand_years = "" if pd.isna(source["experience_months"]) else float(source["experience_months"]) / 12
    vac_years = source["min_experience_years"]
    if cand_years == "" or pd.isna(vac_years):
        experience_match = ""
    else:
        experience_match = "да" if cand_years >= float(vac_years) else "нет"
    grade_match = ""
    if pd.notna(source["grade_self_reported_ord"]) and pd.notna(source["grade_ord"]):
        grade_match = "да" if int(source["grade_self_reported_ord"]) == int(source["grade_ord"]) else "нет"
    english_match = ""
    if pd.notna(source["english_level_ord"]) and pd.notna(source["english_required_ord"]):
        english_match = "да" if int(source["english_level_ord"]) == int(source["english_required_ord"]) else "нет"
    if pd.isna(source["relocation_ready"]):
        relocation = "не указано"
    else:
        relocation = "да" if float(source["relocation_ready"]) == 1 else "нет"
    salary_left = "" if pd.isna(source["desired_salary_rub"]) else _trim_number(float(source["desired_salary_rub"]) / 1000)
    salary_right = ""
    if pd.notna(source["salary_from"]) or pd.notna(source["salary_to"]):
        low = "" if pd.isna(source["salary_from"]) else _trim_number(source["salary_from"])
        high = "" if pd.isna(source["salary_to"]) else _trim_number(source["salary_to"])
        salary_right = f"{low}–{high}"
    if pd.isna(source["salary_gap_rub"]):
        salary_match = ""
    else:
        salary_match = "да" if float(source["salary_gap_rub"]) == 0 else "нет"
    rows = [
        ("описание", _clip(source["resume_text"], 300), _clip(source["description"], 300), ""),
        ("близость по эмбеддингу", _embed_text(source), "", ""),
        ("должность", json_value(source["current_position"]) or "", json_value(source["title"]) or "", same_text(source["current_position"], source["title"])),
        ("специализация", json_value(source["role_spec"]) or "", json_value(source["specialization"]) or "", same_text(source["role_spec"], source["specialization"])),
        ("грейд", json_value(source["grade_self_reported"]) or "", json_value(source["grade"]) or "", same_text(source["grade_self_reported"], source["grade"])),
        ("грейд, шкала", scale(source["grade_self_reported_ord"], GRADE_LABEL), scale(source["grade_ord"], GRADE_LABEL), grade_match),
        ("опыт, лет", years(source["experience_months"]), _trim_number(vac_years) if pd.notna(vac_years) else "", experience_match),
        ("город", json_value(source["city_cand"]) or "", json_value(source["city_vac"]) or "", yes_no(source["same_city"])),
        ("формат", json_value(source["desired_format"]) or "", json_value(source["work_format"]) or "", yes_no(source["same_format"])),
        ("английский", json_value(source["english_level"]) or "", json_value(source["english_required"]) or "", same_text(source["english_level"], source["english_required"])),
        ("английский, шкала", scale(source["english_level_ord"], ENGLISH_LABEL), scale(source["english_required_ord"], ENGLISH_LABEL), english_match),
        ("готовность к переезду", relocation, "", ""),
        ("навыки", _clip(source["skills"], 180), _clip(source["required_skills"], 180), ""),
        ("зарплата, тыс. руб.", salary_left, salary_right, salary_match),
    ]
    table = pd.DataFrame(rows, columns=["поле", "соискатель", "вакансия", "совпало"])
    return table.astype(str)


def _trim_number(value):
    """Убрать хвостовые нули у числа.

    Args:
        value: Число.

    Returns:
        Короткая строка.
    """
    if pd.isna(value):
        return ""
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def numbers_of(text):
    """Достать числа из текста.

    Args:
        text: Строка объяснения или JSON.

    Returns:
        Список float. Запятая читается как десятичный разделитель.
    """
    found = re.findall(r"-?\d+(?:[.,]\d+)?", str(text))
    return [float(item.replace(",", ".")) for item in found]


def missing_numbers(text, payload):
    """Найти числа текста, которых нет в JSON.

    Args:
        text: Ответ модели.
        payload: Объект, в котором числа разрешены.

    Returns:
        Список чисел, которых нет в JSON.
    """
    source = numbers_of(json.dumps(payload, ensure_ascii=False))
    missing = []
    for value in numbers_of(text):
        if not any(abs(value - known) < 1e-4 for known in source):
            missing.append(value)
    return missing
