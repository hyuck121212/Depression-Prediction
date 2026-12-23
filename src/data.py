"""학습 데이터와 설문 데이터의 열 정의, 변환 규칙, 검증."""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["나이", "슬픈 것을 느낌", "가족들에게 짜증을 냄", "불면증", "집중을 잘 못함",
            "과식 또는 적은 식욕", "죄책감", "가족과의 문제", "자살 시도"]
# 2023년 연구에서 "우울증"으로 이름 붙인 열. 원자료에서는 "Feeling anxious" 응답이다.
TARGET = "우울증"

# Kaggle 원자료 열 -> (2023년 열 이름, 응답 부호화). 빈 응답("")도 당시 부호화를 그대로 따른다.
KAGGLE_CODING = {
    "Age": ("나이", {"25-30": 6, "30-35": 7, "35-40": 8, "40-45": 9, "45-50": 10}),
    "Feeling sad or Tearful": ("슬픈 것을 느낌", {"No": 0, "Yes": 1, "Sometimes": 2}),
    "Irritable towards baby & partner": (
        "가족들에게 짜증을 냄", {"No": 0, "Yes": 1, "Sometimes": 2, "": 2}),
    "Trouble sleeping at night": ("불면증", {"No": 0, "Yes": 1, "Two or more days a week": 2}),
    "Problems concentrating or making decision": (
        "집중을 잘 못함", {"No": 0, "Yes": 1, "Often": 2, "": 2}),
    "Overeating or loss of appetite": (
        "과식 또는 적은 식욕", {"No": 0, "Yes": 1, "Not at all": 2}),
    "Feeling of guilt": ("죄책감", {"No": 0, "Yes": 1, "Maybe": 2, "": 2}),
    "Problems of bonding with baby": ("가족과의 문제", {"No": 0, "Yes": 1, "Sometimes": 2}),
    "Suicide attempt": ("자살 시도", {"No": 0, "Yes": 1, "Not interested to say": 0}),
    "Feeling anxious": (TARGET, {"No": 0, "Yes": 1}),
}

SURVEY_CODING = {"아니오": 0, "네": 1, "가끔": 2}


def convert_kaggle(raw):
    """Kaggle 원자료를 2023년 연구에서 사용한 숫자 표로 변환한다 (타임스탬프 제외)."""
    missing = set(KAGGLE_CODING) - set(raw.columns)
    if missing:
        raise ValueError(f"Kaggle 원자료의 열이 다릅니다: {sorted(missing)}")
    out = {}
    for column, (name, coding) in KAGGLE_CODING.items():
        values = raw[column].fillna("").astype(str).str.strip()
        unknown = set(values) - set(coding)
        if unknown:
            raise ValueError(f"{column}: 정의되지 않은 응답 {sorted(unknown)}")
        out[name] = values.map(coding).astype(int)
    return pd.DataFrame(out)[FEATURES + [TARGET]]


def load_frame(frame):
    """열 구성을 검증하고 (입력, 목표, 동일 입력 조합 그룹)을 돌려준다."""
    if frame.columns.duplicated().any() or set(frame.columns) != set(FEATURES + [TARGET]):
        raise ValueError("지정된 10개 열만 허용합니다")
    x = frame[FEATURES].apply(lambda col: pd.to_numeric(col, errors="raise"))
    y = pd.to_numeric(frame[TARGET], errors="raise")
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("목표 열은 0과 1을 모두 포함해야 합니다")
    if np.isinf(x.to_numpy(dtype=float)).any():
        raise ValueError("무한대 값이 있습니다")
    # 응답자 ID가 없으므로 같은 입력 조합을 하나의 그룹으로 본다.
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    return x, y.astype(int), groups


def load_training(path, encoding="cp949"):
    return load_frame(pd.read_csv(Path(path), encoding=encoding))


def load_survey(path):
    """설문 CSV를 모델 입력으로 바꾼다. 반환값: (입력 표, 완전히 동일한 행의 중복 표시)."""
    raw = pd.read_csv(Path(path), encoding="utf-8-sig", dtype=str)
    if raw.shape[1] != len(FEATURES) + 1:
        raise ValueError("설문은 타임스탬프와 9개 문항으로 구성되어야 합니다")
    repeated = raw.duplicated().to_numpy()
    answers = raw.iloc[:, 1:].copy()
    answers.columns = FEATURES
    for name in FEATURES[1:]:
        # 응답 값 자체는 오류 메시지에 담지 않는다.
        if not answers[name].isin(SURVEY_CODING).all():
            raise ValueError(f"{name}: 네/아니오/가끔 이외의 응답이 있습니다")
        answers[name] = answers[name].map(SURVEY_CODING)
    answers["나이"] = pd.to_numeric(answers["나이"], errors="raise")
    return answers.astype(int), repeated
