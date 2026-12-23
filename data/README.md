# 데이터

이 폴더의 실제 데이터는 Git에 포함하지 않습니다.

## 학습 데이터: `data/train.csv`

공개 자료인 Kaggle [Postpartum Depression](https://www.kaggle.com/datasets/parvezalmuqtadir2348/postpartum-depression)을 숫자로 변환한 1,503행 × 10열 표입니다 (cp949). 저장소 최상위 폴더에서 다음 명령으로 만듭니다.

```bash
python -m src.prepare_data
```

직접 내려받은 ZIP이나 CSV가 있으면 `--source 파일경로`로 지정합니다. 이용 조건은 Kaggle 페이지에서 확인해 주세요.

변환 규칙은 2023년에 사용한 CSV와 원자료를 1,503행 모두 순서대로 대조해 확인했고, 코드는 `src/data.py`의 `KAGGLE_CODING`에 있습니다.

| 2023년 열 이름 | Kaggle 원자료 열 | 0 | 1 | 2 |
|---|---|---|---|---|
| 나이 | Age | 6~10 코드: 25-30, 30-35, 35-40, 40-45, 45-50 | | |
| 슬픈 것을 느낌 | Feeling sad or Tearful | No | Yes | Sometimes |
| 가족들에게 짜증을 냄 | Irritable towards baby & partner | No | Yes | Sometimes, 빈 응답 6건 |
| 불면증 | Trouble sleeping at night | No | Yes | Two or more days a week |
| 집중을 잘 못함 | Problems concentrating or making decision | No | Yes | Often, 빈 응답 12건 |
| 과식 또는 적은 식욕 | Overeating or loss of appetite | No | Yes | Not at all |
| 죄책감 | Feeling of guilt | No | Yes | Maybe, 빈 응답 9건 |
| 가족과의 문제 | Problems of bonding with baby | No | Yes | Sometimes |
| 자살 시도 | Suicide attempt | No, Not interested to say 335건 | Yes | |
| **우울증 (목표)** | **Feeling anxious** | No | Yes | |

## 설문 데이터

2023년에 직접 수집한 설문 두 개는 연구 이용 동의를 받은 비공개 자료입니다. 원자료, 응답자별 결과, 파일 주소는 공개하지 않습니다.
