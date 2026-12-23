"""공개 Kaggle 원자료를 내려받아 2023년 연구의 학습 표(data/train.csv)로 변환한다."""
import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from src.data import convert_kaggle

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "parvezalmuqtadir2348/postpartum-depression")


def read_raw(source):
    if source is None:
        with urlopen(URL, timeout=60) as response:
            content = response.read()
    else:
        content = source.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError("ZIP 안에 CSV가 정확히 1개 있어야 합니다")
            content = archive.read(names[0])
    return pd.read_csv(io.BytesIO(content), keep_default_na=False, dtype=str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="직접 내려받은 Kaggle ZIP 또는 CSV")
    parser.add_argument("--out", type=Path, default=Path("data/train.csv"))
    args = parser.parse_args()
    frame = convert_kaggle(read_raw(args.source))
    if args.out.exists():
        same = pd.read_csv(args.out, encoding="cp949").equals(frame)
        print(f"{args.out} 이미 있음 - 변환 결과와 {'일치' if same else '불일치'} (덮어쓰지 않음)")
        raise SystemExit(0 if same else 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False, encoding="cp949")
    print(f"{args.out}: {len(frame)}행 저장")


if __name__ == "__main__":
    main()
