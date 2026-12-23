"""입력 조합이 겹치지 않는 분할에서 로지스틱 회귀, 랜덤 포레스트, MLP를 비교한다."""
import argparse
import json
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import FEATURES, load_training
from src.evaluation import group_folds, metrics


def models(seed):
    for name, clf in [
            ("logistic", LogisticRegression(max_iter=1000, random_state=seed)),
            ("random_forest", RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                     random_state=seed, n_jobs=1)),
            ("mlp_adam", MLPClassifier(hidden_layer_sizes=(30,), max_iter=500,
                                       random_state=seed))]:
        # 응답 코드(0/1/2)에 순서가 있다고 가정하지 않도록 원-핫으로 바꾼다.
        encoder = ColumnTransformer([("coded", OneHotEncoder(handle_unknown="ignore"), FEATURES)])
        yield name, make_pipeline(encoder, clf)


def benchmark(x, y, groups, seed=42):
    train, test = group_folds(x, y, groups, seed)[0]
    xtr, ytr, gtr = x.iloc[train], y.iloc[train], groups[train]
    folds = group_folds(xtr, ytr, gtr, seed, n_splits=3)
    pipelines, scores = dict(models(seed)), {}
    for name, model in pipelines.items():
        s = cross_val_score(model, xtr, ytr, cv=folds, scoring="balanced_accuracy",
                            error_score="raise")
        scores[name] = {"cv_balanced_accuracy": float(s.mean()), "cv_std": float(s.std())}
    selected = max(scores, key=lambda n: scores[n]["cv_balanced_accuracy"])
    # 테스트 구간은 교차검증으로 고른 모델 하나에만 사용한다.
    best = pipelines[selected].fit(xtr, ytr)
    return {"seed": seed, "rows": len(x), "train_rows": len(train), "test_rows": len(test),
            "validation": scores, "selected": selected,
            "holdout": metrics(y.iloc[test], best.predict_proba(x.iloc[test])[:, 1]),
            "scope": "target corresponds to 'Feeling anxious'; research only, not clinical accuracy"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--encoding", default="cp949")
    parser.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = benchmark(*load_training(args.csv, args.encoding), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료: {args.out}")


if __name__ == "__main__":
    main()
