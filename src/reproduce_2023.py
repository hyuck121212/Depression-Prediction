"""2023년 소논문의 네 가지 신경망과 로지스틱 회귀를 다시 학습한다.

두 가지 평가를 나란히 실행한다.
- sequential: 당시와 같은 앞 70% / 뒤 30% 분할. 난수 시드 5개로 반복.
- grouped: 같은 입력 조합이 학습과 테스트에 겹치지 않는 5-겹 교차검증.

설문 폴더를 지정하면 당시의 적용 실험을 집계 수치로만 다시 계산한다.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.data import load_survey, load_training
from src.evaluation import group_folds, metrics, sequential_split

# 이름: (최적화 함수, 드롭아웃 비율, 에폭). 은닉층 Dense(30, relu), 출력층 Dense(1, sigmoid) 공통.
NETWORKS = {
    "adam": ("adam", 0.0, 80),
    "dropout_adam": ("adam", 0.1, 100),
    "rmsprop": ("rmsprop", 0.0, 80),
    "dropout_rmsprop": ("rmsprop", 0.1, 80),
}
SEEDS = [3, 4, 5, 6, 7]  # 3은 2023년 노트북의 TensorFlow 시드


def train_network(task):
    """신경망 하나를 학습하고 집계 결과를 돌려준다. 별도 프로세스에서 실행된다."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf
    if not tf.config.threading.get_intra_op_parallelism_threads():
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    protocol, name, seed, fold, xtr, ytr, xte, yte, surveys = task
    optimizer, dropout, epochs = NETWORKS[name]
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.Input(shape=(xtr.shape[1],)), tf.keras.layers.Dense(30, activation="relu")]
    if dropout:
        layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
    model = tf.keras.Sequential(layers)
    model.compile(loss="binary_crossentropy", optimizer=optimizer, metrics=["accuracy"])
    # 2023년 드롭아웃 셀은 다른 모델에 fit을 호출해 학습 전 모델을 평가했다. 비교용으로 남긴다.
    untrained = model.evaluate(xte, yte, verbose=0, return_dict=True)
    history = model.fit(xtr, ytr, epochs=epochs, batch_size=10, validation_split=0.25, verbose=0)
    probability = model(xte, training=False).numpy().ravel()
    result = {"protocol": protocol, "model": name, "seed": seed, "fold": fold,
              "loss": float(model.evaluate(xte, yte, verbose=0, return_dict=True)["loss"]),
              "untrained_accuracy": float(untrained["accuracy"]),
              "untrained_loss": float(untrained["loss"]),
              **metrics(yte, probability)}
    if protocol == "sequential" and seed == SEEDS[0]:
        result["history"] = {k: [float(v) for v in vs] for k, vs in history.history.items()}
    if surveys:
        result["survey"] = {
            key: {"positive": int((model(x, training=False).numpy() > 0.5).sum()), "rows": len(x)}
            for key, x in surveys.items()}
    return result


def summarize(runs):
    out = {}
    for key in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "roc_auc", "loss"]:
        values = [r[key] for r in runs if key in r]
        if values:
            out[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                        "min": float(np.min(values)), "max": float(np.max(values))}
    out["confusion_matrix_sum"] = np.sum([r["confusion_matrix"] for r in runs], axis=0).tolist()
    return out


def run(x, y, groups, surveys=None, jobs=1):
    xa, ya = x.to_numpy(dtype="float32"), y.to_numpy()
    tr, te = sequential_split(len(x))
    folds = group_folds(x, y, groups)
    seen = np.isin(groups[te], groups[tr])
    result = {
        "data": {"rows": len(x), "unique_input_patterns": int(len(set(groups))),
                 "positive_rows": int(y.sum()),
                 "sequential_test_rows": len(te),
                 "sequential_test_rows_seen_in_training": int(seen.sum())},
        "sequential": {}, "grouped": {}, "runs": []}

    def simple(model, a, b):
        model.fit(xa[a], ya[a])
        return metrics(ya[b], model.predict_proba(xa[b])[:, 1])

    for name, make in [("logistic", lambda: LogisticRegression(solver="lbfgs", max_iter=1000)),
                       ("lookup_1nn", lambda: KNeighborsClassifier(n_neighbors=1))]:
        result["sequential"][name] = summarize([simple(make(), tr, te)])
        result["grouped"][name] = summarize([simple(make(), a, b) for a, b in folds])

    tasks = [("sequential", name, seed, None, xa[tr], ya[tr], xa[te], ya[te], surveys)
             for name in NETWORKS for seed in SEEDS]
    tasks += [("grouped", name, SEEDS[0], i, xa[a], ya[a], xa[b], ya[b], None)
              for name in NETWORKS for i, (a, b) in enumerate(folds)]
    if jobs == 1:
        for number, task in enumerate(tasks, 1):
            result["runs"].append(train_network(task))
            print(f"[{number}/{len(tasks)}] {task[0]} {task[1]} 완료", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            result["runs"] = list(pool.map(train_network, tasks))
    for protocol in ["sequential", "grouped"]:
        for name in NETWORKS:
            result[protocol][name] = summarize(
                [r for r in result["runs"] if r["protocol"] == protocol and r["model"] == name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--encoding", default="cp949")
    parser.add_argument("--survey-dir", type=Path, help="설문 CSV 폴더 (선택, 비공개 자료)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="동시에 학습할 프로세스 수 (기본값 1: 하나씩 순차 실행)")
    parser.add_argument("--out", type=Path, default=Path("results/reproduction.json"))
    args = parser.parse_args()
    x, y, groups = load_training(args.csv, args.encoding)
    surveys, about = {}, {}
    if args.survey_dir:
        for path in sorted(args.survey_dir.glob("*.csv")):
            answers, repeated = load_survey(path)
            surveys[path.stem] = answers.to_numpy(dtype="float32")
            about[path.stem] = {
                "rows": len(answers), "exact_repeated_rows": int(repeated.sum()),
                "rows_with_age_code_outside_training": int((~answers["나이"].between(
                    x["나이"].min(), x["나이"].max())).sum())}
    result = run(x, y, groups, surveys, args.jobs)
    result["survey_files"] = about
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료: {args.out}")


if __name__ == "__main__":
    main()
