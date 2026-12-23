"""데이터 분할과 평가 지표."""
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold


def sequential_split(n):
    """2023년 방식: 섞지 않고 앞 70%를 학습, 뒤 30%를 테스트로 사용."""
    limit = int(n * 0.7)
    return list(range(limit)), list(range(limit, n))


def group_folds(x, y, groups, seed=42, n_splits=5):
    """같은 입력 조합이 학습과 테스트에 동시에 들어가지 않는 층화 분할."""
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                 .split(x, y, groups))
    for a, b in folds:
        if set(groups[a]) & set(groups[b]):
            raise ValueError("입력 조합이 분할 사이에 겹칩니다")
        if len(set(y.iloc[a])) != 2 or len(set(y.iloc[b])) != 2:
            raise ValueError("한쪽 분할에 한 종류의 라벨만 있습니다")
    return folds


def metrics(y, p):
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
                f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=float(roc_auc_score(y, p)),
                pr_auc_average_precision=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])
