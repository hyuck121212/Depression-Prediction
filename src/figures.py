"""재실행 결과(집계)로 docs/figures의 그림을 만든다."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from src.data import FEATURES, TARGET, load_training

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#ec4647", "#f6a5a5", "#efefef", "#84b9f3", "#2370cd"])
LABELS = {"logistic": "로지스틱 회귀", "adam": "신경망 (Adam)", "dropout_adam": "신경망 + Dropout (Adam)",
          "rmsprop": "신경망 (RMSProp)", "dropout_rmsprop": "신경망 + Dropout (RMSProp)"}


def style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    korean = [f for f in ["Malgun Gothic", "NanumGothic", "NanumBarunGothic", "AppleGothic",
                          "Noto Sans CJK KR", "Noto Sans KR"] if f in installed]
    if not korean:
        print("경고: 한글 글꼴이 없어 그림의 한글이 깨질 수 있습니다 (예: NanumGothic 설치)")
    plt.rcParams.update({
        "font.family": korean[:1] + ["DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def correlation(x, y, out):
    names = FEATURES + [TARGET]
    corr = x.assign(**{TARGET: y}).corr().loc[names, names].to_numpy()
    shown = FEATURES + ["목표(불안감 응답)"]
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(10), shown, rotation=45, ha="right")
    ax.set_yticks(range(10), shown)
    ax.grid(False)
    ax.tick_params(length=0)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr[i, j]) > .75 else INK)
    ax.set_title("응답 코드 사이의 상관계수 (1,503행)")
    fig.colorbar(image, ax=ax, shrink=.8).outline.set_visible(False)
    fig.savefig(out / "correlation.png")
    plt.close(fig)


def curves(result, out):
    runs = [r for r in result["runs"] if "history" in r]
    fig, axes = plt.subplots(2, len(runs), figsize=(3.4 * len(runs), 5.6), sharey="row")
    for column, run in enumerate(runs):
        for row, (key, title) in enumerate([("loss", "손실"), ("accuracy", "정확도")]):
            ax = axes[row, column]
            ax.plot(run["history"][key], color=BLUE, lw=2, label="학습")
            ax.plot(run["history"]["val_" + key], color=ORANGE, lw=2, label="검증")
            if row == 0:
                ax.set_title(LABELS[run["model"]])
            else:
                ax.set_xlabel("에폭")
            if column == 0:
                ax.set_ylabel(title)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("학습 곡선 - 2023년 방식 분할, 시드 3 (2026년 재실행)", x=.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def comparison(result, out):
    names = list(LABELS)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    height = .36
    for offset, key, color, label in [
            (-height / 2 - .01, "sequential", BLUE, "2023년 방식 분할 (테스트 조합이 모두 학습에도 있음)"),
            (height / 2 + .01, "grouped", ORANGE, "입력 조합을 분리한 5-겹 교차검증")]:
        mean = [100 * result[key][n]["accuracy"]["mean"] for n in names]
        low = [100 * result[key][n]["accuracy"]["min"] for n in names]
        high = [100 * result[key][n]["accuracy"]["max"] for n in names]
        spots = np.arange(len(names)) + offset
        ax.barh(spots, mean, height, color=color, label=label)
        ax.hlines(spots, low, high, color=INK, lw=1)
        for spot, value, end in zip(spots, mean, high):
            ax.text(end + 1, spot, f"{value:.1f}", va="center", fontsize=9)
    majority = 100 * result["data"]["positive_rows"] / result["data"]["rows"]
    ax.axvline(majority, color=MUTED, lw=1, ls="--")
    ax.text(majority - .8, -.62, f"다수 라벨만 답할 때 {majority:.1f}", color=MUTED, fontsize=8,
            ha="right")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.set_ylim(len(names) - .45, -.85)
    ax.set_xlim(0, 108)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("정확도 (%), 가는 선은 최솟값~최댓값")
    ax.set_title("분할 방법에 따른 정확도 (2026년 재실행)", pad=42)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=1, fontsize=9)
    fig.savefig(out / "accuracy_by_split.png")
    plt.close(fig)


def confusion(result, out):
    names = ["logistic", "rmsprop", "dropout_rmsprop"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, name in zip(axes, names):
        cm = np.array(result["grouped"][name]["confusion_matrix_sum"])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({share[i, j]:.0%})", ha="center", va="center",
                        color="white" if share[i, j] > .7 else INK)
        ax.set_xticks([0, 1], ["아니오", "예"])
        ax.set_yticks([0, 1], ["아니오", "예"])
        ax.set_xlabel("모델 출력")
        ax.grid(False)
        ax.tick_params(length=0)
        ax.set_title(LABELS[name])
    axes[0].set_ylabel("실제 불안감 응답")
    fig.suptitle("혼동행렬 - 입력 조합을 분리한 5-겹 교차검증 합계 (1,503행)", x=.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--encoding", default="cp949")
    parser.add_argument("--results", type=Path, default=Path("results/reproduction.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    x, y, _ = load_training(args.csv, args.encoding)
    result = json.loads(args.results.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    correlation(x, y, args.out)
    curves(result, args.out)
    comparison(result, args.out)
    confusion(result, args.out)
    print(f"완료: {args.out}")


if __name__ == "__main__":
    main()
