"""웨이퍼 맵 시각화.

담당: 김동진
실행 예: python -m wafer.visualize
    -> data/wafer_data.npz로 클래스별 예시 그림과 클래스 분포 그래프를 assets/에 저장한다.
"""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np

from wafer import CLASSES

# 색상 (OpenCV는 BGR 순서)
COLORS = {
    0: (27, 27, 27),    # 웨이퍼 바깥: 검정
    1: (80, 175, 76),   # 정상 칩: 초록
    2: (53, 57, 229),   # 불량 칩: 빨강
}


def to_color_image(wafer_map, scale=4):
    """0/1/2 웨이퍼 맵을 색 이미지(numpy 배열, BGR)로 바꾼다.

    칩 하나가 scale x scale 픽셀이 되도록 키운다. 색이 번지지 않게 INTER_NEAREST를 쓴다.
    """
    wafer_map = np.asarray(wafer_map)
    if wafer_map.ndim != 2:
        raise ValueError("wafer_map must be a 2D array")
    if not np.isin(wafer_map, list(COLORS)).all():
        raise ValueError("wafer_map must contain only 0, 1, 2")
    if scale < 1:
        raise ValueError("scale must be >= 1")

    image = np.zeros((*wafer_map.shape, 3), dtype=np.uint8)
    for value, color in COLORS.items():
        image[wafer_map == value] = color
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def pick_representatives(maps, count=1):
    """같은 클래스 맵들 중 설명용으로 알맞은 count개의 번호를 돌려준다.

    무작위로 뽑으면 라벨이 애매한 맵이 걸려 패턴이 잘 안 보일 수 있어서 세 단계로 고른다.
    1) 웨이퍼가 충분히 큰 맵만 남긴다 (찌그러진 작은 맵 제외).
    2) 불량 비율이 클래스 안에서 중간(25~75%)인 맵만 남긴다 (너무 흐리거나 지저분한 맵 제외).
    3) 그중 클래스 평균 모양과 방향이 가장 비슷한 맵을 고른다 (코사인 유사도).
    """
    maps = np.asarray(maps)
    n, height, width = len(maps), maps.shape[1], maps.shape[2]
    chips = (maps > 0).reshape(n, -1).sum(axis=1)
    defect = (maps == 2).reshape(n, -1).astype(np.float32)
    ratio = defect.sum(axis=1) / np.maximum(chips, 1)

    keep = chips >= 0.6 * height * width
    if keep.sum() < count:
        keep[:] = True
    low, high = np.percentile(ratio[keep], [25, 75])
    middle = keep & (ratio >= low) & (ratio <= high)
    if middle.sum() >= count:
        keep = middle

    mean = defect[keep].mean(axis=0)
    norms = np.linalg.norm(defect, axis=1) * np.linalg.norm(mean)
    score = defect @ mean / np.maximum(norms, 1e-8)
    score[~keep] = -1.0
    return np.argsort(-score)[:count]


def save_examples(X, y, out_dir="assets", per_class=1):
    """클래스별 예시 그림을 저장한다 (README용).

    클래스마다 대표 맵 per_class개를 골라 3열 격자 하나로 합쳐
    out_dir/wafer_patterns_example.png 로 저장하고, 저장한 경로를 돌려준다.
    """
    X, y = np.asarray(X), np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    if per_class < 1:
        raise ValueError("per_class must be >= 1")

    columns = 3
    rows = -(-len(CLASSES) // columns)  # 올림 나눗셈
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.4 * rows))

    for class_id, ax in zip(range(len(CLASSES)), axes.ravel()):
        indices = np.flatnonzero(y == class_id)
        ax.axis("off")
        if len(indices) == 0:
            ax.set_title(f"{CLASSES[class_id]} (no data)", fontsize=12)
            continue
        picked = indices[pick_representatives(X[indices], per_class)]
        gap = np.full((64 * 4, 8, 3), 255, dtype=np.uint8)  # 그림 사이 흰 여백
        tiles = []
        for index in picked:
            tiles += [to_color_image(X[index]), gap]
        strip = np.hstack(tiles[:-1])
        ax.imshow(strip[:, :, ::-1])  # BGR -> RGB
        ax.set_title(CLASSES[class_id], fontsize=13, fontweight="bold")

    for ax in axes.ravel()[len(CLASSES):]:
        ax.axis("off")

    fig.suptitle("WM-811K wafer map examples (black: outside, green: normal, red: defect)", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_dir) / "wafer_patterns_example.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor="white")
    plt.close(fig)
    return out_path


def plot_class_distribution(splits, out_dir="assets"):
    """분할(훈련/검증/테스트)별 클래스 개수를 가로 막대그래프로 저장한다 (README용).

    splits: {"Train": y_train, "Validation": y_val, ...} 처럼 이름과 라벨 배열을 담은 dict.
    개수 차이가 매우 커서(none은 수만 개, Near-full은 수십 개) 가로축은 로그 눈금이다.
    out_dir/class_distribution.png 로 저장하고, 저장한 경로를 돌려준다.
    """
    if not splits:
        raise ValueError("splits must not be empty")
    counts = {
        name: np.bincount(np.asarray(labels), minlength=len(CLASSES))
        for name, labels in splits.items()
    }
    largest = max(int(c.max()) for c in counts.values())

    fig, axes = plt.subplots(1, len(counts), figsize=(4.6 * len(counts), 4.6),
                             sharey=True, squeeze=False)
    positions = np.arange(len(CLASSES))
    for ax, (name, count) in zip(axes[0], counts.items()):
        bars = ax.barh(positions, np.maximum(count, 1), color="#3b6ea8")
        ax.set_xscale("log")
        ax.set_xlim(1, largest * 6)  # 숫자 글자가 들어갈 오른쪽 여백
        ax.set_title(f"{name} (n={int(count.sum()):,})", fontsize=12, fontweight="bold")
        ax.set_xlabel("number of wafer maps (log scale)")
        for bar, value in zip(bars, count):
            ax.text(max(value, 1) * 1.15, bar.get_y() + bar.get_height() / 2,
                    f"{int(value):,}", va="center", fontsize=9)
    axes[0][0].set_yticks(positions)
    axes[0][0].set_yticklabels(CLASSES)
    axes[0][0].invert_yaxis()  # Center가 맨 위

    fig.suptitle("Class distribution of each data split", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_dir) / "class_distribution.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    from wafer.data import load_dataset

    (_, y_train), (_, y_val), (X_test, y_test) = load_dataset()
    print(f"예시 그림 저장 완료: {save_examples(X_test, y_test)}")
    splits = {"Train": y_train, "Validation": y_val, "Test": y_test}
    print(f"분포 그래프 저장 완료: {plot_class_distribution(splits)}")
