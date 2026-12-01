"""데이터 불러오기와 전처리.

담당: 김민재
약속한 형식:
    - 맵 크기 64x64, 값은 0(웨이퍼 바깥) / 1(정상) / 2(불량)
    - 라벨은 wafer.CLASSES 순서대로 0~8
    - load_dataset() -> (X_train, y_train), (X_val, y_val), (X_test, y_test)
"""
import cv2
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from . import CLASSES
MAP_SIZE = 64


def load_raw(path="data/LSWMD.pkl"):
    """원본 pkl 파일을 pandas DataFrame으로 불러온다."""
    # TODO(김민재)
    return pd.read_pickle(path)


def resize_map(wafer_map, size=MAP_SIZE):
    """웨이퍼 맵을 size x size로 맞춘다. 값이 섞이지 않게 cv2.INTER_NEAREST 사용."""
    # TODO(김민재)
    return cv2.resize(wafer_map, (size, size), interpolation=cv2.INTER_NEAREST)

def extract_label(raw_label):
    values = np.asarray(raw_label).ravel()
    if values.size != 1:
        return None

    label = values[0]
    if isinstance(label, str):
        return label.strip() or None
    return None

def balance_training(X, y):
    rng = np.random.default_rng(42)
    none_id = CLASSES.index("none")
    maps_by_class = []
    labels_by_class = []

    for class_id in range(len(CLASSES)):
        indices = np.flatnonzero(y == class_id)
        if class_id == none_id and len(indices) > 10_000:
            indices = rng.choice(indices, size=10_000, replace=False)

        class_maps = X[indices]
        if class_id != none_id and 0 < len(class_maps) < 500:
            # 좌우 뒤집기와 90도, 180도, 270도 회전
            variants = [np.flip(class_maps, axis=2)]
            for turns in (1, 2, 3):
                variants.append(np.rot90(class_maps, turns, axes=(1, 2)))

            candidates = np.concatenate(variants)
            count = min(500 - len(class_maps), len(candidates))
            selected = rng.choice(len(candidates), size=count, replace=False)
            class_maps = np.concatenate((class_maps, candidates[selected]))

        maps_by_class.append(class_maps)
        labels_by_class.append(np.full(len(class_maps), class_id, dtype=y.dtype))

    X_balanced = np.concatenate(maps_by_class)
    y_balanced = np.concatenate(labels_by_class)
    order = rng.permutation(len(y_balanced))
    return X_balanced[order], y_balanced[order]

def preprocess(df):
    """라벨 정리, 크기 맞추기, 학습/검증/테스트 분할, 불균형 처리."""
    # TODO(김민재)
    labels = df["failureType"].map(extract_label)
    labeled = labels.notna()
    class_to_id = {name: index for index, name in enumerate(CLASSES)}

    maps = df.loc[labeled, "waferMap"].to_numpy()
    y = labels.loc[labeled].map(class_to_id).to_numpy(dtype=np.int64)

    maps_train, maps_rest, y_train, y_rest = train_test_split(
        maps, y, test_size=0.30, stratify=y, random_state=42
    )
    maps_val, maps_test, y_val, y_test = train_test_split(
        maps_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42
    )

    def resize_maps(wafer_maps):
        resized = np.empty((len(wafer_maps), MAP_SIZE, MAP_SIZE), dtype=np.uint8)
        for index, wafer_map in enumerate(wafer_maps):
            resized[index] = resize_map(wafer_map)
        return resized

    train = balance_training(resize_maps(maps_train), y_train)
    return (
        train,
        (resize_maps(maps_val), y_val),
        (resize_maps(maps_test), y_test),
    )


def load_dataset(path="data/wafer_data.npz"):
    """전처리된 학습, 검증, 테스트 데이터를 불러온다."""
    # TODO(김민재)
    with np.load(path, allow_pickle=False) as data:
        return (
            (data["X_train"], data["y_train"]),
            (data["X_val"], data["y_val"]),
            (data["X_test"], data["y_test"]),
        )

if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocess(load_raw())

    np.savez_compressed(
        "data/wafer_data.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    print("data/wafer_data.npz 저장 완료")