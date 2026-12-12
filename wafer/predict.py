"""웨이퍼 맵 하나의 불량 패턴을 예측한다.

담당: 김동찬
실행 예: python -m wafer.predict sample.npy --model checkpoints/team_augmentation_s42
"""

import argparse
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from wafer import CLASSES
from wafer.model import build_model, prepare_inputs


def _normalize_to_64x64_map(wafer_map):
    """입력 배열을 (1, 64, 64) 크기의 0/1/2 정수 맵으로 맞춘다."""
    arr = np.asarray(wafer_map)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    if arr.ndim != 2:
        raise ValueError(f"2D 웨이퍼 맵이 필요하지만 받은 shape는 {arr.shape}입니다.")

    # (64, 64) 크기가 아니면 가장 가까운 크기로 맞춤
    if arr.shape != (64, 64):
        tensor_2d = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        resized = F.interpolate(tensor_2d, size=(64, 64), mode="nearest")
        arr = resized.squeeze(0).squeeze(0).numpy()

    # prepare_inputs가 0, 1, 2 값만 허용하므로 범위를 맞춤
    mapped = np.rint(arr).astype(np.int64)
    mapped = np.clip(mapped, 0, 2)
    return mapped[None, :, :]  # (1, 64, 64)


DEFAULT_MODEL = "checkpoints/team_augmentation_s42"


@lru_cache(maxsize=2)
def _load_model(model_path):
    """학습된 체크포인트를 한 번만 불러와 재사용한다."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name=model_path).to(device).eval()
    return model, device


def predict(wafer_map, model_path=DEFAULT_MODEL):
    """예측한 패턴 이름과 확률을 돌려준다."""
    model, device = _load_model(str(model_path))

    maps_64 = _normalize_to_64x64_map(wafer_map)
    pixel_values = prepare_inputs(maps_64).to(device)

    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)
        probs = F.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()

    idx = int(np.argmax(probs))
    label = CLASSES[idx]
    confidence = float(probs[idx])
    return label, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="웨이퍼 맵 하나(.npy)의 불량 패턴을 예측한다.")
    parser.add_argument("wafer_path", help="웨이퍼 맵 .npy 파일")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="학습된 체크포인트 폴더")
    args = parser.parse_args()

    wafer_data = np.load(args.wafer_path)
    pred_label, pred_prob = predict(wafer_data, args.model)
    print(f"예측 패턴: {pred_label} (확률: {pred_prob * 100:.2f}%)")
