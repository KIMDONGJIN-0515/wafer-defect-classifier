"""모델 평가.

담당: 김동찬
실행 예: python -m wafer.evaluate --model checkpoints/team_augmentation_s42
"""

import argparse
import json
from pathlib import Path

import numpy as np

from wafer import CLASSES

DEFAULT_MODEL = "checkpoints/team_augmentation_s42"


def load_trained_model(model_path=DEFAULT_MODEL, device=None):
    """학습이 끝난 체크포인트 폴더(config.json + model.safetensors)를 불러온다."""
    import torch
    from wafer.model import build_model

    if not (Path(model_path) / "config.json").is_file():
        raise FileNotFoundError(
            f"{model_path}에 학습된 체크포인트가 없습니다. --model로 폴더를 지정하세요.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(model_name=str(model_path)).to(device).eval()
    return model, device


def predict_labels(model, device, maps, batch_size=256):
    """(N,64,64) 맵 전체의 예측 라벨 번호를 돌려준다."""
    import torch
    from wafer.model import prepare_inputs

    preds = []
    with torch.inference_mode():
        for start in range(0, len(maps), batch_size):
            batch = prepare_inputs(maps[start:start + batch_size]).to(device)
            preds.append(model(pixel_values=batch).logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def evaluate_predictions(y_true, y_pred):
    """전체 정확도와 클래스별 정밀도·재현율·F1을 계산해 출력하고 dict로 돌려준다."""
    from sklearn.metrics import accuracy_score, classification_report

    labels = list(range(len(CLASSES)))
    print(classification_report(y_true, y_pred, labels=labels,
                                target_names=CLASSES, digits=4, zero_division=0))
    report = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    report["accuracy"] = accuracy_score(y_true, y_pred)
    return report


def plot_confusion_matrix(y_true, y_pred, out_path="assets/confusion_matrix.png"):
    """혼동행렬을 그려 저장한다. 색은 실제 클래스별 비율(행 정규화), 숫자는 개수."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    ratio = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, label="Ratio within true class")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Wafer Defect Confusion Matrix (test, n={cm.sum():,})")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]:,}\n{ratio[i, j]:.0%}", ha="center", va="center",
                        fontsize=7.5, color="white" if ratio[i, j] > 0.5 else "black")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def main():
    from wafer.data import load_dataset

    parser = argparse.ArgumentParser(description="테스트 세트로 학습된 모델을 평가한다.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="학습된 체크포인트 폴더")
    parser.add_argument("--data", default="data/wafer_data.npz")
    parser.add_argument("--out", default="assets/confusion_matrix.png")
    parser.add_argument("--report", default="results/test_report.json")
    args = parser.parse_args()

    _, _, (X_test, y_test) = load_dataset(args.data)
    model, device = load_trained_model(args.model)
    y_pred = predict_labels(model, device, X_test)

    report = evaluate_predictions(y_test, y_pred)
    plot_confusion_matrix(y_test, y_pred, args.out)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"정확도 {report['accuracy']:.4f}, macro-F1 {report['macro avg']['f1-score']:.4f}")
    print(f"혼동행렬: {args.out}, 결과: {args.report}")


if __name__ == "__main__":
    main()
