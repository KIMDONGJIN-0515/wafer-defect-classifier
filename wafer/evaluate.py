from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CLASS_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
    "none",
]


def evaluate_predictions(y_true, y_pred, output_path="assets/confusion_matrix.png"):
    acc = accuracy_score(y_true, y_pred)
    print(f"전체 정확도(Accuracy): {acc:.4f}\n")

    print("[클래스별 성능 리포트]")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 7))
    plt.imshow(cm, cmap="Blues")
    plt.title("Wafer Defect Confusion Matrix")
    plt.colorbar()
    plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    print(f"혼동 행렬 저장 완료: {out_file}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    dummy_true = rng.integers(0, len(CLASS_NAMES), size=100)
    dummy_pred = rng.integers(0, len(CLASS_NAMES), size=100)
    evaluate_predictions(dummy_true, dummy_pred)