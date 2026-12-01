"""백찬호 담당: ResNet-18 학습. 실행: python -m wafer.train --help."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wafer import CLASSES
from wafer.data import load_dataset
from wafer.model import MODEL_NAME, build_model, prepare_inputs


def validate_split(maps, labels):
    """데이터 담당자가 전달한 배열의 입력 계약을 확인한다."""
    maps, labels = np.asarray(maps), np.asarray(labels)
    if maps.ndim != 3 or maps.shape[1:] != (64, 64) or len(maps) == 0:
        raise ValueError("maps must be nonempty (N, 64, 64)")
    if not np.isin(maps, [0, 1, 2]).all():
        raise ValueError("maps must contain only 0, 1, 2")
    if labels.shape != (len(maps),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be an integer array of shape (N,)")
    if not ((0 <= labels) & (labels < len(CLASSES))).all():
        raise ValueError("labels must follow wafer.CLASSES (0..8)")
    return TensorDataset(torch.from_numpy(maps.astype(np.uint8)),
                         torch.from_numpy(labels.astype(np.int64)))


def class_weights(labels):
    """훈련 데이터에서만 N/(9*n_c)를 계산한다. 누락 클래스는 오류로 처리."""
    counts = torch.bincount(torch.as_tensor(labels).long(), minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("training split must include every class")
    return counts.sum() / (len(CLASSES) * counts.float())


def augment_maps(maps, generator):
    """표본별 90도 회전/반전(D4). 값과 전체 맵을 보존하며 훈련에만 적용."""
    choices = torch.randint(8, (len(maps),), generator=generator)
    augmented = torch.empty_like(maps)
    for choice in range(8):
        mask = choices == choice
        transformed = torch.rot90(maps[mask], choice % 4, dims=(-2, -1))
        if choice >= 4:
            transformed = transformed.flip(-1)
        augmented[mask] = transformed
    return augmented


def validation_scores(model, loader, device):
    """체크포인트 선택용 validation 지표. 공식 test 평가는 evaluate 담당."""
    model.eval()
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for maps, labels in loader:
            labels = labels.to(device)
            predicted = model(pixel_values=prepare_inputs(maps.to(device))).logits.argmax(1)
            confusion += torch.bincount(labels * len(CLASSES) + predicted,
                                        minlength=len(CLASSES) ** 2).reshape_as(confusion)
    tp = confusion.diag().float()
    denominator = confusion.sum(0) + confusion.sum(1)
    f1 = 2 * tp / denominator.clamp_min(1)
    return {"accuracy": (tp.sum() / confusion.sum()).item(),
            "macro_f1": f1.mean().item(), "class_f1": dict(zip(CLASSES, f1.tolist())),
            "support": dict(zip(CLASSES, confusion.sum(1).tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/wafer_data.npz")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/resnet18"))
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=100, help="maximum epochs")
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=12, help="early stopping patience after validation plateau")
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--resume", action="store_true", help="resume last_training.pt in the output directory")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--weighted-loss", action="store_true")
    parser.add_argument("--augment", action="store_true", help="training-only 90-degree rotations and reflections")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.lr <= 0:
        parser.error("epochs >= 1, batch-size >= 2, lr > 0 required")
    if not 1 <= args.min_epochs <= args.epochs or args.patience < 1 or args.min_delta < 0:
        parser.error("1 <= min-epochs <= epochs, patience >= 1, min-delta >= 0 required")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("output must be empty; choose a new directory for each experiment")
    if args.resume and not (args.output / "last_training.pt").is_file():
        parser.error("resume requires last_training.pt in the output directory")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # 같은 seed의 재현성을 돕지만, GPU/라이브러리 버전 간 동일 결과를 보장하지 않는다.
    torch.set_num_threads(4)
    try:
        train_split, val_split, _ = load_dataset(args.data)
    except NotImplementedError as exc:
        raise SystemExit("wafer.data.load_dataset 구현/전처리 데이터가 먼저 필요합니다.") from exc
    train_data = validate_split(*train_split)
    val_data = validate_split(*val_split)
    if len(train_data) < 2:
        raise ValueError("at least two training samples required for BatchNorm")
    class_counts = {
        name: dict(zip(CLASSES, torch.bincount(dataset.tensors[1], minlength=len(CLASSES)).tolist()))
        for name, dataset in (("train", train_data), ("validation", val_data))
    }
    # 전달된 배열 전부를 학습한다. 상위 전처리에서 수행한 표본 선택/증강은 이 개수에 반영된다.
    print(json.dumps({"event": "dataset_loaded", "train_size": len(train_data),
                      "val_size": len(val_data), "class_counts": class_counts},
                     ensure_ascii=False), flush=True)
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              generator=train_generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    device = torch.device(args.device)
    model = build_model(pretrained=not args.random_init, model_name=args.model_name).to(device)
    augmentation_generator = torch.Generator().manual_seed(args.seed + 1000)
    weights = class_weights(train_split[1]) if args.weighted_loss else None
    loss_fn = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.3, patience=3,
        threshold=args.min_delta, threshold_mode="abs", min_lr=1e-6,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    data_hash = hashlib.sha256()
    for dataset in (train_data, val_data):
        for tensor in dataset.tensors:
            data_hash.update(tensor.contiguous().numpy())
    config = {**vars(args), "output": str(args.output), "classes": CLASSES,
              "data_sha256": data_hash.hexdigest(),
              "scheduler": {"name": "ReduceLROnPlateau", "factor": 0.3, "patience": 3, "min_lr": 1e-6},
              "input": {"shape": [64, 64], "encoding": "repeat(value/2, 3 channels)",
                        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
              "train_size": len(train_data), "val_size": len(val_data),
              "class_counts": class_counts,
              "class_weights": None if weights is None else weights.tolist(),
              "torch": str(torch.__version__), "selection": "max validation macro_f1; first tie"}
    history, best, early_best, bad_epochs, first_epoch = [], -1.0, -1.0, 0, 1
    if args.resume:
        state = torch.load(args.output / "last_training.pt", map_location="cpu", weights_only=True)
        for key in ("data_sha256", "model_name", "random_init", "weighted_loss", "augment",
                    "batch_size", "lr", "seed", "min_epochs", "patience", "min_delta"):
            if state["config"][key] != config[key]:
                raise ValueError(f"resume configuration mismatch: {key}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best = state["history"], state["best"]
        early_best, bad_epochs = state["early_best"], state["bad_epochs"]
        first_epoch = state["epoch"] + 1
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        train_generator.set_state(state["train_rng"])
        augmentation_generator.set_state(state["augmentation_rng"])
    (args.output / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed_offset = history[-1]["elapsed_seconds"] if history else 0.0
    start = time.perf_counter()
    stopped = bool(history and history[-1]["epoch"] >= args.min_epochs and bad_epochs >= args.patience)
    final_epoch = first_epoch - 1 if stopped else args.epochs
    for epoch in range(first_epoch, final_epoch + 1):
        model.train()
        learning_rate = optimizer.param_groups[0]["lr"]
        total_loss, seen = 0.0, 0
        for maps, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if args.augment:
                maps = augment_maps(maps, augmentation_generator)
            logits = model(pixel_values=prepare_inputs(maps.to(device))).logits
            loss = loss_fn(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
        scores = validation_scores(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": total_loss / seen,
               "train_examples_seen": seen, "learning_rate": learning_rate,
               "elapsed_seconds": elapsed_offset + time.perf_counter() - start, **scores}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if scores["macro_f1"] > best:
            best = scores["macro_f1"]
            model.save_pretrained(args.output)
            (args.output / "best_validation.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        if scores["macro_f1"] > early_best + args.min_delta:
            early_best, bad_epochs = scores["macro_f1"], 0
        else:
            bad_epochs += 1
        scheduler.step(scores["macro_f1"])
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "config": config, "history": history,
                 "best": best, "early_best": early_best, "bad_epochs": bad_epochs, "epoch": epoch,
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                 "train_rng": train_generator.get_state(),
                 "augmentation_rng": augmentation_generator.get_state()}
        temporary = args.output / "last_training.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(args.output / "last_training.pt")
        if epoch >= args.min_epochs and bad_epochs >= args.patience:
            stopped = True
            break
    summary = {"epochs_completed": len(history), "best_macro_f1": best,
               "stop_reason": "validation_plateau" if stopped else "max_epochs",
               "epochs_without_improvement": bad_epochs}
    (args.output / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
