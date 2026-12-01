"""모델 정의.

담당: 백찬호
"""

import torch
from transformers import AutoConfig, AutoModelForImageClassification

from wafer import CLASSES

MODEL_NAME = "microsoft/resnet-18"


def build_model(num_labels=9, *, pretrained=True, model_name=MODEL_NAME):
    """9종 분류 모델. 저장 폴더도 model_name으로 전달해 다시 불러올 수 있다.

    pretrained=False는 같은 구조의 무작위 초기화 ablation용이다.
    입력은 prepare_inputs(), 출력 점수는 model(pixel_values=...).logits를 쓴다.
    """
    if num_labels != len(CLASSES):
        raise ValueError(f"num_labels must be {len(CLASSES)} (wafer.CLASSES)")
    config = AutoConfig.from_pretrained(model_name)
    config.num_labels = num_labels
    config.id2label = dict(enumerate(CLASSES))
    config.label2id = {name: i for i, name in enumerate(CLASSES)}
    if pretrained:
        return AutoModelForImageClassification.from_pretrained(
            model_name, config=config, ignore_mismatched_sizes=True,
        )
    return AutoModelForImageClassification.from_config(config)


def prepare_inputs(maps):
    """약속한 (N,64,64), 0/1/2 맵을 RGB 반복 및 ImageNet 정규화한다.

    공간 크기와 전체 맵을 보존한다. 원본 파일의 전처리/분할은 data 담당 영역이다.
    """
    maps = torch.as_tensor(maps)
    if maps.ndim != 3 or tuple(maps.shape[1:]) != (64, 64):
        raise ValueError("maps must have shape (N, 64, 64)")
    if not torch.all((maps == 0) | (maps == 1) | (maps == 2)):
        raise ValueError("maps must contain only 0, 1, 2")
    pixels = maps.float().unsqueeze(1).expand(-1, 3, -1, -1) / 2
    mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (pixels - mean) / std
