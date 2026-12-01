# 모델 학습 기록

담당: 백찬호

## 모델과 데이터

- 모델: ImageNet 사전학습 ResNet-18. 출력층을 `wafer.CLASSES` 순서의 9개로 바꾸고 모든 층을 추가 학습했다.
- 데이터: 팀원이 전달한 `wafer_data.npz`를 `data/wafer_data.npz`에 넣고 `wafer.data.load_dataset()`으로 읽었다.
- 배열 수: 훈련 **28,370개**, 검증 **25,942개**, 테스트 **25,943개**.
- 입력: 64×64, 값 0(바깥)/1(정상)/2(불량). 0~1로 변환해 3채널에 반복하고 ImageNet 평균·표준편차로 정규화했다.
- 훈련 배열은 데이터 담당자의 `none` 선택과 소수 클래스 사전 증강이 반영된 결과다. 학습 코드에서는 전달된 배열 전부를 사용하며 추가 표본 선택을 하지 않았다.

기반 전처리는 `feat/data`의 `7cd68ba`이며, 해당 커밋의 작성자 이력을 유지했다. 전처리 파일은 수정하지 않았다.
기존 웨이퍼 학습 체크포인트를 재사용하지 않고 ImageNet 가중치에서 시작했다.

## 학습 설정

| 항목 | 설정 |
| --- | --- |
| 가중치 갱신 | AdamW, 초기 학습률 `1e-4`, weight decay `1e-4` |
| 손실함수 | 클래스별 가중치 없는 교차 엔트로피 |
| 배치 크기 | 128 |
| 학습 횟수 | 최대 100 epoch, 최소 15 epoch |
| 학습률 감소 | 검증 macro-F1 정체 시 0.3배, patience 3, 하한 `1e-6` |
| 조기 종료 | 최소 개선량 0.0001 기준, 검증 개선이 12 epoch 없으면 종료 |
| 반복 | seed 42·43·44 |
| 저장 기준 | 검증 macro-F1이 가장 높은 epoch, 동점이면 먼저 나온 모델 |

1 epoch는 훈련 배열 전체를 한 번 학습하는 단위다. 기본 학습과 `--augment`를 비교했다.
기본 학습도 팀원 파일에 포함된 사전 증강을 사용한다. `--augment`는 훈련 중 각 맵에
0/90/180/270도 회전과 좌우 반전의 8가지 조합 중 하나를 무작위로 추가한다.
검증·테스트에는 추가 변환을 적용하지 않았으며, 출력 비율 보정도 적용하지 않았다.

## 검증 결과

각 seed에서 선택한 모델의 평균 ± 표본 표준편차다. Macro-F1은 9개 클래스의 F1을 동일한 비중으로 평균한다.

| 설정 | 검증 macro-F1 (%) | 검증 정확도 (%) | 종료 epoch (seed 42·43·44) |
| --- | ---: | ---: | --- |
| 기본 학습 | 83.57 ± 0.30 | 95.89 ± 0.18 | 55, 27, 45 |
| 추가 회전·반전 증강 | 85.97 ± 0.10 | 96.23 ± 0.10 | 29, 35, 31 |

추가 증강 설정은 세 seed 모두 기본 학습보다 높은 검증 macro-F1을 보였고, 평균 차이는 **+2.40%p**였다.
테스트 추론은 수행하지 않았다. 제공 파일에는 검증 맵 100개가 훈련 맵과 같은 경우가 있었고,
lot 정보가 없어 생산 묶음 간 분리 여부도 확인할 수 없으므로 새 생산 묶음의 성능으로 해석하지 않는다.

## 실행 방법

받은 NPZ를 `data/wafer_data.npz`에 넣은 후 실행한다. 원본 pickle의 전처리를 다시 할 필요는 없다.

```bash
python -m wafer.train --output checkpoints/team_baseline_s42 --epochs 100 --seed 42
python -m wafer.train --output checkpoints/team_augmentation_s42 --epochs 100 --seed 42 --augment
```

Seed 43·44도 같은 방식으로 실행하며 출력 폴더는 새로 지정한다. 중단 후에는 같은 명령에 `--resume`을 추가한다.
시작 로그와 `training_config.json`에 입력 표본 수·클래스별 개수를, `history.json`에 epoch별 지표를 기록한다.
가장 높은 검증 점수의 모델은 해당 출력 폴더에 저장한다.

```python
import torch
from wafer.model import build_model, prepare_inputs
model = build_model(model_name="checkpoints/team_augmentation_s42").eval()
# maps: (N,64,64), 값 0/1/2
with torch.inference_mode():
    logits = model(pixel_values=prepare_inputs(maps)).logits
```

코드 점검: `python -m unittest discover -s tests`. 입력·저장·재개·증강·종료 동작을 확인했고,
실제 학습한 6개 체크포인트를 다시 불러와 검증 점수가 기록과 일치하는지도 확인했다.
데이터와 모델 가중치는 Git에 포함하지 않는다.

실행 환경: Python 3.11.15, PyTorch 2.6.0+cu124, Transformers 5.8.0, NumPy 1.26.4, RTX 4050 Laptop GPU.
모델 출처: [microsoft/resnet-18](https://huggingface.co/microsoft/resnet-18).
