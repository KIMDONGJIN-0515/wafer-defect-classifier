# Wafer Defect Classifier — 웨이퍼 맵 불량 패턴 분류기

> 가천대학교 2026-2학기 「오픈소스 SW」 텀 프로젝트

반도체 웨이퍼 맵을 입력하면 불량이 어떤 모양으로 분포하는지 9가지 패턴 중 하나로 자동 분류하는 오픈소스 프로젝트입니다.

![예측 데모](assets/demo_predictions.png)

 > 학습된 모델이 테스트 웨이퍼 9장의 불량 패턴을 예측한 결과입니다. (초록 글씨: 정답과 일치)

## 프로젝트 개요

### 웨이퍼 맵이란?

반도체는 웨이퍼라는 둥근 실리콘 판 위에 같은 칩을 수백 개씩 만들고, 나중에 잘라서 사용합니다. 제작이 끝나면 칩을 하나씩 검사해 정상/불량을 표시하는데, 이것을 웨이퍼 위치대로 그린 지도가 **웨이퍼 맵**입니다.

불량 칩이 어떤 **모양**으로 몰려 있는지 보면 어느 공정에서 문제가 생겼는지 추정할 수 있습니다. 하지만 공장에서는 웨이퍼가 매우 많이 생산되므로 사람이 일일이 확인하기 어렵습니다. 이 프로젝트는 이 분류 작업을 딥러닝 모델로 자동화합니다.

### 불량 패턴 9종

<p align="center">
  <img src="assets/wafer_patterns_example.png" width="600" alt="웨이퍼 맵 불량 패턴 9종 예시">
</p>

> 위 그림은 WM-811K 테스트 데이터에서 클래스별 대표 웨이퍼 맵을 골라 만든 예시입니다. (검정: 웨이퍼 바깥, 초록: 정상 칩, 빨강: 불량 칩)

| 패턴 | 설명 |
| --- | --- |
| Center | 웨이퍼 중앙에 불량이 몰림 |
| Donut | 중앙을 둘러싼 링 모양 |
| Edge-Loc | 가장자리 한쪽에 국소적으로 몰림 |
| Edge-Ring | 가장자리 전체를 따라 링 모양 |
| Loc | 내부 어딘가에 덩어리로 몰림 |
| Near-full | 웨이퍼 거의 전체가 불량 |
| Random | 특정 모양 없이 흩어짐 |
| Scratch | 선 모양으로 이어짐 |
| none | 뚜렷한 패턴 없음 |

## 데이터셋

[WM-811K 웨이퍼 맵 데이터셋](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)의 `LSWMD.pkl`을 사용했습니다. Kaggle 배포본의 라이선스는 [CC0 1.0 Universal (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/)입니다.

### 원본 클래스 분포

전체 웨이퍼 맵 811,457개 중 라벨이 없는 638,507개를 제외하고, 라벨이 있는 172,950개를 사용했습니다. `none`은 뚜렷한 불량 패턴이 없음을 나타내는 클래스입니다. 아래 비율은 라벨이 있는 172,950개를 기준으로 계산했습니다.

| 클래스 | 원본 개수 | 비율 |
| --- | ---: | ---: |
| none | 147,431 | 85.24% |
| Edge-Ring | 9,680 | 5.60% |
| Edge-Loc | 5,189 | 3.00% |
| Center | 4,294 | 2.48% |
| Loc | 3,593 | 2.08% |
| Scratch | 1,193 | 0.69% |
| Random | 866 | 0.50% |
| Donut | 555 | 0.32% |
| Near-full | 149 | 0.09% |
| **합계** | **172,950** | **100.00%** |

### 전처리와 클래스 불균형 처리

1. **크기 통일** — OpenCV의 최근접 이웃 보간(`INTER_NEAREST`)을 사용해 웨이퍼 맵을 `64×64`로 변환하고, 셀 값 `0`(웨이퍼 바깥), `1`(정상), `2`(불량)을 유지했습니다.
2. **데이터 분할** — 클래스 비율을 유지하도록 층화 분할을 적용해 학습 70%, 검증 15%, 테스트 15%로 나눴습니다. 분할에 사용한 `random_state`는 `42`입니다.
3. **학습 데이터 불균형 처리** — 학습 세트의 `none` 클래스에서 10,000개를 무작위로 추출했습니다. 500개 미만인 불량 클래스에는 좌우 뒤집기와 90°·180°·270° 회전을 적용해 최대 500개까지 늘렸습니다. 검증과 테스트 세트는 분할 당시 클래스 분포를 그대로 유지했습니다.

최종 데이터는 학습 28,370개, 검증 25,942개, 테스트 25,943개입니다.

![전처리 후 학습·검증·테스트 세트의 클래스별 분포](assets/class_distribution.png)
- 원본 데이터는 용량이 커서 저장소에 포함하지 않습니다. 아래 "실행 방법"을 참고해 직접 내려받아 주세요.

## 모델 및 결과

ImageNet 사전학습 ResNet-18을 웨이퍼 9종 분류에 맞춰 추가 학습했습니다.
팀원이 제공한 NPZ의 **훈련 28,370개 전체**를 사용했고, 검증은 25,942개입니다.
전처리된 배열을 추가로 줄이지 않고 기본 학습과 훈련 시 추가 회전·반전을 비교했습니다.

| 설정 | 검증 macro-F1 (%) | 검증 정확도 (%) | 종료 epoch (seed 42·43·44) |
| --- | ---: | ---: | --- |
| 기본 학습 | 83.57 ± 0.30 | 95.89 ± 0.18 | 55, 27, 45 |
| 추가 회전·반전 증강 | 85.97 ± 0.10 | 96.23 ± 0.10 | 29, 35, 31 |

Seed 42·43·44에서 반복한 평균 ± 표본 표준편차이며, 검증 macro-F1으로 모델을 선택했습니다.
추가 증강 설정의 검증 macro-F1 평균은 **2.40%p 높았습니다.**
제공 분할에는 훈련·검증 간 동일 맵이 있어 새 생산 묶음의 성능으로 일반화하지 않습니다.
학습 설정과 실행 방법은 [학습 기록](notebooks/TRAINING.md)에 정리했습니다.

### 테스트 결과

검증 macro-F1이 가장 높았던 **추가 회전·반전 증강, seed 42** 모델(`checkpoints/team_augmentation_s42`)을 테스트 세트 25,943개로 한 번 평가했습니다.

| 지표 | 값 |
| --- | ---: |
| 정확도 | 96.09% |
| macro-F1 | 85.61% |
| macro 정밀도 / 재현율 | 81.15% / 91.42% |

| 클래스 | 정밀도 | 재현율 | F1 | 개수 |
| --- | ---: | ---: | ---: | ---: |
| Center | 84.65% | 95.03% | 89.54% | 644 |
| Donut | 86.25% | 83.13% | 84.66% | 83 |
| Edge-Loc | 66.99% | 88.58% | 76.29% | 779 |
| Edge-Ring | 95.77% | 98.21% | 96.97% | 1,452 |
| Loc | 61.99% | 82.00% | 70.61% | 539 |
| Near-full | 91.67% | 100.00% | 95.65% | 22 |
| Random | 84.03% | 93.08% | 88.32% | 130 |
| Scratch | 59.46% | 86.03% | 70.32% | 179 |
| none | 99.59% | 96.74% | 98.14% | 22,115 |

<p align="center">
  <img src="assets/confusion_matrix.png" width="600" alt="테스트 세트 혼동행렬">
</p>

> 색은 실제 클래스 안에서의 비율, 숫자는 개수입니다.

불량 클래스의 재현율은 대체로 높지만, Edge-Loc·Loc·Scratch는 정밀도가 낮습니다. 테스트 세트의 85%를 차지하는 `none` 맵 일부가 이 패턴들로 잘못 분류되기 때문입니다(Edge-Loc 287개, Loc 206개, Scratch 82개). 학습 데이터에서 `none`을 10,000개로 줄이고 소수 클래스를 늘린 영향으로 보입니다.

## 사용한 패키지

아래는 평가·예측 실행을 확인한 환경(CPU)의 버전입니다.

| 패키지 | 버전 |
| --- | --- |
| Python | 3.9 |
| opencv-python | 5.1.0.95 |
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.9.4 |
| torch | 2.8.0 |
| transformers | 4.57.6 |

모델 학습은 Python 3.11.15, PyTorch 2.6.0+cu124, Transformers 5.8.0, NumPy 1.26.4 환경(RTX 4050 Laptop GPU)에서 진행했습니다.

## 실행 방법

```bash
# 1. 저장소 받기
git clone https://github.com/KIMDONGJIN-0515/wafer-defect-classifier.git
cd wafer-defect-classifier

# 2. 가상환경 만들기
conda create -n wafer python=3.9
conda activate wafer
pip install -r requirements.txt

# 3. 데이터 준비: Kaggle에서 LSWMD.pkl을 받아 data/ 폴더에 넣기
```

### 1) 전처리

`data/LSWMD.pkl`을 64×64로 변환하고 학습·검증·테스트로 나눠 `data/wafer_data.npz`로 저장합니다.

```bash
python -m wafer.data
```

### 2) 시각화

클래스별 예시 그림과 클래스 분포 그래프를 `assets/`에 저장합니다.

```bash
python -m wafer.visualize
```

### 3) 학습

```bash
# 기본 학습
python -m wafer.train --output checkpoints/team_baseline_s42 --epochs 100 --seed 42
# 추가 회전·반전 증강 (최종 모델)
python -m wafer.train --output checkpoints/team_augmentation_s42 --epochs 100 --seed 42 --augment
```

중단된 학습은 같은 명령에 `--resume`을 붙이면 이어서 진행합니다. 자세한 설정은 [학습 기록](notebooks/TRAINING.md)을 참고하세요.
학습된 모델 가중치는 용량이 커서 저장소에 포함하지 않습니다. 직접 학습하면 `checkpoints/` 폴더에 저장됩니다.

### 4) 평가

테스트 세트의 클래스별 성능을 출력하고, 혼동행렬을 `assets/confusion_matrix.png`, 수치를 `results/test_report.json`에 저장합니다.

```bash
python -m wafer.evaluate --model checkpoints/team_augmentation_s42
```

### 5) 예측

웨이퍼 맵 하나(`.npy`)의 불량 패턴과 확률을 출력합니다. 64×64가 아닌 맵도 자동으로 크기를 맞춥니다.

```bash
# 테스트 데이터의 첫 번째 맵을 예시 파일로 저장
python -c "import numpy as np; np.save('sample.npy', np.load('data/wafer_data.npz')['X_test'][0])"

python -m wafer.predict sample.npy --model checkpoints/team_augmentation_s42
# 출력 예: 예측 패턴: none (확률: 99.21%)
```

### 코드 점검

```bash
python -m unittest discover -s tests
```

## 프로젝트 구조

```
wafer-defect-classifier/
├── wafer/                # 직접 만든 패키지
│   ├── data.py           # 데이터 불러오기·전처리
│   ├── visualize.py      # 웨이퍼 맵 시각화
│   ├── model.py          # 모델 정의
│   ├── train.py          # 학습
│   ├── evaluate.py       # 평가
│   └── predict.py        # 예측
├── notebooks/            # 학습 기록 (TRAINING.md)
├── tests/                # 학습 코드 테스트
├── assets/               # README용 이미지
├── data/                 # 원본·전처리 데이터 (Git 제외)
└── checkpoints/          # 학습된 모델 (Git 제외)
```

## 팀원

| 이름 | 역할 |
| --- | --- |
| 김동진 (팀장) | 저장소 관리, 시각화, README |
| 김민재 | 데이터 수집·전처리 |
| 백찬호 | 모델 학습 |
| 김동찬 | 평가·데모 |

## 참고 자료

- [WM-811K Wafer Map 데이터셋 (Kaggle)](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," *IEEE Transactions on Semiconductor Manufacturing*, 2015. (WM-811K 원 논문)
- K. He, X. Zhang, S. Ren, J. Sun, ["Deep Residual Learning for Image Recognition"](https://arxiv.org/abs/1512.03385), CVPR 2016. (ResNet 논문)
- [microsoft/resnet-18 (Hugging Face)](https://huggingface.co/microsoft/resnet-18) — 사전학습 모델
- [Hugging Face Transformers 공식 문서](https://huggingface.co/docs/transformers)
- [PyTorch 공식 문서](https://pytorch.org/docs/stable/)
- [OpenCV 공식 문서](https://docs.opencv.org/)
- [scikit-learn 공식 문서](https://scikit-learn.org/stable/)

## 라이선스

이 프로젝트는 MIT 라이선스를 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
