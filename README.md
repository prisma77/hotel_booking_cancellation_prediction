# Hotel Booking Cancellation Prediction

호텔 예약 데이터의 `booking status` 값을 이용해 예약 취소 여부를 예측하는 머신러닝 프로젝트입니다.  
기존 Azure Machine Learning Designer에서 진행했던 전처리, 학습, 평가 과정을 Python의 Pandas와 Scikit-learn으로 구현했습니다.

## 프로젝트 개요

이 프로젝트는 호텔 예약 정보 데이터를 기반으로 고객의 예약 상태가 `Canceled`인지 `Not_Canceled`인지 예측합니다.

사용한 모델은 Decision Tree Classifier이며, 데이터 전처리부터 모델 평가까지 하나의 Python 스크립트로 실행할 수 있습니다.

## 데이터

- 파일명: `booking.csv`
- 출처: Kaggle에서 다운로드한 호텔 예약 데이터
- 타겟 변수: `booking status`
  - `Canceled`
  - `Not_Canceled`

## 원안 처리 과정

기존 원안은 Azure Machine Learning Designer에서 다음 흐름으로 진행했습니다.

1. Kaggle에서 `booking.csv` 데이터 다운로드
2. Azure 자산 항목에 데이터 업로드
3. Designer에서 새 파이프라인 생성
4. `Clean Missing Data` 모듈로 결측치 제거
5. `Remove Duplicate Rows` 모듈로 중복 행 제거
6. `Split Data` 모듈로 학습 80%, 테스트 20% 분할
7. `Decision Tree` 모델 학습
8. `Score Model` 및 `Evaluate Model` 모듈로 평가
9. 예측에 유의미하지 않은 `Booking_ID` 열 제외

## Python 구현 내용

`booking_status_model.py`는 다음 작업을 수행합니다.

1. CSV 데이터 불러오기
2. 결측치 제거
3. 중복 행 제거
4. `Booking_ID` 열 제거
5. `date of reservation` 열을 연, 월, 일, 요일 숫자 변수로 변환
6. 범주형 변수 원-핫 인코딩
7. 학습 데이터 80%, 테스트 데이터 20% 분리
8. Decision Tree 모델 학습
9. Accuracy, Precision, Recall, F1 Score, AUC 계산
10. Confusion Matrix 출력

## 사용 라이브러리

```bash
pip install pandas scikit-learn
```

## 실행 방법

`booking.csv` 파일을 `booking_status_model.py`와 같은 폴더에 둔 뒤 실행합니다.

현재 코드 기준:

```python
CSV_PATH = Path(__file__).resolve().parent / "booking.csv"
```

PowerShell에서 아래 명령어를 실행합니다.

```powershell
cd D:\fullstack\01_pyh
python booking_status_model.py
```

## 실행 결과

현재 데이터 기준 실행 결과는 다음과 같습니다.

```text
Rows used for modeling: 36,248
Train rows: 28,998
Test rows: 7,250

Evaluation metrics
Accuracy : 0.8622
Precision: 0.7812
Recall   : 0.8052
F1 Score : 0.7930
AUC      : 0.8506
```

## Confusion Matrix

```text
                     Predicted_Canceled  Predicted_Not_Canceled
Actual_Canceled                    1914                     463
Actual_Not_Canceled                 536                    4337
```

## 결과 해석

- Accuracy는 전체 예측 중 올바르게 예측한 비율입니다.
- Precision은 모델이 `Canceled`라고 예측한 예약 중 실제로 취소된 예약의 비율입니다.
- Recall은 실제로 취소된 예약 중 모델이 `Canceled`로 찾아낸 비율입니다.
- F1 Score는 Precision과 Recall의 균형을 나타내는 지표입니다.
- AUC는 모델이 취소 예약과 취소되지 않은 예약을 얼마나 잘 구분하는지 나타내는 지표입니다.

## 파일 구조

```text
.
├── README.md
├── booking.csv
└── booking_status_model.py
```

## 참고 사항

`Booking_ID`는 단순 식별자이므로 예측에 유의미한 학습 변수로 보기 어렵습니다. 따라서 모델 학습 데이터에서는 제외했습니다.
