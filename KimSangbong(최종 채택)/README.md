# ALICE M1

Real/Sim 로봇 궤적의 성공·실패 분류, 운동 유형 군집화 및 품질 평가.

## 실행

```powershell
uv sync --locked --python 3.14
uv run --locked python src/demo_cli.py data/converted/mixed_second_schema.zip --output results/runs/predictions.csv
```

노트북: `uv run --locked jupyter lab`

- `01_Pipeline.ipynb`: 혼합 데이터 추론
- `02_Inspection.ipynb`: 방법론 및 주요 실험 결과
- `03_Dataset_Conversion.ipynb`: 2nd dataset 형식으로 변환

## 방법

| Task | Real | Sim |
|---|---|---|
| Classification | E + VAR4 | Coordination10 |
| Clustering | Coordination + Roughness (공통 K-means, K=3) | 동일 |
| Quality | Transport efficiency | Command agreement |

Physical gate로 환경을 추정. 군집화는 환경별 학습 통계로 표준화하고 공통 중심에 assign.

## 결과

| Development OOF | Balanced Accuracy | AUROC |
|---|---:|---:|
| Acquisition-block CV | 75.73% | 0.8221 |
| Stratified 5-fold | 76.02% | 0.8274 |

![Clustering](figures/clustering.png)

군집 크기 28/47/16, silhouette 0.373, subsample median ARI 0.863.

## 재현

`src/`: 실행 및 학습 구성요소. `models/`: 동결 체크포인트. `results/`: 검증 지표, OOF 예측, 군집 결과. `final_predictions.csv`는 전체 개발 자료를 적합한 동결 모델의 재실행 결과이며 OOF가 아니다. Centered91은 비교 실험 재현용.

```powershell
uv run --locked python audit_clustering.py
uv run --locked python fit_clustering.py
uv run --locked python validate_sparse.py <real.zip> <sim.zip> results/sparse/splits.csv results/runs/block_cv
uv run --locked python run_stratified5.py <real.zip> <sim.zip> results/sparse/splits.csv results/runs/stratified5
```
