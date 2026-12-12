# ALICE-M1 Coordination10 + Cluster3 — v3

최종: Sim 분류 10개, Sim 군집 3개(coordination/path_length/tracking), Real 및 품질 그대로. 아래 기존 검증은 v2 역사 기록이다. 새 검증은 `results/cluster3/runtime_validation.json`. **전체 ZIP을 새 폴더에 압축 해제**하고 `uv sync --locked --python 3.14` 후 `uv run --locked --offline jupyter lab`. 데이터·환경 설정 포함. 기존 EXE 대신 새 CLI 사용. `results/motion`과 기존 군집 Figure는 6-feature 역사적 결과, 현행 군집 근거는 `results/cluster3` 및 `figures/cluster3`.

# ALICE-M1 Coordination10 — 2026-12-12
기존 Real/physical gate/cluster/quality를 보존하고 Sim 성공·실패 전문가만 91→10개 관절 증분 상관계수로 교체한 후보 제출본. 91개 checkpoint는 비교용으로 유지한다. 기존 Windows EXE는 이 모델과 다르므로 이 패키지에서 제외했다.

## 실행 (Windows PowerShell)
```
uv sync --locked --python 3.14
uv run --locked --offline jupyter lab
```
기존 환경을 권장한다. 새 전체 패키지에 기존 변환 데이터 폴더를 `data/ALICE-M1-converted-second-schema`로 복사하거나, 동봉한 `data/mixed_second_schema.zip`을 01의 INPUT_PATH로 사용한다. 01 Run All: 전체 혼합 데이터 추론, results/runs/predictions.csv 및 JSON 저장. 02 Run All: 핵심 Figure 11개와 수식 유도만 표시(01 실행 불필요). 두 노트북의 역할을 분리했으며 개별 Sim 판정 셀은 제거했다. 03 변환기는 변경 없음. 기존 EXE는 사용하지 말 것.

## 단일 실행 진입점
```
uv run --locked --offline python src/demo_cli.py data/mixed_second_schema.zip --output results/runs/predictions.csv
```
실제 폴더/ZIP/CSV로 경로를 바꾼다. Windows 단일 EXE가 반드시 필요하면 `powershell -ExecutionPolicy Bypass -File .\build_coordination10.ps1`로 새 이름으로 빌드하는 스크립트를 제공한다(인터넷 또는 PyInstaller 캐시 필요). Windows 빌드 및 실행은 이 환경에서 미검증. 새 Python CLI만 검증되었다. 기존 `ALICE-M1-Centered-Motion.exe`를 이름만 바꾸어 사용하면 안 된다.

## 근거
- `results/sparse/`: 전문가 단독 CV, paired mixed OOF, fold별 선택, 재현 코드(`run_nested.py` 및 root의 `validate_sparse.py`).
- 전체 BA 0.7217→0.7573, Sim BA 0.6878→0.7964, Real BA 0.7381 유지. 전체 AUROC 0.8206→0.8221. 독립 평가가 아닌 개발 자료에서 모델을 선택한 결과.
- `docs/METHODOLOGY.md` 및 기존 `figures/`, `results/` 중 sparse 이외 내용은 역사적 Centered91/Guarded 근거. 새 핵심 설명은 01·02와 `docs/COORDINATION10.md`에 있다.
- 기존 `03_Dataset_Conversion.ipynb`, `uv.lock` 및 기존 모델 파일은 변경 없음. Linux Python 3.13.5/scikit-learn 1.8.0에서 검증; 공식 lock은 기존 Windows 3.14/1.9.1이다.

## 실제 재실행 검증
두 수정 notebook을 새 커널에서 모두 실행했다. CLI와 notebook 출력 91행×23열 완전 일치. 원본/변환 입력 판정·도메인·군집 91/91 일치, decision score 차이 0. 신규 상관계수 계산과 기존 21개 상관계수 차이 0. 기존 Real 판정 점수, gate 점수, 품질 점수 및 군집 할당은 동일. 합성 반사 입력 판정·도메인·군집 91/91 일치, decision score 최대 차이 약 0.00932(수치 불변성은 주장하지 않음). 전체 데이터에 적합한 모델의 재실행 정답 75/91(기존 80/91보다 낮음); 개발 OOF와 구별한다. `results/sparse/runtime_validation.json` 참조.

## 노트북 역할 정리 검증
기존 Coordination10 소스·모델·03·lock은 byte-identical. 수정 01/02를 새 커널에서 실행, 91×23 출력이 이전 Coordination10 결과와 정확히 일치. `results/sparse/notebook_roles_validation.json` 참조.
