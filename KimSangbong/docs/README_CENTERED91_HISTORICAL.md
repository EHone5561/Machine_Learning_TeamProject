# ALICE-M1 Final Notebooks — 2026-12-11
기존 2026-12-09 동결 모델과 공식 Windows 실행 파일을 변경하지 않고, 사용자 요청대로 노트북 세 개를 재구성했다.

## 로컬 실행
압축을 풀고 해당 폴더에서 PowerShell 실행:
```
uv sync --locked --python 3.14
uv run --locked --offline jupyter lab
```
최초 설치에 인터넷/uv cache 필요. 실행 자체는 CPU 및 로컬 파일만 사용. 기존 checkpoint의 scikit-learn 1.9.1 및 Python 3.14 환경을 유지한다.

1. `01_Pipeline.ipynb`: INPUT_PATH에 CSV/폴더/ZIP 지정, Run All. 기본은 합성 fixture 2개. 전체 추론 및 수식.
2. `02_Inspection.ipynb`: 핵심 figure 및 수식 유도. 기존 개발 실험 자료를 읽는다(재학습 아님).
3. `03_Dataset_Conversion.ipynb`: 원본 ZIP 2개를 폴더에 놓거나 SOURCES 수정, Run All. 생성된 `data/converted/mixed_second_schema.zip`을 01 입력으로 사용. 원본 자료는 동봉하지 않음. 변환은 선택 사항: parser가 두 포맷을 모두 이름으로 해석한다. 변환기는 full 57-column 자료를 요구하며, 축약된 합성 fixture는 01에서만 사용한다.

## 공식 demo
```
& .\dist\ALICE-M1-Centered-Motion.exe 'C:\demo\episodes' --output 'C:\demo\results.csv'
```
ZIP 입력은 notebook에서 직접 처리하거나 CSV를 압축 해제하고 EXE에 전달. EXE는 기존 검증된 Windows x64 바이너리 그대로. 신규 notebook, 원본 및 변환 입력 replay는 `results/notebook_revision_validation.json` 참고. Windows EXE는 이번 Linux 환경에서 재실행하지 않았다. 기존 archive의 validation receipt는 `results/submission_validation.json`.

## Scope
91개 모두 개발 자료이며 숨겨진 데모 데이터 성능 미검증. OOF와 full-fit replay를 구별한다. Sim 품질 점수는 joint-command agreement, Real은 closed-window directness; 회전/물체 품질의 직접 측정이 아니다. 엄지 대응은 TA 추정. No model retraining. Model hashes remain fixed. `docs/METHODOLOGY.md` contains the original frozen equations. Historical evidence is clearly marked in 02. Other archived figures and tables are kept for provenance.

이번 재실행 환경은 Linux Python 3.13.5 / scikit-learn 1.8.0으로, 1.9.1 체크포인트 로딩 시 버전 경고가 있었다. 91건 범주 출력이 기존 보관 EXE 결과와 모두 일치하고 최대 판정 점수 차이 1.89e-15, 품질 점수 차이 2.03e-13이었다. 원본과 변환 후 판정 차이 1.11e-16, 품질 7.11e-15 (CSV 출력 재파싱 포함). 공식 로컬 사용 시 기존 uv.lock 환경을 권장한다.
