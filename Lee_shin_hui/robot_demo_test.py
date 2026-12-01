"""IC-PBL: 로봇 동작 성공/실패 분류, 군집화, 품질 점수 계산.

기존 Robot_Demo_v2의 알고리즘을 유지하고 GUI/BAT 없이 한 파일로 정리한 버전.
설치: python -m pip install numpy pandas scipy scikit-learn joblib
실행: python robot_demo.py
명령행: python robot_demo.py train 26_2_machinelearning_1st_data.zip --seed 42 --repeats 50
        python robot_demo.py predict test.zip
        python robot_demo.py test test.zip --labels labels.csv
        python robot_demo.py train_test train.zip test.zip

CSV의 관절 로그만 사용한다. 영상, 데이터 증강, 파일명 등의 식별자는 특징으로 쓰지 않는다.
"""

import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, precision_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ============================================================
# 0. 실행 설정: VS Code에서 이 부분만 수정하고 실행해도 된다.
# ============================================================
ROOT = Path(__file__).resolve().parent
MODE = "train"  # train / predict / test / train_test
TRAIN_DATA = ROOT / "26_2_machinelearning_1st_data.zip"
TEST_DATA = ROOT / "test_data.zip"  # CSV, ZIP 또는 폴더 경로
TEST_LABELS = None  # 별도 정답 CSV 경로. success/fail 폴더 형식이면 None
START_SEED = 42
REPEATS = 50
RESULT_DIR = ROOT / "robot_results"

JOINTS = [
    "sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r",
    "hand_index", "hand_middle", "hand_pinky", "hand_ring",
    "hand_thumb_y", "hand_thumb_p",
]
MODEL_NAMES = ["A_Ridge", "B_SVM", "C_LDA", "Ensemble"]


# ============================================================
# 1. CSV 읽기: 파일 하나를 독립적인 에피소드 하나로 취급
# ============================================================
def read_episodes(path, exclude_file=None):
    """CSV, ZIP 또는 폴더에서 (이름, 평가용 정답, DataFrame)을 반환."""
    path = Path(path)

    def get_label(name):
        # 폴더명은 학습/평가 정답에만 사용. 모델 특징에는 포함하지 않는다.
        parents = [part.lower() for part in Path(name).parts[:-1]]
        if "success" in parents:
            return 1
        if "fail" in parents:
            return 0
        return None

    if path.is_dir():
        for file in sorted(path.rglob("*.csv")):
            if exclude_file is not None and file.resolve() == Path(exclude_file).resolve():
                continue
            name = str(file.relative_to(path))
            yield name, get_label(str(file)), pd.read_csv(file)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.lower().endswith(".csv"):
                    yield name, get_label(name), pd.read_csv(io.BytesIO(archive.read(name)))
    elif path.suffix.lower() == ".csv":
        yield path.name, get_label(str(path)), pd.read_csv(path)
    else:
        raise ValueError("CSV, ZIP 또는 CSV 폴더를 지정하세요.")


def detect_grasp_release(left_state):
    """네 손가락의 평균 굽힘으로 가장 긴 닫힘 구간을 찾는다."""
    hand = left_state[:, 7:11].mean(axis=1)
    threshold = 0.5 * np.quantile(hand, 0.95)
    closed = hand > threshold
    changes = np.diff(np.r_[False, closed, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if len(starts) == 0:
        raise ValueError("손가락 닫힘 구간을 찾지 못했습니다.")
    longest = np.argmax(ends - starts)
    grasp = int(starts[longest])
    release = int(ends[longest])
    if release <= grasp or release >= len(hand):
        raise ValueError("완전한 잡기/방출 추정 구간이 없습니다.")
    # 실제 접촉센서나 물체 위치가 아니라 관절값 기반 추정 시점이다.
    return grasp, release


def interpolate(series, grid):
    """각 관절의 시계열을 지정한 프레임 위치에서 보간한다."""
    frames = np.arange(len(series))
    return np.stack([np.interp(grid, frames, channel) for channel in series.T], axis=1)


# ============================================================
# 2. 특징 추출: 같은 CSV를 세 가지 관점으로 표현
# ============================================================
def extract_features(df):
    df = df.sort_values("timestamp").reset_index(drop=True)
    t = df["timestamp"].to_numpy(float)
    n = len(t)
    if n < 11 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("timestamp가 유효하지 않거나 프레임이 부족합니다.")
    dt = float(np.median(np.diff(t)))  # 원본 로그는 약 30 Hz

    left = df[["state.l_" + joint for joint in JOINTS]].to_numpy(float)
    left_action = df[["action.l_" + joint for joint in JOINTS]].to_numpy(float)
    right = df[["state.r_" + joint for joint in JOINTS]].to_numpy(float)
    right_action = df[["action.r_" + joint for joint in JOINTS]].to_numpy(float)
    if not np.all(np.isfinite(np.column_stack([left, left_action, right, right_action]))):
        raise ValueError("관절 데이터에 결측 또는 비정상 값이 있습니다.")

    # 동일한 관절 로그가 이름만 변경되어 테스트에 들어오는지 검사한다.
    # 해시는 중복 확인에만 사용하며 분류 특징으로는 사용하지 않는다.
    raw = np.ascontiguousarray(np.column_stack([t, left, left_action, right, right_action]), dtype="<f8")
    fingerprint = hashlib.sha256(raw.tobytes()).hexdigest()

    # Savitzky-Golay 필터: 미분 시 측정 잡음이 증폭되는 것을 완화한다.
    q = savgol_filter(left, window_length=11, polyorder=2, axis=0)
    a = savgol_filter(left_action, window_length=11, polyorder=2, axis=0)
    grasp, release = detect_grasp_release(q)
    velocity = np.gradient(q, dt, axis=0)  # 각속도 = 관절각의 시간 미분
    acceleration = np.gradient(velocity, dt, axis=0)  # 각가속도

    # Model A: 접근, 운반, 방출/복귀 구간을 각각 32지점으로 정렬.
    # 96지점 × 왼쪽 13관절 = 1,248개 속도 특징.
    grid = np.concatenate([
        np.linspace(0, grasp, 32, endpoint=False),
        np.linspace(grasp, release, 32, endpoint=False),
        np.linspace(release, n - 1, 32),
    ])
    A = interpolate(velocity, grid).flatten()

    # Model B: 방출 직전 45프레임(약 1.5초)과 방출 추정 프레임.
    # 46 × 13 행렬을 보존해 시계열 거리 계산에 이용한다.
    B = interpolate(q, np.arange(release - 45, release + 1))

    # Model C: 기존 실험에서 선택한 물리적으로 해석 가능한 4개 특징.
    C = np.array([
        q[release, 1] - q[grasp, 1],  # 운반 중 왼쪽 어깨 roll 변화량
        np.sqrt(np.mean(acceleration[release:, 6] ** 2)),  # 방출 후 손목 roll RMS 가속도
        np.mean(q[grasp:release + 1, 3] - a[grasp:release + 1, 3]),  # 팔꿈치 pitch 추종 오차
        np.mean(q[grasp:release + 1, 7]),  # 운반 중 검지 평균 관절 위치
    ])

    # 군집화 및 품질 점수에는 기존 v2의 양팔/양손 전체 요약 특징을 유지.
    arms = np.column_stack([left[:, :7], right[:, :7]])
    commands = np.column_stack([left_action[:, :7], right_action[:, :7]])
    hands = np.column_stack([left[:, 7:], right[:, 7:]])
    speed = np.linalg.norm(np.diff(arms, axis=0) / dt, axis=1)
    m = max(1, int(len(speed) * 0.2))
    cluster = np.array([
        t[-1] - t[0],                        # 전체 작업 시간
        np.abs(np.diff(arms, axis=0)).sum(),  # 팔 관절 총 이동량
        speed.mean(),                        # 평균 속도 크기
        np.abs(arms - commands).mean(),      # 평균 명령 추종 차이
        speed[-m:].mean(),                   # 마지막 20% 평균 속도
        np.abs(np.diff(hands, axis=0)).sum(), # 손 관절 활동량
    ])
    quality = np.array([speed[-m:].mean() / max(speed[:m].mean(), 1e-9), cluster[-1]])
    return {"A": A, "B": B, "C": C, "cluster": cluster, "quality": quality,
            "grasp_sec": float(t[grasp] - t[0]), "release_sec": float(t[release] - t[0]),
            "fingerprint": fingerprint}


def load_training_data(path):
    rows = []
    for name, label, df in read_episodes(path):
        if label is None:
            raise ValueError(f"학습 CSV는 success 또는 fail 폴더에 있어야 합니다: {name}")
        rows.append((Path(name).stem, label, extract_features(df)))
    rows.sort(key=lambda row: row[0])
    ids = [row[0] for row in rows]
    y = np.array([row[1] for row in rows], dtype=int)
    if len(set(ids)) != len(ids):
        raise ValueError("중복 에피소드 이름이 있습니다.")
    if len(rows) < 15 or min(np.sum(y == 0), np.sum(y == 1)) < 5:
        raise ValueError("5겹 교차검증을 위한 학습 데이터가 부족합니다.")
    X = {key: np.stack([row[2][key] for row in rows]) for key in ("A", "B", "C", "cluster", "quality")}
    fingerprints = [row[2]["fingerprint"] for row in rows]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("학습 데이터에 동일 관절 로그가 중복되어 있습니다.")
    return X, y, ids, fingerprints


# ============================================================
# 3. Model B의 시계열 커널
# ============================================================
def time_series_distance(x, z):
    # 각 관절마다 동일 시간 지점 사이의 평균 제곱 거리 계산.
    return np.stack([cdist(x[:, :, c], z[:, :, c], "sqeuclidean") / x.shape[1]
                     for c in range(x.shape[2])])


def rbf_kernel(distances, scale):
    # 학습 집합의 거리 중앙값으로 관절별 크기를 정규화 후 RBF 유사도 계산.
    return np.exp(-(distances / scale[:, None, None]).mean(axis=0) / 2)


# ============================================================
# 4. 세 모델 학습 및 Hard Voting 앙상블
# ============================================================
def fit_models(X, y):
    # A: 상수 특징 제거 -> 표준화 -> ANOVA F-test 상위 12개 -> Ridge.
    # pipeline 내부의 변환은 fit에 전달된 학습 데이터로만 학습한다.
    ridge = make_pipeline(
        VarianceThreshold(1e-12), StandardScaler(),
        SelectKBest(f_classif, k=12), RidgeClassifier(alpha=10),
    ).fit(X["A"], y)

    # B: 시계열 유사도 행렬을 사용하는 SVM.
    distances = time_series_distance(X["B"], X["B"])
    scale = np.maximum(np.median(distances, axis=(1, 2)), 1e-10)
    svm = SVC(kernel="precomputed", C=5).fit(rbf_kernel(distances, scale), y)

    # C: 4개 특징 표준화 -> shrinkage LDA.
    lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    lda.fit(X["C"], y)
    return {"A": ridge, "B": svm, "B_train": X["B"], "B_scale": scale, "C": lda}


def predict_models(models, X):
    ridge = models["A"].predict(X["A"])
    distances = time_series_distance(X["B"], models["B_train"])
    svm = models["B"].predict(rbf_kernel(distances, models["B_scale"]))
    lda = models["C"].predict(X["C"])
    votes = np.column_stack([ridge, svm, lda])
    ensemble = (votes.sum(axis=1) >= 2).astype(int)
    return np.column_stack([votes, ensemble])


# ============================================================
# 5. 평가 지표 및 품질 점수
# ============================================================
def evaluate(y, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "failure_recall": float(tn / (tn + fp)) if tn + fp else None,
        "success_recall": float(tp / (tp + fn)) if tp + fn else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def quality_score(predictions, quality, bounds):
    # P: 세 모델 성공 투표 비율(보정된 확률이 아님)
    P = predictions[:, :3].mean(axis=1)
    # R, H: 학습 데이터의 10~90백분위수 기준 0~1 정규화
    normalized = np.clip((quality - bounds[0]) / np.maximum(bounds[1] - bounds[0], 1e-9), 0, 1)
    R, H = normalized[:, 0], normalized[:, 1]
    # 탐색적 지표: 실제 연속형 품질 정답으로 검증된 점수가 아니다.
    return 100 * (0.70 * P + 0.20 * R + 0.10 * H)


# ============================================================
# 6. 반복 교차검증 및 전체 학습
# ============================================================
def train(path, seed=START_SEED, repeats=REPEATS, out=RESULT_DIR):
    if repeats < 1 or seed < 0 or seed + repeats - 1 >= 2**32:
        raise ValueError("시드 범위(0~4294967295) 및 반복 횟수를 확인하세요.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, ids, fingerprints = load_training_data(path)
    records, oof_records, score_records = [], [], []
    print(f"Training: {len(y)} episodes (success {sum(y)}, fail {len(y)-sum(y)})")

    # 시드마다 5개 검증 폴드에 대해 전체 에피소드를 한 번씩 예측한다.
    for current_seed in range(seed, seed + repeats):
        predictions = np.zeros((len(y), 4), dtype=int)
        scores = np.zeros(len(y))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=current_seed)
        for train_idx, valid_idx in cv.split(X["A"], y):
            X_train = {key: values[train_idx] for key, values in X.items()}
            X_valid = {key: values[valid_idx] for key, values in X.items()}
            models = fit_models(X_train, y[train_idx])
            predictions[valid_idx] = predict_models(models, X_valid)
            bounds = np.quantile(X_train["quality"], [0.1, 0.9], axis=0)
            scores[valid_idx] = quality_score(predictions[valid_idx], X_valid["quality"], bounds)

        for column, name in enumerate(MODEL_NAMES):
            records.append({"seed": current_seed, "model": name, **evaluate(y, predictions[:, column])})
        for i, episode in enumerate(ids):
            oof_records.append({"seed": current_seed, "episode": episode, "actual": int(y[i]),
                                **{name: int(predictions[i, j]) for j, name in enumerate(MODEL_NAMES)},
                                "score": round(float(scores[i]), 3)})
        score_records.append({"seed": current_seed, "success_mean": float(scores[y == 1].mean()),
                              "failure_mean": float(scores[y == 0].mean()), "auc": float(roc_auc_score(y, scores))})
        print(f"Seed {current_seed:>10}: Ensemble accuracy = {accuracy_score(y, predictions[:, 3]):.2%}")

    cv_table = pd.DataFrame(records)
    summary = cv_table.groupby("model")[["accuracy", "balanced_accuracy", "failure_recall", "success_recall"]].mean()
    summary["max_accuracy"] = cv_table.groupby("model").accuracy.max()
    best = cv_table.sort_values(["accuracy", "balanced_accuracy", "seed"], ascending=[False, False, True]).iloc[0]
    best_ensemble = cv_table[cv_table.model == "Ensemble"].sort_values(
        ["accuracy", "balanced_accuracy", "seed"], ascending=[False, False, True]).iloc[0]
    cv_table.to_csv(out / "cv_runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_records).to_csv(out / "cv_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "cv_summary.csv", encoding="utf-8-sig")
    pd.DataFrame(score_records).to_csv(out / "score_diagnostics.csv", index=False, encoding="utf-8-sig")
    print("\n=== Repeated 5-fold CV: average / maximum ===")
    print((summary * 100).round(2).to_string())
    print(f"Best observed: {best['model']} / seed {int(best['seed'])} / {best['accuracy']:.2%}")
    print(f"Best ensemble: seed {int(best_ensemble['seed'])} / {best_ensemble['accuracy']:.2%}")
    print("Best records are exploratory CV results, not independent test accuracy.")

    # 최종 예측 모델은 최고 시드의 일부 학습 모델이 아니라 전체 학습 데이터로 재학습.
    # 동일 데이터에서 Ridge/SVM/LDA는 결정적이며 시드는 CV 분할과 GMM에 영향.
    models = fit_models(X, y)

    # 7. 비지도 군집화: 성공/실패 레이블을 GMM의 입력으로 사용하지 않는다.
    scaler = StandardScaler().fit(X["cluster"])
    cluster_X = scaler.transform(X["cluster"])
    gmm = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=0.05,
                          n_init=8, random_state=seed).fit(cluster_X)
    groups = gmm.predict(cluster_X)
    order = np.argsort(gmm.means_[:, 0])
    labels = {int(order[0]): "Shorter motion", int(order[1]): "Longer motion"}
    cluster_table = pd.DataFrame({"episode": ids, "actual": y, "cluster": groups,
                                  "cluster_name": [labels[int(g)] for g in groups], "duration": X["cluster"][:, 0]})
    cluster_summary = cluster_table.groupby(["cluster", "cluster_name"]).agg(
        n=("episode", "size"), success=("actual", "sum"), duration=("duration", "mean")).reset_index()
    cluster_summary["success_rate"] = cluster_summary.success / cluster_summary.n
    cluster_summary.to_csv(out / "cluster_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== GMM clustering ===\n", cluster_summary.to_string(index=False))

    bundle = {"models": models, "cluster_scaler": scaler, "cluster_model": gmm,
              "cluster_labels": labels, "quality_bounds": np.quantile(X["quality"], [0.1, 0.9], axis=0),
              "training_episodes": ids, "training_fingerprints": fingerprints,
              "start_seed": seed, "repeats": repeats}
    joblib.dump(bundle, out / "model.joblib")
    (out / "summary.json").write_text(json.dumps({
        "start_seed": seed, "end_seed": seed + repeats - 1, "repeats": repeats,
        "n": len(y), "best_cv": best.to_dict(), "best_ensemble_cv": best_ensemble.to_dict(),
        "mean": summary.reset_index().to_dict(orient="records"),
        "warning": "Exploratory CV after feature/ensemble discovery; not independent test accuracy."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved model and validation results: {out}")


# ============================================================
# 8. 새로운 CSV 예측: 학습 모델을 고정하고 추론만 수행
# ============================================================
def read_test_labels(path):
    """별도 정답표: episode,label 열. label은 success/fail 또는 1/0."""
    if path is None:
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"episode", "label"}.issubset(table.columns):
        raise ValueError("정답 CSV에는 episode,label 열이 필요합니다.")
    labels = {}
    for episode, label in table[["episode", "label"]].itertuples(index=False, name=None):
        key = Path(episode.strip().replace("\\", "/")).stem
        label = label.strip().lower()
        if not key or label not in {"success", "fail", "1", "0"}:
            raise ValueError(f"잘못된 정답표 항목: {episode}, {label}")
        if key in labels:
            raise ValueError(f"정답표에 중복 에피소드가 있습니다: {key}")
        labels[key] = int(label in {"success", "1"})
    return labels


def predict(path, model_path, output_path, labels_path=None, test_mode=False):
    # 테스트에서는 fit을 호출하지 않는다. 이미 학습한 모델/정규화 기준만 사용.
    if not Path(model_path).is_file():
        raise FileNotFoundError("학습된 model.joblib이 없습니다. train을 먼저 실행하세요.")
    bundle = joblib.load(model_path)  # 자신이 생성한 모델 파일만 열 것
    labels = read_test_labels(labels_path)
    training_hashes = set(bundle.get("training_fingerprints", []))
    training_ids = set(bundle["training_episodes"])
    seen_ids, seen_hashes, rows = set(), set(), []
    for name, folder_label, df in read_episodes(path, exclude_file=labels_path):
        episode_id = Path(name.replace("\\", "/")).stem
        if episode_id in seen_ids:
            raise ValueError(f"테스트셋에 중복 에피소드 이름이 있습니다: {episode_id}")
        seen_ids.add(episode_id)
        actual = labels.get(episode_id, folder_label)
        if episode_id in labels and folder_label is not None and folder_label != actual:
            raise ValueError(f"정답표와 폴더의 라벨이 다릅니다: {name}")
        try:
            features = extract_features(df)
            fingerprint = features["fingerprint"]
            duplicate = fingerprint in seen_hashes
            seen_hashes.add(fingerprint)
            X = {key: np.array([features[key]]) for key in ("A", "B", "C", "cluster", "quality")}
            votes = predict_models(bundle["models"], X)
            group = int(bundle["cluster_model"].predict(bundle["cluster_scaler"].transform(X["cluster"]))[0])
            score = quality_score(votes, X["quality"], bundle["quality_bounds"])[0]
            name_overlap = episode_id in training_ids
            # 예전 모델에는 해시가 없으므로 같은 이름이면 보수적으로 제외한다.
            overlaps = fingerprint in training_hashes if training_hashes else name_overlap
            rows.append({"episode": name, **{k: int(votes[0, j]) for j, k in enumerate(MODEL_NAMES[:3])},
                         "prediction": int(votes[0, 3]), "result": "SUCCESS" if votes[0, 3] else "FAIL",
                         "success_votes": int(votes[0, :3].sum()), "cluster": group,
                         "cluster_name": bundle["cluster_labels"][group], "score": round(float(score), 2),
                         "grasp_sec": round(features["grasp_sec"], 2), "release_sec": round(features["release_sec"], 2),
                         "actual": actual, "correct": None if actual is None else int(votes[0, 3]) == actual,
                         "same_training_id": name_overlap, "overlaps_training": overlaps,
                         "duplicate_test_log": duplicate, "error": ""})
        except Exception as exc:
            rows.append({"episode": name, "actual": actual, "error": str(exc)})
    if not rows:
        raise ValueError("CSV 파일이 없습니다.")
    unused = set(labels) - seen_ids
    if unused:
        print(f"Warning: {len(unused)} labels did not match an input episode: {sorted(unused)}")
    results = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(results.to_string(index=False))
    print(f"Saved predictions: {output_path}")

    # 정답을 읽는 것은 여기의 평가뿐이다. 예측과 품질 점수에는 영향을 주지 않는다.
    valid = results[results.error == ""].copy()
    labeled = valid[valid.actual.notna()].copy()
    if not training_hashes:
        print("Warning: old model without training fingerprints. Retrain for duplicate-content detection.")
    if len(valid) and valid.same_training_id.any():
        print("Warning: some episode IDs match training IDs; check dataset provenance.")
    eligible = labeled[~labeled.overlaps_training.astype(bool) & ~labeled.duplicate_test_log.astype(bool)] if len(labeled) else labeled
    counts = {"input": len(results), "predicted": len(valid), "labeled": len(labeled),
              "evaluation_count": len(eligible), "errors": len(results) - len(valid),
              "unlabeled": len(valid) - len(labeled),
              "excluded_overlap_or_duplicate": len(labeled) - len(eligible)}
    print("\n=== Test coverage ===")
    print(counts)
    metrics = []
    if len(eligible):
        y = eligible.actual.to_numpy(dtype=int)
        for name, col in zip(MODEL_NAMES, MODEL_NAMES[:3] + ["prediction"]):
            p = eligible[col].to_numpy(dtype=int)
            m = evaluate(y, p)
            # 두 종류가 모두 존재해야 균형 정확도를 해석할 수 있다.
            if len(np.unique(y)) < 2:
                m["balanced_accuracy"] = None
            metrics.append({"model": name, "n": len(y), "correct": int((y == p).sum()), **m,
                            "failure_precision": float(precision_score(y, p, pos_label=0, zero_division=0)) if np.any(p == 0) else None,
                            "success_precision": float(precision_score(y, p, pos_label=1, zero_division=0)) if np.any(p == 1) else None,
                            "failure_f1": float(f1_score(y, p, pos_label=0, zero_division=0)) if np.any(y == 0) or np.any(p == 0) else None,
                            "success_f1": float(f1_score(y, p, pos_label=1, zero_division=0)) if np.any(y == 1) or np.any(p == 1) else None})
        table = pd.DataFrame(metrics)
        print("\n=== Held-out test metrics (0=fail, 1=success) ===")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        m = metrics[-1]
        print(f"\nEnsemble accuracy: {m['accuracy']:.2%} ({m['correct']}/{m['n']})")
        print("Confusion matrix: rows=actual fail/success, columns=predicted fail/success")
        print(np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]]))
        if len(eligible) != len(results):
            print("Warning: metrics cover only eligible labeled episodes, not the entire input.")
        if not training_hashes:
            print("Warning: independence not checked by content; these metrics are provisional.")
        print("Model remains fixed; test labels were not used in training or selection.")
    else:
        print("No eligible labeled test episodes: accuracy cannot be computed.")
    # 항상 결과를 덮어써 이전 테스트의 수치가 남지 않도록 한다.
    metrics_path = output_path.with_name(output_path.stem + "_metrics.csv")
    pd.DataFrame(metrics, columns=list(metrics[0]) if metrics else ["model", "n", "accuracy"]).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    report_path = output_path.with_name(output_path.stem + "_summary.json")
    report_path.write_text(json.dumps({"coverage": counts, "metrics": metrics, "training_hash_check": bool(training_hashes)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved evaluation: {metrics_path}, {report_path}")
    if test_mode and not len(eligible):
        print("Test requires new episodes with known labels. Predictions are saved, but no valid test accuracy is available.")
    return results


# ============================================================
# 9. 실행: 학습 / 예측 / 독립 테스트 / 학습 후 테스트
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="CSV-only robot action evaluation")
    sub = parser.add_subparsers(dest="mode")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("data", type=Path, nargs="?", default=TRAIN_DATA)
    train_parser.add_argument("--seed", type=int, default=START_SEED)
    train_parser.add_argument("--repeats", type=int, default=REPEATS)
    train_parser.add_argument("--out", type=Path, default=RESULT_DIR)
    for mode in ("predict", "test"):
        command = sub.add_parser(mode)
        command.add_argument("data", type=Path, nargs="?", default=TEST_DATA)
        command.add_argument("--model", type=Path, default=RESULT_DIR / "model.joblib")
        command.add_argument("--labels", type=Path, default=TEST_LABELS)
        command.add_argument("--out", type=Path, default=RESULT_DIR / ("test_predictions.csv" if mode == "test" else "predictions.csv"))
    both = sub.add_parser("train_test")
    both.add_argument("train_data", type=Path, nargs="?", default=TRAIN_DATA)
    both.add_argument("test_data", type=Path, nargs="?", default=TEST_DATA)
    both.add_argument("--seed", type=int, default=START_SEED)
    both.add_argument("--repeats", type=int, default=REPEATS)
    both.add_argument("--labels", type=Path, default=TEST_LABELS)
    both.add_argument("--out", type=Path, default=RESULT_DIR)
    args = parser.parse_args()
    if args.mode == "train":
        train(args.data, args.seed, args.repeats, args.out)
    elif args.mode in ("predict", "test"):
        predict(args.data, args.model, args.out, args.labels, test_mode=args.mode == "test")
    elif args.mode == "train_test":
        train(args.train_data, args.seed, args.repeats, args.out)
        predict(args.test_data, args.out / "model.joblib", args.out / "test_predictions.csv", args.labels, test_mode=True)
    elif MODE == "train":
        train(TRAIN_DATA)
    elif MODE in ("predict", "test"):
        predict(TEST_DATA, RESULT_DIR / "model.joblib", RESULT_DIR / ("test_predictions.csv" if MODE == "test" else "predictions.csv"), TEST_LABELS, test_mode=MODE == "test")
    elif MODE == "train_test":
        train(TRAIN_DATA)
        predict(TEST_DATA, RESULT_DIR / "model.joblib", RESULT_DIR / "test_predictions.csv", TEST_LABELS, test_mode=True)
    else:
        raise ValueError("MODE must be train, predict, test or train_test")


if __name__ == "__main__":
    main()
