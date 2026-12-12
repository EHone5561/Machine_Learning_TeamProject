
"""Train, hold out, and predict through the same episode-level pipeline."""

from dataclasses import dataclass
from pathlib import Path
from random import Random, randint
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import DOMAIN_FOLDERS, reference_data, test_inputs
from .features import episode_features, feature_matrices
from .models import MODEL_FORMAT, fit_classifier, predict_classifier, subset
from .motion import fit_motion, predict_motion
from .splits import holdout_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = next(
    (candidate for candidate in (PROJECT_DIR, *PROJECT_DIR.parents[:2])
     if all((candidate / name / suffix).is_dir() or (candidate / (name + ".zip")).is_file()
            for name, suffix in DOMAIN_FOLDERS.values())),
    PROJECT_DIR.parent,
)
DEFAULT_OUTPUT = PROJECT_DIR / "results"
DEFAULT_MODEL = PROJECT_DIR / "models" / "alice_m1.joblib"
DEFAULT_HOLDOUT_SEED_RANGE = (40, 55)
DEFAULT_REPEAT_COUNT = 10
METHOD_LABELS = {"compact": "Compact Soft-MoE (비교 기준)",
                 "adaptive": "내부 검증 선택형",
                 "coordination": "Coordination Soft-MoE"}


@dataclass(frozen=True)
class Run:
    predictions: pd.DataFrame
    counts: dict
    model: dict
    file: Path


def validate_parameters(method, threshold):
    if method not in METHOD_LABELS:
        raise ValueError(f"학습 방법을 확인해 주세요. {method}")
    if not 0 <= threshold <= 1:
        raise ValueError("성공 판정 기준은 0~1이어야 합니다.")


def fit_packet(x, audit, seed=42, method="coordination"):
    classifier = fit_classifier(x, audit, seed, method)
    motion = fit_motion(x["motion"], seed)
    return {"format": MODEL_FORMAT, "classifier": classifier, "motion": motion, "seed": seed,
            "method": method, "training_fingerprints": frozenset(audit["digest"]),
            "n_train": len(audit)}


def save_packet(packet, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        joblib.dump(packet, temp, compress=3)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def train_full(data_root=DEFAULT_DATA, model_path=DEFAULT_MODEL, *, seed=42, method="coordination"):
    validate_parameters(method, .5)
    x, audit, _ = reference_data(data_root)
    with threadpool_limits(limits=1):
        packet = fit_packet(x, audit, seed, method)
    save_packet(packet, model_path)
    return packet


def predict_packet(packet, x, threshold):
    scores = predict_classifier(packet["classifier"], x)
    quality = predict_motion(packet["motion"], x["motion"], scores["success_score"])
    return pd.DataFrame({"prediction": np.where(scores["success_score"] >= threshold, "success", "fail"),
                         **scores, **quality})


def finalize(frame, packet, output):
    for column in ("prediction", "success_score"):
        if column not in frame:
            frame[column] = np.nan
    known = frame["actual"].notna()
    evaluated = known & ~frame["was_seen_in_train"]
    valid = frame["status"].eq("ok")
    matches = frame["prediction"].eq(frame["actual"]) & valid
    frame["seed"] = packet["seed"]
    frame["evaluation_eligible"] = evaluated
    frame["correct"] = matches.astype("boolean").where(evaluated)
    scored = int(evaluated.sum())
    hits = int((evaluated & matches).sum())
    counts = {
        "files": len(frame), "processing_failed": int((~valid).sum()),
        "training_overlap": int(frame["was_seen_in_train"].sum()),
        "scored": scored, "correct": hits,
        "misclassified": int((evaluated & valid & ~matches).sum()),
        "scored_processing_failed": int((evaluated & ~valid).sum()),
        "accuracy": hits / scored if scored else None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    return Run(frame, counts, packet, output)


def holdout(data_root=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, *, seed=None, test_fraction=.25,
            seed_range=DEFAULT_HOLDOUT_SEED_RANGE, method="coordination", threshold=.5):
    validate_parameters(method, threshold)
    # An explicit seed reproduces the same split; an omitted seed draws one per run.
    if seed is None:
        seed = randint(*seed_range)
    x, audit, _ = reference_data(data_root)
    train, valid = holdout_split(audit, test_fraction, seed)
    with threadpool_limits(limits=1):
        packet = fit_packet(subset(x, train), audit.iloc[train], seed, method)
        result = predict_packet(packet, subset(x, valid), threshold)
    rows = audit.iloc[valid][["file", "domain", "y", "active_hand", "working_hand_clear", "release_found"]].reset_index(drop=True)
    rows["actual"] = rows.pop("y").map({0: "fail", 1: "success"})
    rows["status"] = "ok"
    rows["was_seen_in_train"] = False
    return finalize(pd.concat([rows, result], axis=1), packet, Path(output_dir) / "holdout_predictions.csv")


def repeat_holdout(data_root=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, *, repeats=DEFAULT_REPEAT_COUNT,
                   seed=None, test_fraction=.25, seed_range=DEFAULT_HOLDOUT_SEED_RANGE,
                   method="coordination", threshold=.5):
    """Train and score a fresh classifier once for each distinct sampled split seed."""
    validate_parameters(method, threshold)
    low, high = seed_range
    if not 1 <= repeats <= high - low + 1:
        raise ValueError(f"{low}~{high}에서 서로 다른 시드를 고르려면 반복 횟수를 1~{high - low + 1}로 설정하세요.")
    seeds = Random(seed).sample(range(low, high + 1), repeats)

    x, audit, _ = reference_data(data_root)
    y = audit["y"].to_numpy()
    rows = []
    with threadpool_limits(limits=1):
        for trial, split_seed in enumerate(seeds, 1):
            train, valid = holdout_split(audit, test_fraction, split_seed)
            packet = fit_classifier(subset(x, train), audit.iloc[train], split_seed, method)
            score = predict_classifier(packet, subset(x, valid))["success_score"]
            correct = int(np.count_nonzero((score >= threshold).astype(int) == y[valid]))
            rows.append({"trial": trial, "seed": split_seed, "train_n": len(train), "test_n": len(valid),
                         "correct": correct, "accuracy": correct / len(valid)})
    summary = pd.DataFrame(rows)
    destination = Path(output_dir) / "repeat_holdout_summary.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(destination, index=False, encoding="utf-8-sig")
    return summary


def print_repeat_summary(summary, display_table=None):
    table = summary.rename(columns={"trial": "회차", "seed": "시드", "train_n": "학습 개수",
                                    "test_n": "테스트 개수", "correct": "정답 개수", "accuracy": "정확도"})
    table["정확도"] = table["정확도"].map(lambda value: f"{value:.1%}")
    if display_table is None:
        print(table.to_string(index=False))
    else:
        display_table(table)
    print(f"최종 평균 정확도 {summary['accuracy'].mean():.1%} ({len(summary)}회 평균)")


def input_features(files, label_by_key, training_digests):
    records, features, positions = [], [], []
    for entry in files:
        label = label_by_key.get(entry.key)
        row = {"file": entry.key, "actual": {0: "fail", 1: "success"}.get(label), "was_seen_in_train": False}
        try:
            with entry.open() as handle:
                feature = episode_features(handle)
        except (ValueError, OSError, KeyError, BadZipFile) as error:
            records.append({**row, "status": "error", "message": str(error)})
            continue
        digest = feature["meta"]["digest"]
        public = {key: value for key, value in feature["meta"].items() if key != "digest"}
        records.append({**row, **public, "status": "ok", "was_seen_in_train": digest in training_digests})
        positions.append(len(records) - 1)
        features.append(feature)
    return records, features, positions


def test(source, labels=None, *, data_root=DEFAULT_DATA, model_path=DEFAULT_MODEL,
         output_dir=DEFAULT_OUTPUT, seed=42, method="coordination", threshold=.5):
    validate_parameters(method, threshold)
    files, labels_by_key = test_inputs(source, labels)
    model_path = Path(model_path)
    packet = joblib.load(model_path) if model_path.is_file() else train_full(data_root, model_path, seed=seed, method=method)
    if packet.get("format") != MODEL_FORMAT:
        raise ValueError("현재 형식의 모델이 필요합니다. train 모드로 다시 학습하세요.")
    records, features, positions = input_features(files, labels_by_key, packet["training_fingerprints"])
    if positions:
        with threadpool_limits(limits=1):
            predictions = predict_packet(packet, feature_matrices(features), threshold)
        for i, score in zip(positions, predictions.to_dict("records")):
            records[i].update(score)
    return finalize(pd.DataFrame(records), packet, Path(output_dir) / "test_predictions.csv")


def model_details(packet):
    return {domain: expert["weights"] for domain, expert in packet["classifier"]["experts"].items()}


def print_summary(run):
    name = METHOD_LABELS[run.model["method"]]
    c = run.counts
    print(f"모델 {name} · 시드 {run.model['seed']} · 학습 {run.model['n_train']}개 · 입력 {c['files']}개")
    print(f"처리 실패 {c['processing_failed']}개 · 학습 로그와 일치 {c['training_overlap']}개")
    destination = run.file.relative_to(PROJECT_DIR) if run.file.is_relative_to(PROJECT_DIR) else run.file
    print(f"결과 CSV · {destination}")
    if c["scored"]:
        print(f"채점 {c['scored']}개 · 정답 {c['correct']}개 · 오분류 {c['misclassified']}개"
              f" · 채점 대상 처리 실패 {c['scored_processing_failed']}개")
        print(f"최종 정확도 {c['accuracy']:.1%} ({c['correct']}/{c['scored']}개)")
    else:
        print("정확도 계산에는 학습과 겹치지 않는 정답 라벨 데이터가 필요합니다.")
