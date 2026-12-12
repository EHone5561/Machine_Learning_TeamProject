
"""Paired holdout, repeated nested evaluation and acquisition-order sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .data import reference_data
from .features import COORD_NAMES
from .models import DOMAINS, fit_classifier, predict_classifier, subset
from .splits import acquisition_splits, holdout_split, stratified_splits

DEFAULT_SEEDS = (42, 52, 2026, 102, 701, 43, 57, 86, 110, 160)
PROTOCOLS = {"holdout": "고정 68/23 분할", "repeated": "반복 층화 교차검증",
             "ordered": "수집 순서 구간 검증"}


def evaluation_jobs(audit, seed, repeats, test_fraction, include_ordered):
    train, valid = holdout_split(audit, test_fraction, seed)
    yield "holdout", seed, 1, train, valid
    offsets = [n - DEFAULT_SEEDS[0] for n in DEFAULT_SEEDS]
    seeds = [seed + offset for offset in offsets[:repeats]]
    seeds.extend(seed + 10000 + i for i in range(max(0, repeats - len(seeds))))
    for item in seeds:
        for fold, (train, valid) in enumerate(stratified_splits(audit, item), 1):
            yield "repeated", item, fold, train, valid
    if include_ordered:
        for fold, (train, valid) in enumerate(acquisition_splits(audit), 1):
            yield "ordered", seed, fold, train, valid


def grouped_metrics(predictions):
    combined = pd.concat([predictions.assign(scope="all"), predictions.assign(scope=predictions["domain"])])
    metrics = []
    for (protocol, model, seed, scope), group in combined.groupby(["protocol", "model", "seed", "scope"], sort=False):
        y, decision, scores = group["y"], group["predicted"], group["success_score"]
        metrics.append({
            "protocol": protocol, "model": model, "seed": seed, "scope": scope,
            "n": len(group), "correct": int((y == decision).sum()), "accuracy": float((y == decision).mean()),
            "balanced_accuracy": balanced_accuracy_score(y, decision),
            "auc": roc_auc_score(y, scores) if y.nunique() == 2 else np.nan,
            "success_recall": recall_score(y, decision, pos_label=1, zero_division=0),
            "failure_recall": recall_score(y, decision, pos_label=0, zero_division=0),
            "gate_accuracy": float(group["environment_correct"].mean()),
        })
    per_seed = pd.DataFrame(metrics)
    keys = ["protocol", "model", "scope"]
    average = per_seed.groupby(keys, sort=False).agg(
        episodes=("n", "first"), repetitions=("seed", "size"), accuracy=("accuracy", "mean"),
        accuracy_min=("accuracy", "min"), accuracy_max=("accuracy", "max"),
        balanced_accuracy=("balanced_accuracy", "mean"), auc=("auc", "mean"),
        success_recall=("success_recall", "mean"), failure_recall=("failure_recall", "mean"),
        gate_accuracy=("gate_accuracy", "mean"),
    ).reset_index()
    return average, per_seed


def compare(data_root, output_dir, *, seed=42, repeats=10, test_fraction=.25, include_ordered=True,
            methods=("compact", "coordination"), progress=print):
    x, audit, _ = reference_data(data_root)
    predictions, selections = [], []
    with threadpool_limits(limits=1):
        for protocol, split_seed, fold, train, valid in evaluation_jobs(
                audit, seed, repeats, test_fraction, include_ordered):
            if fold == 1 and progress is not None:
                progress(f"{PROTOCOLS[protocol]} · 시드 {split_seed}")
            used = audit.iloc[train]
            held = audit.iloc[valid]
            if set(used["digest"]).intersection(held["digest"]):
                raise RuntimeError("같은 관절 로그가 학습과 평가에 함께 포함됐습니다.")
            x_fit, x_test = subset(x, train), subset(x, valid)
            for method in methods:
                packet = fit_classifier(x_fit, used, split_seed, method)
                predicted = pd.DataFrame(predict_classifier(packet, x_test))
                predicted = predicted.assign(protocol=protocol, seed=split_seed, fold=fold, model=method,
                                             y=held["y"].to_numpy(), domain=held["domain"].to_numpy(),
                                             file=held["file"].to_numpy())
                predicted["predicted"] = (predicted["success_score"] >= .5).astype(int)
                predicted["correct"] = predicted["predicted"].eq(predicted["y"])
                predicted["environment_correct"] = predicted["inferred_environment"].eq(predicted["domain"])
                predictions.append(predicted)
                for domain in DOMAINS:
                    expert = packet["experts"][domain]
                    for name, weight in expert["weights"].items():
                        fitted = expert["models"][name]
                        selected = []
                        if name != "compact" and "selectkbest" in fitted["model"].named_steps:
                            if fitted["fields"] == ("coord",):
                                keep = fitted["model"].named_steps["selectkbest"].get_support(indices=True)
                                selected = [COORD_NAMES[i] for i in keep]
                        selections.append(dict(protocol=protocol, seed=split_seed, fold=fold, model=method,
                                               domain=domain, expert=name, weight=weight,
                                               threshold=expert["threshold"],
                                               coordination_pairs=" | ".join(selected)))
    all_predictions = pd.concat(predictions, ignore_index=True)
    summary, by_seed = grouped_metrics(all_predictions)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("metrics", summary), ("metrics_per_seed", by_seed),
                        ("evaluation_predictions", all_predictions), ("expert_selections", pd.DataFrame(selections)),
                        ("dataset_audit", audit.drop(columns="digest"))):
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    return summary