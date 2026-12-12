
"""Compact reference model and training-fold selection of regularized experts."""

from itertools import combinations
import warnings

import numpy as np
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .splits import stratified_splits

DOMAINS = ("real", "sim")
MODEL_FORMAT = "alice1-expert-selection-1"
SPECS = {
    "grasp_svm": (("grasp",), "svm", 4., 0),
    "combined_sparse": (("coord", "signed_compact", "behavior"), "logit", .1, 10),
    "combined_ridge": (("coord", "signed_compact", "behavior"), "logit", .08, 0),
    "behavior_qda": (("behavior",), "qda", .5, 3),
    "coord21": (("coord",), "logit", .10, 0),
    "coord10": (("coord",), "logit", .10, 10),
    "coord10_flexible": (("coord",), "logit", .8, 10),
    "phase_coord": (("coord", "carry_coord"), "logit", .2, 0),
}
CANDIDATES = {
    "real": ("compact", "grasp_svm", "combined_sparse", "combined_ridge", "behavior_qda"),
    "sim": ("compact", "coord21", "coord10", "coord10_flexible", "phase_coord"),
}
TITLES = {
    "compact": "Compact",
    "grasp_svm": "잡기 자세 RBF-SVM",
    "combined_sparse": "운동·협응 상위 10개 LR",
    "combined_ridge": "운동·협응 L2 LR",
    "behavior_qda": "동작 요약 PCA-QDA",
    "coord21": "협응 21개 LR",
    "coord10": "협응 상위 10개 LR",
    "coord10_flexible": "협응 상위 10개 약한 규제 LR",
    "phase_coord": "전체·운반 협응 LR",
}


def subset(x, index):
    return {name: values[index] for name, values in x.items()}


def logistic(c):
    return LogisticRegression(C=c, max_iter=1500)


def compact_specs(domain):
    if domain == "real":
        return (
            ((2, 3), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ((2, 3), logistic(.3)),
        )
    return (
        ((0, 1, 2, 3), SVC(C=1., gamma="scale")),
        ((0, 1, 2, 3), SVC(C=1., gamma=.5)),
        ((0, 1, 3), SVC(C=1., gamma="scale")),
        ((0, 1, 2, 3), SVC(C=1., gamma=.2)),
    )


def blocks(x, names):
    return np.column_stack([x[name] for name in names])


def fit_expert(name, domain, x, y, historical=False):
    if name == "compact":
        field = "compact" if historical else "signed_compact"
        fitted = [(columns, make_pipeline(StandardScaler(), estimator).fit(x[field][:, columns], y))
                  for columns, estimator in compact_specs(domain)]
        return {"name": name, "field": field, "members": fitted}

    fields, kind, value, dimension = SPECS[name]
    steps = [StandardScaler()]
    if kind == "qda":
        steps.extend([PCA(n_components=dimension), QuadraticDiscriminantAnalysis(reg_param=value)])
    else:
        if dimension:
            steps.append(SelectKBest(f_classif, k=dimension))
        steps.append(logistic(value) if kind == "logit" else SVC(C=value, gamma="scale"))
    model = make_pipeline(*steps)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Features .* are constant\.")
        warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
        model.fit(blocks(x, fields), y)
    return {"name": name, "fields": fields, "model": model}


def model_score(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return expit(np.clip(model.decision_function(x), -30, 30))


def expert_score(fitted, x):
    if fitted["name"] == "compact":
        matrix = x[fitted["field"]]
        return np.mean([model_score(model, matrix[:, cols]) for cols, model in fitted["members"]], axis=0)
    return model_score(fitted["model"], blocks(x, fitted["fields"]))


def inner_expert_scores(domain, x, audit, names, seed):
    y = audit["y"].to_numpy()
    predictions = []
    for offset in (0, 1009):
        fold_scores = np.empty((len(y), len(names)))
        for train, valid in stratified_splits(audit, seed + offset, folds=4):
            fit, check = subset(x, train), subset(x, valid)
            for i, name in enumerate(names):
                fold_scores[valid, i] = expert_score(fit_expert(name, domain, fit, y[train]), check)
        predictions.append(fold_scores)
    return np.concatenate(predictions), np.tile(y, len(predictions))


def expert_plans(count):
    anchor = np.eye(count)[0]
    yield anchor
    for i in range(1, count):
        for share in (.25, .50, .75):
            weight = (1 - share) * anchor + share * np.eye(count)[i]
            yield weight
    for i, j in combinations(range(1, count), 2):
        yield .50 * anchor + .25 * np.eye(count)[i] + .25 * np.eye(count)[j]


def choose_expert_plan(domain, x, audit, seed):
    names = CANDIDATES[domain]
    scores, y = inner_expert_scores(domain, x, audit, names, seed)
    rows = []
    for weights in expert_plans(len(names)):
        score = scores @ weights
        auc = roc_auc_score(y, score)
        for threshold in (.50, .47, .53, .44, .56):
            labels = score >= threshold
            accuracy = np.mean(labels == y)
            balanced = balanced_accuracy_score(y, labels)
            regularized = (.78 * accuracy + .22 * balanced + .035 * auc
                           - .03 * (1 - weights[0]) - .25 * abs(threshold - .5))
            rows.append((regularized, weights, threshold, accuracy, balanced))
    _, weights, threshold, accuracy, balanced = max(rows, key=lambda row: row[0])
    return {"weights": {name: float(w) for name, w in zip(names, weights) if w > 0},
            "threshold": threshold, "inner_accuracy": float(accuracy),
            "inner_balanced_accuracy": float(balanced)}


def fit_classifier(x, audit, seed=42, method="adaptive"):
    y = audit["y"].to_numpy()
    domain = audit["domain"].to_numpy()
    gate = make_pipeline(StandardScaler(), LogisticRegression(
        C=.3, max_iter=2000, class_weight="balanced",
    )).fit(x["gate"], (domain == "real").astype(int))
    experts = {}
    for name in DOMAINS:
        mask = domain == name
        if min(np.bincount(y[mask], minlength=2)) < 3:
            raise ValueError(f"{name}: 환경별 학습에 각 정답 클래스가 3개 이상 필요합니다.")
        domain_x, domain_audit = subset(x, mask), audit.loc[mask].reset_index(drop=True)
        if method == "adaptive":
            plan = choose_expert_plan(name, domain_x, domain_audit, seed)
        elif method == "coordination":
            weights = ({"compact": 1.} if name == "real"
                       else {"compact": .5, "coord10": .25, "coord10_flexible": .25})
            plan = {"weights": weights, "threshold": .5}
        elif method == "compact":
            plan = {"weights": {"compact": 1.}, "threshold": .5}
        else:
            raise ValueError(f"지원하지 않는 학습 방법입니다. {method}")
        members = {label: fit_expert(label, name, domain_x, y[mask], historical=method == "compact")
                   for label in plan["weights"]}
        experts[name] = {**plan, "models": members}
    return {"gate": gate, "experts": experts, "method": method}


def predict_classifier(packet, x):
    gate_real = packet["gate"].predict_proba(x["gate"])[:, 1]
    scores = {}
    for domain, expert in packet["experts"].items():
        raw = sum(weight * expert_score(expert["models"][name], x)
                  for name, weight in expert["weights"].items())
        scores[domain] = np.clip(raw + .5 - expert["threshold"], 0., 1.)
    mixed = gate_real * scores["real"] + (1 - gate_real) * scores["sim"]
    return {
        "success_score": mixed, "real_expert_score": scores["real"], "sim_expert_score": scores["sim"],
        "routing_p_sim": 1 - gate_real,
        "inferred_environment": np.where(gate_real >= .5, "real", "sim"),
    }