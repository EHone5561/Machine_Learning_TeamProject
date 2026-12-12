
"""Unsupervised motion profiles and an explicitly defined scoring proxy."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .features import EPS

MOTION_NAMES = ("놓기 전후 관절 이동량", "손목 이동량", "운반 경로 직진성", "놓기 직전 속도", "운반 불규칙성")


def motion_risks(motion):
    return np.column_stack([motion[:, 0], motion[:, 1], 1 - motion[:, 2]])


def fit_motion(motion, seed):
    scaler = StandardScaler().fit(motion)
    scaled = scaler.transform(motion)
    trials = []
    for k in (2, 3, 4):
        for name, estimator in (
            ("KMeans", KMeans(k, n_init=15, random_state=seed)),
            ("GMM", GaussianMixture(k, covariance_type="diag", reg_covar=.05, n_init=8, random_state=seed)),
        ):
            groups = estimator.fit_predict(scaled)
            sizes = np.bincount(groups, minlength=k)
            if np.count_nonzero(sizes) == k:
                silhouette = silhouette_score(scaled, groups) if sizes.min() >= 5 else -1.
                trials.append((silhouette, name, estimator))
    if not trials:
        return {"model": None, "bounds": np.quantile(motion_risks(motion), [.1, .9], axis=0)}
    _, name, model = max(trials, key=lambda trial: trial[0])
    groups = model.predict(scaled)
    descriptions = {}
    for i in np.unique(groups):
        center = scaled[groups == i].mean(axis=0)
        notable = np.argsort(-np.abs(center))[:2]
        descriptions[int(i)] = " · ".join(f"{MOTION_NAMES[j]} {'높음' if center[j] > 0 else '낮음'}"
                                            for j in notable)
    return {"scaler": scaler, "model": model, "method": name, "descriptions": descriptions,
            "bounds": np.quantile(motion_risks(motion), [.1, .9], axis=0)}


def predict_motion(reference, x, success_score):
    lo, hi = reference["bounds"]
    risk = np.clip((motion_risks(x) - lo) / np.maximum(hi - lo, EPS), 0, 1)
    score = 100 * (1 - risk @ np.array([.50, .30, .20]))
    if reference["model"] is None:
        groups, labels = np.full(len(score), np.nan), np.full(len(score), None)
    else:
        groups = reference["model"].predict(reference["scaler"].transform(x))
        labels = [reference["descriptions"][int(i)] for i in groups]
        groups = groups + 1
    return {"motion_quality_0_100": score, "quality_score_0_100": 70 * success_score + .30 * score,
            "cluster_id": groups, "cluster_label": labels}