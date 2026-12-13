"""Training-episode sufficient statistics for controlled transitions and legacy VAR4."""

from dataclasses import dataclass

import numpy as np

from .telemetry import EPS, rms


def total(rows):
    return tuple(sum(column) for column in zip(*rows, strict=True))


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def var_stats(q):
    x, y = np.c_[q[1:-1], q[:-2]], q[2:]
    return len(q), q.sum(0), (q*q).sum(0), len(x), x.sum(0), y.sum(0), x.T @ x, x.T @ y


def var_fit(stats):
    n, s1, s2, count, sx, sy, xx, xy = stats
    mean = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mean**2, 0.))
    sd[sd == 0] = 1.
    scale = np.tile(sd, 2)
    xx = (xx - np.outer(sx, sx) / count) / scale[:, None] / scale[None, :]
    xy = (xy - np.outer(sx, sy) / count) / scale[:, None] / sd[None, :]
    w = np.linalg.solve(xx + 1e-4 * np.eye(28), xy)
    b = (sy / count - mean) / sd - ((sx / count - np.tile(mean, 2)) / scale) @ w
    return mean, sd, w, b


def var_feature(feature, model):
    if feature.legacy_center is None:
        return np.full(4, np.nan)
    mean, sd, w, b = model
    z = (feature.legacy_q - mean) / sd
    i = np.arange(feature.legacy_center - 9, feature.legacy_center + 10)
    current = z[i, :7]
    tangent = current - z[i - 1, :7]
    predict = np.c_[z[i - 1], z[i - 2]] @ w + b
    innovation = np.sum((current - predict[:, :7]) * tangent, axis=1) / (np.linalg.norm(tangent, axis=1) + 1e-6)
    return np.array([segment.mean() for segment in np.split(innovation, (5, 10, 15))])


def transition_stats(feature):
    x = feature.control_design
    return x.T @ x / len(x), x.T @ feature.target / len(x), 1


def transition_fit(stats, penalty=.10):
    xx, xy, count = stats
    state_width = 16  # intercept, seven pose coordinates, seven lagged rates, closure

    def solve(k):
        # Scale from training anchors only. The first column is an unpenalized intercept.
        scale = np.sqrt(np.maximum(np.diag(xx)[:k] / count, 1e-6))
        regularization = np.eye(k) * penalty
        regularization[0, 0] = 0.
        gram = xx[:k, :k] / scale[:, None] / scale[None, :] / count
        rhs = xy[:k] / scale[:, None] / count
        return np.linalg.solve(gram + regularization, rhs) / scale[:, None]

    return solve(state_width), solve(len(xx))


def transition_feature(feature, model):
    state, controlled = model
    norm = max(rms(feature.target), EPS)
    r_state = feature.target - feature.state_design @ state
    r_control = feature.target - feature.control_design @ controlled
    r_persist = feature.target - feature.state_design[:, 8:15]
    state_error, control_error = rms(r_state), rms(r_control)
    eps = .01 * norm + EPS

    def regime(mask):
        return rms(r_control[mask]) / norm if mask.any() else control_error / norm

    energy = np.linalg.norm(feature.target, axis=1)
    tangential = np.sum(r_control * feature.target, axis=1) / np.maximum(energy, EPS)
    return np.array([np.log1p(state_error / norm), np.log1p(control_error / norm),
                     np.clip(np.log((state_error + eps) / (control_error + eps)), -4, 4),
                     np.log1p(np.quantile(rms(r_control, axis=1), .9) / norm),
                     np.log1p(control_error / (rms(r_persist) + eps)),
                     np.log1p(regime(feature.closed)), np.log1p(regime(feature.late)),
                     np.arcsinh(tangential.mean() / norm)])


@dataclass
class TransitionBank:
    shared: tuple
    real: tuple
    sim: tuple

    def transform(self, features, own=None):
        if own is None:
            own = [self] * len(features)
        pooled = np.array([transition_feature(f, bank.shared) for f, bank in zip(features, own, strict=True)])
        real = np.array([transition_feature(f, bank.real) for f, bank in zip(features, own, strict=True)])
        sim = np.array([transition_feature(f, bank.sim) for f, bank in zip(features, own, strict=True)])
        static = np.array([f.static for f in features])
        return np.c_[static, pooled], np.c_[static, real], np.c_[static, sim]
