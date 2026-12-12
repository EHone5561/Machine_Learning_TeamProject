"""Episode-local, arm-canonical descriptors and frozen motion outputs."""

from types import SimpleNamespace

import numpy as np

from guarded_chart import activity, reflected
from mixed_demo.dynamics import var_feature
from mixed_demo.telemetry import legacy, resample
from telemetry import active_arm, interpolate


EPS = 1e-8
VAR_COLUMNS = tuple(f"var4_{i}" for i in range(1, 5))
DEFINITIONS = {
    "real": "100 x closed-window joint-space path efficiency (endpoint distance / observed travel)",
    "sim": "100 x progress-grid joint-increment agreement (1 - relative L2 command/observation discrepancy)",
}


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > EPS else np.nan


def profile(tape, domain):
    side = activity(tape)[0] if domain == "real" else active_arm(tape.q)
    canonical = reflected(tape) if side else tape
    grid = np.linspace(0, tape.t[-1], 64)
    q, u, h = (interpolate(tape.t, x[:, 0], grid)
               for x in (canonical.q, canonical.u, canonical.hand))
    return int(side), canonical, q - q[0], u - u[0], h


def describe(tape, domain):
    side, canonical, q, u, h = profile(tape, domain)
    delta, command = np.diff(q, axis=0), np.diff(u, axis=0)
    step = np.linalg.norm(delta, axis=1)
    length = step.sum()
    singular = np.linalg.svd(delta - delta.mean(axis=0), compute_uv=False) ** 2
    low, high = np.quantile(h, [.10, .90], axis=0)
    movable = high - low > .01
    asymmetry = np.nan
    if movable.sum() >= 2:
        fingers = np.clip((h[:, movable] - low[movable]) / (high[movable] - low[movable]), 0, 1)
        closure = fingers.mean(axis=1)
        exits = np.flatnonzero((closure[:-1] >= .65) & (closure[1:] < .65))
        if len(exits):
            end = exits[-1] + 1
            window = fingers[max(0, end - 3):min(len(fingers), end + 4)]
            rates = np.maximum(-np.diff(window, axis=0), 0).sum(axis=0)
            asymmetry = ratio(rates.std(), rates.mean())
    x = dict(
        path_length=float(length),
        path_directness=ratio(np.linalg.norm(q[-1]), length),
        roughness=ratio(np.linalg.norm(np.diff(delta, axis=0), axis=1).sum(), length),
        tail_fraction=ratio(step[-9:].sum(), length),
        coordination=ratio(singular[0], singular.sum()),
        tracking=1 - ratio(np.linalg.norm(delta - command), np.linalg.norm(delta) + np.linalg.norm(command)),
        finger_asymmetry=asymmetry,
        active_side=side,
        duration=float(tape.t[-1]),
        hz=float(1 / np.median(np.diff(tape.t))),
    )
    x.update({f"initial_{i}": value for i, value in enumerate(canonical.q[0, 0])})
    var_input = None
    if domain == "real":
        var_q, transport, center = legacy(canonical)
        # A zero-distance or one-row closed window has undefined efficiency for quality.
        t30 = canonical if np.allclose(np.diff(canonical.t), 1 / 30, atol=1e-7, rtol=0) else resample(canonical, 30)
        closed = np.flatnonzero(t30.hand[:, 0].mean(axis=1) > .8)
        length_closed = (np.linalg.norm(np.diff(var_q[closed[0]:closed[-1] + 1, :7], axis=0), axis=1).sum()
                         if len(closed) >= 2 else 0.)
        release = var_q[center-9:center+10, :7] if center is not None else np.empty((0, 7))
        x.update(transport=transport if length_closed > EPS else np.nan,
                 transport_length=float(length_closed),
                 release_travel=(np.linalg.norm(np.diff(release, axis=0), axis=1).sum()
                                 if center is not None else np.nan))
        var_input = SimpleNamespace(legacy_q=var_q, legacy_center=center)
    return x, var_input


def add_var(x, var_input, transition):
    x.update(zip(VAR_COLUMNS, var_feature(var_input, transition), strict=True))


def transform(x, model):
    return (np.asarray([x.get(name, np.nan) for name in model["columns"]])
            - model["mean"]) / model["scale"] * model["weight"]


def score(x, domain):
    value = x["transport" if domain == "real" else "tracking"]
    return float(100 * np.clip(value, 0, 1)) if np.isfinite(value) else None


def assign(x, domain, model):
    quality = score(x, domain)
    common = dict(quality_score=quality, quality_score_definition=DEFINITIONS[domain],
                  quality_status="available" if quality is not None else "insufficient_motion")
    z = transform(x, model)
    if not np.isfinite(z).all():
        return dict(**common, cluster_id=None, cluster_label=None, cluster_distance=None,
                    cluster_distance_margin=None, cluster_status="missing_feature")
    distances = np.linalg.norm(z - model["centroids"], axis=1)
    order = np.argsort(distances, kind="stable")
    first, second = order[:2]
    distance = distances[first]
    margin = (distances[second] - distance) / max(distances[second], EPS)
    status = ("outside_reference" if distance > model["distance95"][first]
              else "near_boundary" if margin < .10 else "within_reference")
    return dict(**common, cluster_id=model["ids"][first], cluster_label=model["labels"][first],
                cluster_distance=float(distance), cluster_distance_margin=float(margin), cluster_status=status)
