"""Apply the fixed Guarded Mixture in its fitted joint chart for each route."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from mixed_demo.models import GATE_COLS
from mixed_demo.telemetry import legacy, read_csv, resample, summarize

SIGNS = np.array([1., -1., -1., 1., -1., 1., -1.])
PACKAGE = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1]
MODEL = PACKAGE / 'frozen/results/demo_model.joblib'


def reflected(tape):
    return replace(tape, q=tape.q[:, ::-1] * SIGNS, u=tape.u[:, ::-1] * SIGNS,
                   hand=tape.hand[:, ::-1], hand_u=tape.hand_u[:, ::-1])


def activity(tape):
    q = resample(tape, 8).q
    path = np.linalg.norm(np.diff(q, axis=0), axis=2).sum(axis=0)
    side = int(np.argmax(path))
    share = path[side] / max(path.sum(), 1e-12)
    return side, share, path[side] > .05 and share >= .90


def gate(model, feature):
    key = model.chosen['gate']
    raw = model.raw.gate[key].predict(feature.gate[None, GATE_COLS[key[0]]])[0]
    return raw, model.calibration['gate'][0].predict(raw)


def chart(tape, feature, p_sim):
    arm, _, confident = activity(tape)
    return summarize(reflected(tape)) if confident and arm != int(p_sim >= .5) else feature


def legacy_chart(model, tape, feature, p_sim, fallback_only):
    arm, _, confident = activity(tape)
    if not confident or arm == 0:
        return feature
    if fallback_only and (p_sim >= .5 or model.raw.original.predict([feature])[1][0] != 0):
        return feature
    q, e, center = legacy(reflected(tape))
    corrected = replace(feature, legacy_q=q, legacy_e=e, legacy_center=center)
    if fallback_only and model.raw.original.predict([corrected])[1][0] != 2:
        return feature
    return corrected


def recover(model, tape, native, p_sim, available, full_chart):
    if p_sim >= .5 or available != 0 or activity(tape)[0] != 1:
        return native
    mapped = reflected(tape)
    q, e, center = legacy(mapped)
    corrected = replace(native, legacy_q=q, legacy_e=e, legacy_center=center)
    if model.raw.original.predict([corrected])[1][0] != 2:
        return native
    return summarize(mapped) if full_chart else corrected


def score_guarded(paths, model):
    tapes = [read_csv(path) for path in paths]
    native = [summarize(tape) for tape in tapes]
    raw = model.raw.predict(native)
    parts = model.parts_from(raw)
    gate_prob = parts['gate'].copy()
    candidates = [recover(model,t,f,g,n,False) for t,f,g,n in zip(tapes,native,gate_prob,raw['available'],strict=True)]
    changed = np.flatnonzero([a is not b for a,b in zip(candidates,native,strict=True)])
    if len(changed):
        original, available, _ = model.raw.original.predict([candidates[i] for i in changed])
        parts['original'][changed] = original
        parts['original_available'][changed] = available
        parts['real_expert'][changed] = model.calibration['original'][0].predict(original)
    prob = model.scores(parts)['guarded']
    if not np.isfinite(prob).all() or not np.all((0 <= prob) & (prob <= 1)):
        raise ValueError('Model returned a nonfinite or out-of-range prediction')
    recovered = np.zeros(len(paths),bool)
    recovered[changed] = True
    return pd.DataFrame(dict(input_csv=[str(path) for path in paths], p_success=prob,
                             prediction=np.where(prob >= .5, 'success', 'fail'),
                             p_sim=gate_prob, domain_route=np.where(gate_prob>=.5,'sim','real'),
                             p_success_real_expert=parts['real_expert'], p_success_sim_expert=parts['sim'],
                             original_components=parts['original_available'],
                             legacy_arm_recovered=recovered, method='guarded'))
