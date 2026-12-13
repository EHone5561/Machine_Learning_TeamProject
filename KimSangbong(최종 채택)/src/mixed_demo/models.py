"""Fold-local representations, candidate classifiers, calibration, and routing."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .dynamics import (TransitionBank, subtract, total, transition_fit, transition_stats,
                       var_feature, var_fit, var_stats)
from .telemetry import (DEPLOY_GATES, GATE_FAMILIES, GATE_NAMES, OUTCOME_FAMILIES,
                        SELECTION_SCENARIOS, STATIC_NAMES, perturb, summarize)


SEED = 20261206
DEPLOYABLE = ('original', 'pooled', 'conditioned', 'hard', 'soft', 'hierarchical', 'separate_common', 'adaptive', 'guarded')
MODELS = (*DEPLOYABLE, 'oracle', 'prevalence')
SIM_FAMILIES = ('geometry', 'tracking', 'phase', 'contact_proxy', 'controlled', 'static', 'all')
POOL_FAMILIES = ('geometry', 'static', 'shared', 'all')
CS = (.03, .30)
FEATURE_NAMES = STATIC_NAMES + OUTCOME_FAMILIES['controlled']
OUTCOME_COLS = {key: [FEATURE_NAMES.index(n) for n in names] for key, names in OUTCOME_FAMILIES.items()}
GATE_COLS = {key: [GATE_NAMES.index(n) for n in names] for key, names in GATE_FAMILIES.items()}
GATE_KEYS = tuple((family, c, augmented) for family in DEPLOY_GATES for c in (.15, 1.) for augmented in (False, True))
GATE_DIAGNOSTICS = tuple((family, 1., False) for family in GATE_FAMILIES)
SIM_KEYS = tuple((family, c) for family in SIM_FAMILIES for c in CS)
POOL_KEYS = tuple((family, c) for family in POOL_FAMILIES for c in CS)


def folded(indices, strata, max_splits, seed):
    indices = np.asarray(indices)
    labels = strata[indices]
    counts = np.unique(labels, return_counts=True)[1]
    k = min(max_splits, int(counts.min()))
    if k < 2:
        raise ValueError('Each domain/outcome stratum needs at least two episodes for cross-fitting')
    for train, test in StratifiedKFold(k, shuffle=True, random_state=seed).split(indices, labels):
        yield indices[train], indices[test]


@dataclass
class Linear:
    mean: np.ndarray
    sd: np.ndarray
    classifier: LogisticRegression
    clip: float

    def transform(self, x):
        return np.clip((x - self.mean) / self.sd, -self.clip, self.clip)

    def predict(self, x):
        return self.classifier.predict_proba(self.transform(x))[:, 1]


def location(x):
    sd = x.std(axis=0)
    return x.mean(axis=0), np.where(sd > 1e-12, sd, 1.)


def linear(x, y, c, *, clip=6., seed=SEED, weights=None):
    mean, sd = location(x)
    model = Linear(mean, sd, LogisticRegression(C=c, solver='liblinear', random_state=seed), clip)
    model.classifier.fit(model.transform(x), y, sample_weight=weights)
    return model


@dataclass
class Legacy:
    transition: tuple
    e: Linear | None
    var4: Linear | None
    prior: float

    def predict(self, features):
        e = np.array([[f.legacy_e] for f in features])
        var = np.array([var_feature(f, self.transition) for f in features])
        p = np.full((len(features), 2), np.nan)
        for index, (x, clf) in enumerate(((e, self.e), (var, self.var4))):
            if clf is not None:
                valid = np.isfinite(x).all(axis=1)
                if valid.any():
                    p[valid, index] = clf.predict(x[valid])
        available = np.isfinite(p).sum(axis=1)
        score = np.divide(np.nansum(p, axis=1), np.maximum(available, 1))
        return np.where(available > 0, score, self.prior), available, p


def legacy_fit(features, stats, y):
    full = total(stats)
    e = np.array([[f.legacy_e] for f in features])
    var = np.array([var_feature(f, var_fit(subtract(full, stat))) for f, stat in zip(features, stats, strict=True)])

    def component(x, c, seed):
        valid = np.isfinite(x).all(axis=1)
        return linear(x[valid], y[valid], c, clip=np.inf, seed=seed) if len(np.unique(y[valid])) == 2 else None

    return Legacy(var_fit(full), component(e, 1., 20261121), component(var, .1, 20261114), float((y.sum() + 1) / (len(y) + 2)))


@dataclass
class Conditional:
    mean: np.ndarray
    sd: np.ndarray
    extra_mean: np.ndarray
    extra_sd: np.ndarray
    classifier: LogisticRegression
    interaction: float

    def transform(self, pooled, specific, d):
        z = np.clip((pooled - self.mean) / self.sd, -6, 6)
        level = d * 2 - 1
        design = np.c_[z, level]
        if self.interaction:
            residual = np.clip((specific - self.extra_mean) / self.extra_sd, -6, 6)
            design = np.c_[design, self.interaction * level[:, None] * z, self.interaction * residual]
        return design

    def predict(self, pooled, real, sim):
        return np.column_stack([self.classifier.predict_proba(self.transform(pooled, x, np.full(len(x), d)))[:, 1]
                                for d, x in enumerate((real, sim))])


def conditional_fit(pooled, real, sim, y, domain, c, interaction):
    # The residual block uses the difference from the pooled transition footprint.
    specific = np.where(domain[:, None] == 0, real, sim)
    model = Conditional(*location(pooled), *location(specific),
                        LogisticRegression(C=c, solver='liblinear', random_state=SEED), interaction)
    model.classifier.fit(model.transform(pooled, specific, domain), y)
    return model


@dataclass
class RawFit:
    transition: TransitionBank
    original: Legacy
    gate: dict
    pool: dict
    sim: dict
    conditional: dict
    hierarchical: dict
    separate: dict
    prevalence: float

    def predict(self, features):
        gate = np.array([f.gate for f in features])
        pooled, real, sim = self.transition.transform(features)
        width = len(OUTCOME_FAMILIES['controlled'])
        dr, ds = real[:, -width:] - pooled[:, -width:], sim[:, -width:] - pooled[:, -width:]
        original, available, components = self.original.predict(features)

        def simple(models, x):
            return {key: model.predict(x[:, OUTCOME_COLS[key[0]]]) for key, model in models.items()}

        def conditional(models):
            return {key: model.predict(pooled[:, OUTCOME_COLS[key[0]]], dr, ds) for key, model in models.items()}

        return dict(gate={key: model.predict(gate[:, GATE_COLS[key[0]]]) for key, model in self.gate.items()},
                    pool=simple(self.pool, pooled), sim=simple(self.sim, sim), conditional=conditional(self.conditional),
                    hierarchical=conditional(self.hierarchical), original={'raw': original},
                    separate={key: np.column_stack([m.predict(pooled[:, OUTCOME_COLS[key[0]]]) for m in pair])
                              for key, pair in self.separate.items()}, available=available, components=components)


@dataclass(frozen=True)
class Calibration:
    slope: float = 1.
    intercept: float = 0.

    def predict(self, p):
        return expit(self.slope * logit(np.clip(p, .002, .998)) + self.intercept)


def calibrate(p, y, weights=None):
    """Shrink toward identity on a fixed probability scale in a small sample."""
    z = logit(np.clip(p, .002, .998))
    w = np.ones(len(z)) if weights is None else np.asarray(weights)
    w = w / w.sum()
    penalty = np.array([.035, .025])
    identity = np.array([1., 0.])
    design = np.c_[z, np.ones(len(z))]

    def criterion(beta):
        eta = design @ beta
        diff = beta - identity
        loss = w @ (np.logaddexp(0., eta) - y * eta) + .5 * (penalty * diff) @ diff
        grad = design.T @ (w * (expit(eta) - y)) + penalty * diff
        return loss, grad

    fit = minimize(criterion, identity, jac=True, method='L-BFGS-B', bounds=((.05, 3.), (-4., 4.)))
    if not fit.success:
        raise RuntimeError(f'Calibration optimizer: {fit.message}')
    return Calibration(*fit.x)


def log_losses(y, p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def risk(y, p, domain=None):
    loss = log_losses(y, p)
    if domain is None:
        return loss.mean()
    groups = np.array([loss[domain == d].mean() for d in (0, 1)])
    return .65 * groups.mean() + .35 * groups.max()


SCENARIO_WEIGHTS = dict(zip(SELECTION_SCENARIOS, (.55, .15, .15, .15), strict=True))


def probability_weights(gate, prior, target_prior=None, gate_flip=None):
    g = gate
    if target_prior is not None:
        g = expit(logit(np.clip(g, 1e-5, 1 - 1e-5)) + logit(target_prior) - logit(prior))
    return np.where(gate_flip, 1 - g, g) if gate_flip is not None else g


def combine(g, pair):
    return (1 - g) * pair[:, 0] + g * pair[:, 1]


@dataclass
class Trained:
    raw: RawFit
    chosen: dict
    calibration: dict
    gate_prior: float
    selected: str = 'soft'

    def parts(self, features, calibrated=True):
        return self.parts_from(self.raw.predict(features), calibrated)

    def parts_from(self, raw, calibrated=True):
        def cal(name, p, j=0):
            return self.calibration[name][j].predict(p) if calibrated else p

        p = raw['original']['raw']
        values = dict(original=p, original_available=raw['available'], real_expert=cal('original', p))
        for name in ('gate', 'pool', 'sim'):
            values[name] = cal(name, raw[name][self.chosen[name]])
        for name in ('conditional', 'hierarchical', 'separate'):
            pair = raw[name][self.chosen[name]]
            values[name] = np.column_stack([cal(name, pair[:, d], d) for d in (0, 1)])
        values['prevalence'] = np.full(len(p), self.raw.prevalence)
        return values

    def scores(self, parts, domain=None, target_prior=None, gate_flip=None):
        g = probability_weights(parts['gate'], self.gate_prior, target_prior, gate_flip)
        pair = np.column_stack([parts['real_expert'], parts['sim']])
        pool, soft = parts['pool'], combine(g, pair)
        # A fixed uncertainty-weighted fallback adds no fitted stacking weights.
        weight = .65 * np.abs(2 * g - 1)
        guarded_real = np.where(parts['original_available'] > 0, pair[:, 0], pool)
        guarded_sim = .5 + .5 * (pair[:, 1] - .5)
        scores = dict(original=parts['original'], pooled=pool, conditioned=combine(g, parts['conditional']),
                      hierarchical=combine(g, parts['hierarchical']), separate_common=combine(g, parts['separate']),
                      soft=soft, hard=np.where(g >= .5, pair[:, 1], pair[:, 0]),
                      adaptive=(1 - weight) * pool + weight * soft, guarded=combine(g, np.c_[guarded_real, guarded_sim]),
                      prevalence=parts['prevalence'])
        if domain is not None:
            scores['oracle'] = pair[np.arange(len(g)), domain]
        return scores

    def deployment(self):
        raw = self.raw
        names = ('gate', 'pool', 'sim', 'conditional', 'hierarchical', 'separate')
        return Trained(RawFit(raw.transition, raw.original,
                              **{name: {self.chosen[name]: getattr(raw, name)[self.chosen[name]]} for name in names},
                              prevalence=raw.prevalence), self.chosen, self.calibration, self.gate_prior, self.selected)


class Trainer:
    def __init__(self, features, y, domain):
        self.features, self.y, self.domain = features, y, domain
        self.strata = 2 * domain + y
        native = features['native']
        self.var = [var_stats(f.legacy_q) for f in native]
        self.transition = [transition_stats(f) for f in native]

    def rows(self, scenario, indices):
        return [self.features[scenario][i] for i in indices]

    @lru_cache(maxsize=256)
    def fit_raw(self, train):
        tr = np.asarray(train)
        d, y = self.domain[tr], self.y[tr]
        native = self.rows('native', tr)
        totals = [total([self.transition[i] for i in tr[d == side]]) for side in (0, 1)]
        pooled = total(totals)
        bank = TransitionBank(transition_fit(pooled), *(transition_fit(t) for t in totals))
        own = []
        for i, side in zip(tr, d, strict=True):
            stat = self.transition[i]
            own.append(TransitionBank(transition_fit(subtract(pooled, stat)),
                                      *(transition_fit(subtract(a, stat)) if side == q else model
                                        for q, (a, model) in enumerate(zip(totals, (bank.real, bank.sim), strict=True)))))
        x, r, s = bank.transform(native, own)
        width = len(OUTCOME_FAMILIES['controlled'])
        dr, ds = r[:, -width:] - x[:, -width:], s[:, -width:] - x[:, -width:]

        def linear_family(keys, matrix, selection):
            return {(family, c): linear(matrix[selection][:, OUTCOME_COLS[family]], y[selection], c) for family, c in keys}

        legacy = legacy_fit(self.rows('native', tr[d == 0]), [self.var[i] for i in tr[d == 0]], y[d == 0])
        gate_views = [np.array([f.gate for f in self.rows(scenario, tr)]) for scenario in SELECTION_SCENARIOS]
        g_native = gate_views[0]
        g_all = np.concatenate(gate_views)
        w = np.repeat(list(SCENARIO_WEIGHTS.values()), len(tr))
        gate = {}
        for key in (*GATE_KEYS, *GATE_DIAGNOSTICS):
            family, c, augmented = key
            ix = GATE_COLS[family]
            gate[key] = (linear(g_all[:, ix], np.tile(d, len(gate_views)), c, weights=w) if augmented
                         else linear(g_native[:, ix], d, c))
        return RawFit(bank, legacy, gate, linear_family(POOL_KEYS, x, slice(None)), linear_family(SIM_KEYS, s, d == 1),
                      {(f, c): conditional_fit(x[:, OUTCOME_COLS[f]], dr, ds, y, d, c, 0.) for f, c in POOL_KEYS},
                      {(f, c): conditional_fit(x[:, OUTCOME_COLS[f]], dr, ds, y, d, c, .35) for f, c in POOL_KEYS},
                      {(f, c): tuple(linear(x[d == k][:, OUTCOME_COLS[f]], y[d == k], c) for k in (0, 1)) for f, c in POOL_KEYS},
                      float((y.sum() + 1) / (len(y) + 2)))

    @lru_cache(maxsize=384)
    def raw_predictions(self, train, test, scenario):
        return self.fit_raw(train).predict(self.rows(scenario, test))

    @lru_cache(maxsize=96)
    def calibrated(self, train):
        tr = np.asarray(train)
        y, d = self.y[tr], self.domain[tr]
        fold_outputs = {}
        splits = list(folded(tr, self.strata, 3, SEED + 11))
        for scenario in SELECTION_SCENARIOS:
            chunks = [(np.searchsorted(tr, te), self.raw_predictions(tuple(a), tuple(te), scenario)) for a, te in splits]
            fold_outputs[scenario] = merge_chunks(chunks, len(tr))

        def score(name, key, index=None):
            value = 0.
            for scenario, weight in SCENARIO_WEIGHTS.items():
                p = fold_outputs[scenario][name][key]
                if name == 'gate':
                    loss = .5 * sum(log_losses(d[d == side], p[d == side]).mean() for side in (0, 1))
                elif index is not None:
                    loss = risk(y[index], p[index])
                else:
                    if p.ndim == 2:
                        p = p[np.arange(len(y)), d]
                    loss = risk(y, p, d)
                value += weight * loss
            return value

        chosen = {'gate': min(GATE_KEYS, key=lambda key: score('gate', key)),
                  'sim': min(SIM_KEYS, key=lambda key: score('sim', key, d == 1))}
        for name in ('pool', 'conditional', 'hierarchical', 'separate'):
            chosen[name] = min(POOL_KEYS, key=lambda key: score(name, key))
        native = fold_outputs['native']
        weights = np.repeat(list(SCENARIO_WEIGHTS.values()), len(tr))
        gate_oof = np.concatenate([fold_outputs[s]['gate'][chosen['gate']] for s in SELECTION_SCENARIOS])
        calibration = {'gate': (calibrate(gate_oof, np.tile(d, len(SELECTION_SCENARIOS)), weights),),
                       'original': (calibrate(native['original']['raw'][d == 0], y[d == 0]),),
                       'pool': (calibrate(native['pool'][chosen['pool']], y),),
                       'sim': (calibrate(native['sim'][chosen['sim']][d == 1], y[d == 1]),)}
        for name in ('conditional', 'hierarchical', 'separate'):
            p = native[name][chosen[name]]
            calibration[name] = tuple(calibrate(p[d == side, side], y[d == side]) for side in (0, 1))
        return Trained(self.fit_raw(train), chosen, calibration, float(d.mean()))

    def fit(self, train):
        tr = np.asarray(sorted(train))
        validation = {scenario: {name: np.empty(len(tr)) for name in DEPLOYABLE} for scenario in SELECTION_SCENARIOS}
        for a, te in folded(tr, self.strata, 3, SEED + 73):
            fitted = self.calibrated(tuple(a))
            for scenario in SELECTION_SCENARIOS:
                raw = self.raw_predictions(tuple(a), tuple(te), scenario)
                scores = fitted.scores(fitted.parts_from(raw))
                for name in DEPLOYABLE:
                    validation[scenario][name][np.searchsorted(tr, te)] = scores[name]
        risks = {name: sum(weight * risk(self.y[tr], validation[s][name], self.domain[tr])
                           for s, weight in SCENARIO_WEIGHTS.items()) for name in DEPLOYABLE}
        fitted = self.calibrated(tuple(tr))
        # Copy to avoid mutating the calibrated model cached for inner prediction.
        return Trained(fitted.raw, fitted.chosen, fitted.calibration, fitted.gate_prior, min(risks, key=risks.get)), risks


def merge_chunks(chunks, size):
    template = chunks[0][1]
    result = {name: {key: np.empty((size, *value.shape[1:])) for key, value in data.items()}
              for name, data in template.items() if isinstance(data, dict)}
    for indices, chunk in chunks:
        for name in result:
            for key in result[name]:
                result[name][key][indices] = chunk[name][key]
    return result
