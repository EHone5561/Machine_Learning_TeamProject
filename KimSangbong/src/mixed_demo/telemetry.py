"""Canonicalize named signals and compute episode-local trajectory summaries."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


ARM = ('sh_p', 'sh_r', 'sh_y', 'el_p', 'wr_y', 'wr_p', 'wr_r')
FINGERS = ('index', 'middle', 'pinky', 'ring')
SCENARIOS = ('native', 'common_8hz', 'common_15hz', 'affine_round_swap', 'command_skew', 'time_crop')
# These perturbations are fixed before fitting and apply identically to both cohorts.
SELECTION_SCENARIOS = ('native', 'common_8hz', 'affine_round_swap', 'command_skew')
EPS = 1e-8


@dataclass(frozen=True)
class Tape:
    t: np.ndarray
    q: np.ndarray  # time × side × joint, side order left/right
    u: np.ndarray
    hand: np.ndarray
    hand_u: np.ndarray


def read_csv(path):
    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as error:
        raise ValueError(f'{path}: {error}') from error
    if 'timestamp' not in frame:
        raise ValueError(f'{path}: required timestamp column is missing')

    def channels(prefixes, aliases):
        columns = []
        for side in (0, 1):
            for names in aliases[side]:
                found = [prefix + name for prefix in prefixes for name in names if prefix + name in frame]
                if len(found) != 1:
                    raise ValueError(f'{path}: expected one signal for {prefixes[0]}{names[0]}, got {found}')
                columns.append(found[0])
        return frame[columns].to_numpy(dtype=float).reshape(len(frame), 2, -1)

    arms = [[(f'{side}_{j}',) for j in ARM] for side in ('l', 'r')]
    fingers = [[(f'{side}_hand_{f}', f'{word}_{f}') for f in FINGERS]
               for side, word in (('l', 'left'), ('r', 'right'))]
    t = frame['timestamp'].to_numpy(dtype=float)
    q, hand = (channels(('state.', 'observation.state.'), names) for names in (arms, fingers))
    u, hand_u = (channels(('action.',), names) for names in (arms, fingers))
    if len(t) < 12 or not all(np.isfinite(x).all() for x in (t, q, u, hand, hand_u)) or np.any(np.diff(t) <= 0):
        raise ValueError(f'{path}: require at least 12 strictly ordered finite telemetry rows')
    return Tape(t - t[0], q, u, hand, hand_u)


def development(data):
    records, tapes, contents = [], [], set()
    for domain, directory in enumerate(('first', 'second')):
        paths = sorted(Path(data, directory).rglob('episode_*.csv'), key=lambda p: int(p.stem.split('_')[-1]))
        if len(paths) < 8 or len({p.stem for p in paths}) != len(paths):
            raise ValueError(f'Expected at least eight uniquely named CSVs under {directory}')
        for order, path in enumerate(paths):
            if path.parent.name not in ('success', 'fail'):
                raise ValueError(f'Missing development label folder for {path}')
            tape = read_csv(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            payload = hashlib.sha256(b''.join(x.tobytes() for x in vars(tape).values())).hexdigest()
            if payload in contents:
                raise ValueError(f'Duplicate telemetry across episodes: {path}')
            contents.add(payload)
            dt = np.diff(tape.t)
            # This grouping is evaluation metadata and never enters a feature vector.
            block = int(order >= len(paths) // 2) if domain == 0 else int(1 / np.median(dt) >= 9.32)
            records.append(dict(key=f'{directory}/{path.stem}', domain=domain, label=int(path.parent.name == 'success'),
                                block=block, rows=len(tape.t), duration=tape.t[-1], dt=np.median(dt), sha256=digest))
            tapes.append(tape)
    return pd.DataFrame(records), tapes


def interpolate(grid, t, x):
    flat = x.reshape(len(t), -1)
    return np.column_stack([np.interp(grid, t, col) for col in flat.T]).reshape((len(grid), *x.shape[1:]))


def resample(tape, hz):
    t = tape.t
    # Fix the endpoint rule so equivalent floating-point clocks produce the same grid.
    grid = np.arange(int(np.floor(t[-1] * hz + 1e-7)) + 1) / hz
    if len(grid) < 12:
        return tape
    native = 1 / np.median(np.diff(t))

    def align(x):
        if native > 1.12 * hz and len(t) > 15:
            uniform = np.arange(int(np.floor(t[-1] * native + 1e-7)) + 1) / native
            sampled = interpolate(uniform, t, x)
            sos = butter(4, 0.42 * hz, fs=native, output='sos')
            return interpolate(grid, uniform, sosfiltfilt(sos, sampled, axis=0))
        return interpolate(grid, t, x)

    return Tape(grid, *(align(x) for x in (tape.q, tape.u, tape.hand, tape.hand_u)))


def perturb(tape, scenario):
    if scenario == 'native':
        return tape
    if scenario in ('common_8hz', 'common_15hz'):
        return resample(tape, {'common_8hz': 8, 'common_15hz': 15}[scenario])
    if scenario == 'affine_round_swap':
        tape = resample(tape, 8)
        scale = np.array([1.20, -0.85, -1.10, 0.90, -0.80, 1.15, -1.05])
        offset = np.array([.12, -.08, .20, -.06, .15, .09, -.11])
        q, u = (np.round(x[:, ::-1] * scale + offset, 3) for x in (tape.q, tape.u))
        hand, hand_u = (np.round(.85 * x[:, ::-1] + .10, 3) for x in (tape.hand, tape.hand_u))
        return Tape(tape.t, q, u, hand, hand_u)
    if scenario == 'command_skew':
        # A logger/transmission sensitivity, without claiming the actual applied-input delay.
        delayed = np.maximum(tape.t - .12, 0.)
        bias = np.array([.04, -.03, .05, -.02, .04, .02, -.03])
        u = 1.08 * interpolate(delayed, tape.t, tape.u) + bias
        hand_u = .93 * interpolate(delayed, tape.t, tape.hand_u) + .04
        return Tape(tape.t, tape.q, u, tape.hand, hand_u)
    if scenario == 'time_crop':
        keep = tape.t <= .90 * tape.t[-1]
        t = tape.t[keep]
        return Tape(t * (.88 + .25 * (t / t[-1])), tape.q[keep], tape.u[keep], tape.hand[keep], tape.hand_u[keep])
    raise ValueError(f'Unknown scenario {scenario}')


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def cosine(x, y):
    return np.sum(x * y) / max(np.linalg.norm(x) * np.linalg.norm(y), EPS)


def efficiency(q):
    return np.linalg.norm(q[-1] - q[0]) / max(np.linalg.norm(np.diff(q, axis=0), axis=1).sum(), EPS)


def path_quantiles(x):
    return np.quantile(x, (.1, .5, .9), axis=0)


def closure_signal(hand):
    low, _, high = path_quantiles(hand)
    valid = high - low > 1e-4
    if not np.any(valid):
        return np.zeros(len(hand))
    return np.clip((hand[:, valid] - low[valid]) / (high[valid] - low[valid]), 0, 1).mean(axis=1)


GATE_FAMILIES = {
    'clock': ('median_dt', 'dt_iqr'),
    'precision': ('q_lattice', 'u_lattice', 'q_repeat', 'u_repeat'),
    'tracking': ('arm_error', 'arm_agreement', 'arm_error_tail', 'finger_error', 'finger_agreement'),
    'response': ('increment_agreement', 'lag1_command', 'lag2_command', 'lag3_command',
                 'error_response', 'velocity_memory', 'moving_error_response'),
    'geometry': ('path_efficiency', 'axis_concentration', 'endpoint_return', 'finger_synchrony'),
}
GATE_FAMILIES['physical'] = GATE_FAMILIES['tracking'] + GATE_FAMILIES['response'] + GATE_FAMILIES['geometry']
GATE_FAMILIES['tracking_response'] = GATE_FAMILIES['tracking'] + GATE_FAMILIES['response']
GATE_FAMILIES['all'] = GATE_FAMILIES['physical'] + GATE_FAMILIES['clock'] + GATE_FAMILIES['precision']
GATE_NAMES = GATE_FAMILIES['all']
DEPLOY_GATES = ('tracking', 'response', 'geometry', 'tracking_response', 'physical')

OUTCOME_FAMILIES = {
    'geometry': ('efficiency', 'start_return', 'early_efficiency', 'late_efficiency', 'range_norm',
                 'axis_concentration', 'path_norm', 'curvature', *[f'range_{j}' for j in ARM]),
    'tracking': ('error_rms', 'error_tail', 'error_agreement', 'error_vs_speed', 'finger_error', 'command_increment'),
    'phase': ('grasp_path_fraction', 'closed_fraction', 'reopen_phase', 'last_closed_exit',
              'post_release_displacement', 'phase_reversals', 'closure_asymmetry', 'closed_efficiency'),
    'contact_proxy': ('closed_stall_error', 'local_stall_fraction', 'post_release_jerk',
                      'closure_motion_ratio', 'tracking_regime_delta'),
    'controlled': ('state_residual', 'controlled_residual', 'controlled_gain', 'controlled_tail',
                   'persistence_ratio', 'closed_residual', 'late_residual', 'controlled_tangential'),
}
OUTCOME_FAMILIES['shared'] = OUTCOME_FAMILIES['geometry'] + OUTCOME_FAMILIES['phase'] + OUTCOME_FAMILIES['controlled']
OUTCOME_FAMILIES['all'] = sum((OUTCOME_FAMILIES[k] for k in ('geometry', 'tracking', 'phase', 'contact_proxy', 'controlled')), ())
STATIC_NAMES = tuple(name for name in OUTCOME_FAMILIES['all'] if name not in OUTCOME_FAMILIES['controlled'])
OUTCOME_FAMILIES['static'] = STATIC_NAMES


@dataclass
class Features:
    gate: np.ndarray
    static: np.ndarray
    state_design: np.ndarray
    control_design: np.ndarray
    target: np.ndarray
    closed: np.ndarray
    late: np.ndarray
    legacy_q: np.ndarray
    legacy_e: float
    legacy_center: int | None


def legacy(tape):
    t = tape.t
    if not np.allclose(np.diff(t), 1 / 30, atol=1e-7, rtol=0):
        tape = resample(tape, 30)
    q = tape.q.reshape(len(tape.t), 14)
    h = tape.hand[:, 0]

    def runs(mask):
        edges = np.diff(np.r_[False, mask, False].astype(int))
        return [(int(a), int(b)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                if b - a >= 15]

    low = runs((h <= .3).all(axis=1))
    centers = [next((a for a, _ in low if 0 <= a - end <= 90), None)
               for _, end in runs((h >= 1.2).all(axis=1))]
    center = next((a for a in reversed(centers) if a is not None), None)
    if center is not None and not 11 <= center < len(q) - 9:
        center = None
    closed = np.flatnonzero(h.mean(axis=1) > .8)
    e = float('nan') if not len(closed) else efficiency(q[closed[0]:closed[-1] + 1, :7])
    return q, e, center


def summarize(tape):
    native = tape
    # Fixed common-bitrate representation for all physical gate and outcome features.
    tape = resample(tape, 8)
    t = tape.t
    dt = np.diff(t)
    phase = t / t[-1]
    active = int(np.argmax(np.linalg.norm(np.diff(tape.q, axis=0), axis=2).sum(axis=0)))
    q, u = tape.q[:, active], tape.u[:, active]
    h, hu = tape.hand[:, active], tape.hand_u[:, active]
    lo, med, hi = path_quantiles(q)
    amp = max(rms(hi - lo), 1e-4)
    d = (u - q) / amp
    v = np.diff(q, axis=0) / dt[:, None] / amp
    du = np.diff(u, axis=0) / dt[:, None] / amp
    speed = rms(v, axis=1)
    moving = speed[1:] >= np.median(speed)
    arm_error = rms(d, axis=1)
    cl = closure_signal(h)
    occupied = cl >= .65
    exits = np.flatnonzero((cl[:-1] >= .65) & (cl[1:] < .50)) + 1
    exits_loose = np.flatnonzero(occupied[:-1] & ~occupied[1:]) + 1
    release = int(exits[-1]) if len(exits) else (int(exits_loose[-1]) if len(exits_loose) else len(t) - 1)
    steps = np.linalg.norm(np.diff(q, axis=0), axis=1)
    path = max(steps.sum(), EPS)
    axis = np.linalg.svd(q - med, compute_uv=False) ** 2
    concentration = axis[0] / max(axis.sum(), EPS)
    hdiff = np.diff(h, axis=0)
    hd_std = np.linalg.norm(hdiff, axis=0)
    hd_unit = hdiff / np.maximum(hd_std, EPS)
    shared_error = rms(h - hu) / max(rms(path_quantiles(h)[2] - path_quantiles(h)[0]), 1e-4)

    def lattice(x):
        scaled = x * 1e4
        return np.mean(np.abs(scaled - np.round(scaled)) < 1e-7)

    native_dt = np.diff(native.t)
    gate = dict(median_dt=np.median(native_dt), dt_iqr=np.subtract(*np.quantile(native_dt, (.75, .25))),
                q_lattice=lattice(native.q), u_lattice=lattice(native.u),
                q_repeat=np.mean(np.diff(native.q, axis=0) == 0), u_repeat=np.mean(np.diff(native.u, axis=0) == 0),
                arm_error=np.log1p(rms(d)), arm_agreement=cosine(q - med, u - med),
                arm_error_tail=np.quantile(arm_error, .90) / max(rms(d), EPS),
                finger_error=np.log1p(shared_error), finger_agreement=cosine(hdiff, np.diff(hu, axis=0)),
                increment_agreement=cosine(v, du), error_response=cosine(d[:-1], v),
                velocity_memory=cosine(v[:-1], v[1:]), moving_error_response=cosine(d[1:-1][moving], v[1:][moving]),
                path_efficiency=efficiency(q), axis_concentration=concentration,
                endpoint_return=np.linalg.norm(q[-1] - q[0]) / max(np.linalg.norm(hi - lo), EPS),
                finger_synchrony=np.mean(np.sum(hd_unit, axis=1) ** 2) * len(hdiff) / 16)
    gate.update({f'lag{k}_command': cosine(du[:-k], v[k:]) for k in (1, 2, 3)})

    cut = len(t) // 2
    stalled = (speed <= np.quantile(speed, .30)) & (arm_error[1:] >= np.median(arm_error))
    delta_v = np.diff(v, axis=0) / dt[1:, None]
    closes = np.flatnonzero(occupied)
    closed_eff = efficiency(q[closes[0]:closes[-1] + 1]) if len(closes) else efficiency(q)
    post = phase[2:] >= phase[release]
    closed_speed = rms(speed[occupied[1:]]) if np.any(occupied[1:]) else 0.
    opened_speed = rms(speed[~occupied[1:]]) if np.any(~occupied[1:]) else 0.
    outcome = dict(efficiency=efficiency(q), start_return=gate['endpoint_return'], early_efficiency=efficiency(q[:cut]),
                   late_efficiency=efficiency(q[cut:]), range_norm=rms(hi - lo), axis_concentration=concentration,
                   path_norm=np.log1p(path / amp), curvature=1 - cosine(v[:-1], v[1:]),
                   error_rms=gate['arm_error'], error_tail=np.log1p(np.quantile(arm_error, .90)),
                   error_agreement=gate['arm_agreement'], error_vs_speed=cosine(arm_error[1:], speed),
                   finger_error=gate['finger_error'], command_increment=gate['increment_agreement'],
                   grasp_path_fraction=steps[occupied[1:]].sum() / path, closed_fraction=occupied.mean(),
                   reopen_phase=phase[release], last_closed_exit=(closes[-1] / (len(t) - 1) if len(closes) else 0.),
                   post_release_displacement=np.linalg.norm(q[-1] - q[release]) / path,
                   phase_reversals=len(exits_loose), closure_asymmetry=abs(cl[:cut].mean() - cl[cut:].mean()),
                   closed_efficiency=closed_eff, closed_stall_error=np.mean(stalled & occupied[1:]),
                   local_stall_fraction=stalled.mean(), post_release_jerk=np.log1p(rms(delta_v[post])) if post.any() else 0.,
                   closure_motion_ratio=np.log1p(closed_speed / max(opened_speed, EPS)),
                   tracking_regime_delta=cosine(d[1:cut], v[1:cut]) - cosine(d[cut:-1], v[cut:]))
    outcome.update({f'range_{name}': value for name, value in zip(ARM, hi - lo, strict=True)})

    # Anchor channels are current/past. The amplitude scale uses the full episode.
    state = np.c_[np.ones(len(v) - 1), (q[1:-1] - q[0]) / amp, v[:-1], cl[1:-1]]
    ctl = np.c_[state, d[1:-1], du[:-1], d[1:-1] * cl[1:-1, None]]
    q30, e, center = legacy(native)
    return Features(np.array([gate[n] for n in GATE_NAMES]), np.array([outcome[n] for n in STATIC_NAMES]),
                    state, ctl, v[1:], occupied[1:-1], phase[1:-1] >= 2 / 3, q30, e, center)
