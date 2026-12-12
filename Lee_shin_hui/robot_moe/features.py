"""Episode-local features. No outcome or acquisition identifiers enter these functions."""

from hashlib import sha256
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ARM = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
FINGERS = ("index", "middle", "ring", "pinky")
REFLECTION = np.array([1, -1, -1, 1, -1, 1, -1])
PAIRS = tuple(combinations(range(len(ARM)), 2))
COORD_NAMES = tuple(f"{ARM[i]} × {ARM[j]}" for i, j in PAIRS)
EPS = 1e-8


def load_joint_log(path):
    table = pd.read_csv(path, encoding="utf-8-sig")
    prefix = "observation.state." if "observation.state.l_sh_p" in table else "state."
    channels = []
    for short, side in (("l", "left"), ("r", "right")):
        arm_names = [f"{short}_{joint}" for joint in ARM]
        hand_prefix = f"{side}_" if prefix == "observation.state." else f"{short}_hand_"
        names = arm_names + [hand_prefix + finger for finger in FINGERS]
        channels.extend([[source + joint for joint in names] for source in (prefix, "action.")])
    needed = ["timestamp", *(column for block in channels for column in block)]
    missing = [column for column in needed if column not in table]
    if missing:
        raise ValueError(f"필수 열 누락 ({len(missing)}개) {missing[:5]}")

    clean = table[needed].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if clean["timestamp"].isna().any():
        raise ValueError("timestamp에 숫자로 읽을 수 없는 값이 있습니다.")
    clean = clean.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last")
    if len(clean) < 12:
        raise ValueError("유효한 프레임이 12개 미만입니다.")
    time = clean["timestamp"].to_numpy()
    time = time - time[0]
    joint_log = clean.drop(columns="timestamp")
    if joint_log.isna().mean().max() > .20:
        raise ValueError("어느 관절 열의 결측 비율이 20%를 초과합니다.")
    if joint_log.isna().any().any():
        joint_log.index = time
        joint_log = joint_log.interpolate(method="index", limit_direction="both")
    return time, [joint_log[cols].to_numpy() for cols in channels]


def sample(time, values, grid):
    return np.stack([np.interp(grid, time, column) for column in values.T], axis=1)


def movement_length(values):
    return float(np.linalg.norm(np.diff(values, axis=0), axis=1).sum())


def grasp_and_release(state):
    grip = state[:, 7:].mean(axis=1)
    lo, hi = np.quantile(grip, [.05, .95])
    span = hi - lo
    if span < .10:
        return None
    closed = grip > lo + .5 * span
    changes = np.diff(np.r_[False, closed, False].astype(int))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    available = (starts > 0) & (ends < len(grip)) & (ends - starts >= 3)
    if not available.any():
        return None
    starts, ends = starts[available], ends[available]
    longest = int(np.argmax(ends - starts))
    return int(starts[longest]), int(ends[longest]), float(span)


def common_motion(time, raw):
    grid = np.linspace(0, time[-1], max(20, int(round(time[-1] * 9)) + 1))
    states = [savgol_filter(sample(time, raw[i], grid), 7, 2, axis=0) for i in (0, 2)]
    hand_phases = [grasp_and_release(state) for state in states]
    evidence = [0. if phase is None else phase[2] * movement_length(state[:, :7])
                for state, phase in zip(states, hand_phases)]
    valid = [i for i, phase in enumerate(hand_phases) if phase is not None]
    if valid:
        side = max(valid, key=evidence.__getitem__)
        grasp, release, _ = hand_phases[side]
    else:
        side = int(np.argmax([movement_length(state[:, :7]) for state in states]))
        grasp = int(round(.35 * (len(grid) - 1)))
        release = int(round(.78 * (len(grid) - 1)))
    clear_hand = bool(valid) and (len(valid) == 1 or evidence[1 - side] < .80 * evidence[side])
    return side, states[side], grid, grasp, release, bool(valid), clear_hand


def relative_motion(state, grasp, release):
    count = len(state)
    indices = np.arange(count)
    phases = [sample(indices, state, np.linspace(start, end, 33))
              for start, end in ((0, grasp), (grasp, release), (release, count - 1))]
    arm = phases[1][:, :7]
    span = np.maximum(np.ptp(state[:, :7], axis=0), .04)
    transport = movement_length(arm)
    release_window = np.vstack([arm[-7:], phases[2][1:7, :7]])
    release_excursion = movement_length(release_window) / (transport + EPS)
    wrist_excursion = movement_length(release_window[:, 4:7]) / (transport + EPS)
    directness = np.linalg.norm(arm[-1] - arm[0]) / (transport + EPS)
    speed = np.linalg.norm(np.diff(arm, axis=0), axis=-1)
    early_speed = speed[:6].mean() / (speed.mean() + EPS)
    late_speed = speed[-6:].mean() / (speed.mean() + EPS)
    irregularity = np.mean(np.linalg.norm(np.diff(arm, n=2, axis=0), axis=-1)) / (speed.mean() + EPS)
    hand = phases[1][:, 7:]
    hand_span = np.maximum(np.ptp(state[:, 7:], axis=0), .05)
    post = phases[2][:7, :7]
    core = [
        release_excursion, wrist_excursion, directness, late_speed, early_speed, irregularity,
        np.mean(np.std(hand / hand_span, axis=0)), np.mean(np.abs(hand[-1] - hand[-7]) / hand_span),
        np.mean(np.abs(arm[-1] - arm[0]) / span), np.mean(np.abs(arm[-1] - arm[-7]) / span),
        np.mean(np.abs(post[-1] - post[0]) / span), (release - grasp) / (count - 1),
        grasp / (count - 1), movement_length(arm[:, 4:7]) / (transport + EPS),
        movement_length(arm[:, :3]) / (transport + EPS),
    ]
    gate = list(core)
    for phase in phases:
        position = phase[:, :7]
        step = np.diff(position, axis=0)
        normalized = (position - position[:1]) / span
        gate.extend(np.abs(step).sum(axis=0) / (movement_length(position) + EPS))
        gate.extend(np.abs(position[-1] - position[0]) / span)
        gate.extend(np.sqrt(np.mean(step**2, axis=0)) / span)
        gate.extend(np.std(normalized, axis=0))
    motion = [release_excursion, wrist_excursion, directness, late_speed, irregularity]
    return np.asarray(gate), np.asarray(motion)


def expert_features(time, state, command, grasp_seconds, release_seconds):
    dt = float(np.median(np.diff(time)))
    window = min(len(time) // 2 * 2 - 1, max(5, 2 * int(round(.15 / dt)) + 1))
    state = savgol_filter(state, window, 2, axis=0)
    command = savgol_filter(command, window, 2, axis=0)
    phase = grasp_and_release(state)
    if phase is None:
        grasp = int(np.argmin(abs(time - grasp_seconds)))
        release = int(np.argmin(abs(time - release_seconds)))
    else:
        grasp, release, _ = phase
    carry = slice(grasp, release + 1)
    wrist_velocity = np.gradient(state[:, 6], time)
    wrist_acceleration = np.gradient(wrist_velocity, time)
    return np.array([
        state[release, 1] - state[grasp, 1],                  # 운반 중 어깨 roll 변화
        np.sqrt(np.mean(wrist_acceleration[release:] ** 2)),  # 방출 후 손목 roll 각가속도 RMS
        np.mean(state[carry, 3] - command[carry, 3]),          # 운반 중 팔꿈치 추종 오차
        np.mean(state[carry, 7]),                            # 운반 중 검지 관절값
    ])


def coordination(increments):
    """Correlations of the joint increments at equal progress intervals."""
    centered = increments - increments.mean(axis=0)
    gram = centered.T @ centered
    diagonal = gram.diagonal()
    normalizer = np.sqrt(diagonal[:, None] * diagonal[None, :])
    matrix = gram / np.maximum(normalizer, 1e-15)
    return np.array([matrix[i, j] for i, j in PAIRS])


def phase_shape(grid, state, grasp, release):
    arm = state[:, :7]
    carry = sample(grid, arm, np.linspace(grid[grasp], grid[release], 32))
    initial, grip, drop = (arm[i] for i in (0, grasp, release))
    aligned = np.vstack([sample(grid, arm, np.linspace(grid[a], grid[b], 12))
                         for a, b in ((0, grasp), (grasp, release), (release, len(grid) - 1))])
    return np.r_[initial, grip, drop, drop - grip], (aligned - aligned[0]).ravel(), carry


def motion_details(grid, state, command, grasp, release, carry):
    arm = state[:, :7]
    carry_progress = np.diff(carry, axis=0)
    release_sec = grid[release]
    window = np.abs(grid - release_sec) <= .55
    post = (grid >= release_sec) & (grid <= release_sec + .75)
    active = slice(grasp, release + 1)
    tracking = state[:, :7] - command[:, :7]
    speed = np.linalg.norm(np.gradient(arm, grid, axis=0), axis=1)
    grip = state[:, 7:].mean(axis=1)
    d_grip = np.gradient(grip, grid)
    d_observed = np.diff(arm[active], axis=0)
    d_command = np.diff(command[active, :7], axis=0)
    agreement = 1 - np.linalg.norm(d_observed - d_command) / (
        np.linalg.norm(d_observed) + np.linalg.norm(d_command) + EPS
    )
    distance = movement_length(carry)
    directness = np.linalg.norm(carry[-1] - carry[0]) / (distance + EPS)
    detail = dict(
        carry_duration=grid[release] - grid[grasp],
        carry_joint_path=distance,
        directness=directness,
        approach_path=movement_length(arm[:grasp+1]),
        post_path=movement_length(arm[post]),
        carry_peak_speed=np.quantile(speed[active], .9),
        release_speed=np.mean(speed[window]),
        post_speed=np.mean(speed[post]),
        tracking_during_carry=np.sqrt(np.mean(tracking[active] ** 2)),
        tracking_at_release=np.sqrt(np.mean(tracking[window] ** 2)),
        command_agreement=agreement,
        carry_roughness=movement_length(carry_progress) / (distance + EPS),
        grip_variation=grip[active].std(),
        grip_opening_speed=np.min(d_grip[window]),
    )
    response = np.r_[np.sqrt(np.mean(tracking[active]**2, axis=0)),
                     np.sqrt(np.mean(tracking[window]**2, axis=0)),
                     np.sqrt(np.mean(carry_progress**2, axis=0))]
    return detail, response


def episode_features(source):
    time, raw = load_joint_log(source)
    side, state, grid, grasp, release, found, clear_hand = common_motion(time, raw)
    gate, motion = relative_motion(state, grasp, release)
    native_state, native_cmd = raw[2 * side], raw[2 * side + 1]
    compact = expert_features(time, native_state, native_cmd, grid[grasp], grid[release])

    # Map right-arm angles to the left-arm convention for the new expert inputs.
    factors = REFLECTION if side else np.ones(len(ARM))
    state = state.copy()
    state[:, :7] *= factors
    command = sample(time, native_cmd, grid)
    command[:, :7] *= factors
    native_arm = native_state[:, :7] * factors
    regular = sample(time, native_arm, np.linspace(0, time[-1], 64))
    poses, shape, carry = phase_shape(grid, state, grasp, release)
    details, response = motion_details(grid, state, command, grasp, release, carry)
    matrix = np.ascontiguousarray(np.round(np.column_stack([time, *raw]), 8), dtype="<f8")
    return {
        "gate": gate,
        "compact": compact,
        "signed_compact": compact * np.array([factors[1], 1., factors[3], 1.]),
        "grasp": poses[7:14],
        "poses": poses,
        "shape": shape,
        "coord": coordination(np.diff(regular, axis=0)),
        "carry_coord": coordination(np.diff(carry, axis=0)),
        "behavior": np.asarray(list(details.values())),
        "response": response,
        "motion": motion,
        "trajectory": regular,
        "details": details,
        "meta": {"digest": sha256(matrix.tobytes()).hexdigest(),
                 "active_hand": ("left", "right")[side], "working_hand_clear": clear_hand,
                 "release_found": found, "release_time_s": float(grid[release]),
                 "duration_s": float(time[-1])},
    }


BLOCKS = ("gate", "compact", "signed_compact", "grasp", "poses", "shape",
          "coord", "carry_coord", "behavior", "response", "motion")


def feature_matrices(records):
    return {name: np.stack([row[name] for row in records]) for name in BLOCKS}
