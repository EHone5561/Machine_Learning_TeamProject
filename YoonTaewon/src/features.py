"""에피소드 → 특징.

두 가지 표현을 만든다.
1. handcrafted_features: 해석 가능한 요약 특징 (분류·군집·점수 지표 공용)
2. trajectory_features: 단계 정렬 후 리샘플한 궤적 (PCA 입력용)

학습/테스트에 같은 함수를 쓴다. 여기서는 데이터 전체 통계(평균 등)를 쓰지 않으므로
누수 걱정 없이 테스트 에피소드 하나만으로도 계산된다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .kinematics import forward_kinematics
from .load import ARM_JOINTS, Episode, grip_signal

# 기록 속도가 에피소드마다 다르므로(real 30fps, sim 약 9.3fps) 창 길이·미분은 ep.fps로 계산한다.


def _clip(i: int, n: int) -> int:
    return int(min(max(i, 0), n - 1))


def _speed(p: np.ndarray, fps: float) -> np.ndarray:
    """(T, 3) 위치 → (T,) 속력 [m/s]. 길이 유지를 위해 앞에 0을 붙인다."""
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps
    return np.concatenate([[0.0], v])


def _n_peaks(x: np.ndarray, rel: float = 0.3) -> int:
    """최대값의 rel 배 이상인 지역 최대값 개수 (재조정·머뭇거림 지표)."""
    if len(x) < 3:
        return 0
    thr = rel * x.max()
    mid = x[1:-1]
    return int(np.sum((mid > x[:-2]) & (mid >= x[2:]) & (mid > thr)))


def _window(x: np.ndarray, a: int, b: int) -> np.ndarray:
    n = len(x)
    a, b = _clip(a, n), _clip(b, n)
    return x[a : b + 1] if b >= a else x[a : a + 1]


def handcrafted_features(ep: Episode) -> dict[str, float]:
    ph = ep.phases
    n, g0, g1 = ep.n, ph.grasp, ph.release
    FPS = ep.fps
    WIN = max(1, int(0.5 * FPS))    # 놓기/잡기 전후 0.5초 창
    NEAR = max(1, round(0.1 * FPS))  # 놓는 순간 ±0.1초
    s = ep.arr("state", None, ARM_JOINTS)   # 작업하는 팔 (real 왼팔, sim 오른팔)
    a = ep.arr("action", None, ARM_JOINTS)
    grip = grip_signal(ep.df, ep.arm)
    fk = forward_kinematics(s, ep.arm)
    P = fk["P"]
    hand_axis_z = fk["R"][:, 2, 2]  # 손 축(z)의 수직 성분 → 손목 기울기
    spd = _speed(P, FPS)
    acc = np.concatenate([[0.0], np.diff(spd) * FPS])
    jerk = np.abs(np.diff(acc)) * FPS
    f: dict[str, float] = {}

    # --- 시간 ---
    f["dur_total"] = n / FPS
    f["dur_approach"] = g0 / FPS
    f["dur_hold"] = (g1 - g0 + 1) / FPS
    f["dur_after"] = (n - g1 - 1) / FPS
    f["frac_grasp"] = g0 / n
    f["frac_release"] = g1 / n
    f["phase_ok"] = float(ph.ok)

    # --- 쥠 ---
    dg = np.diff(grip) * FPS
    f["grip_max"] = grip.max()
    f["grip_hold_mean"] = grip[ph.hold].mean()
    f["grip_hold_std"] = grip[ph.hold].std()
    f["grip_close_speed"] = dg.max()
    f["grip_open_speed"] = -dg.min()

    # --- 잡는/놓는 순간의 관절 자세 ---
    for j, name in enumerate(ARM_JOINTS):
        f[f"grasp_{name}"] = s[g0, j]
        f[f"release_{name}"] = s[g1, j]

    # --- 손 위치 (근사 FK) ---
    for k, ax in enumerate("xyz"):
        f[f"grasp_hand_{ax}"] = P[g0, k]
        f[f"release_hand_{ax}"] = P[g1, k]
    f["lift_height"] = P[ph.hold, 2].max() - P[g0, 2]
    f["release_minus_grasp_z"] = P[g1, 2] - P[g0, 2]
    f["carry_dist"] = np.linalg.norm(P[g1] - P[g0])
    f["grasp_wrist_tilt"] = hand_axis_z[g0]
    f["release_wrist_tilt"] = hand_axis_z[g1]
    f["hold_wrist_tilt_range"] = np.ptp(hand_axis_z[ph.hold])

    # --- 속도 / 놓는 방식 ---
    f["speed_mean"] = spd.mean()
    f["speed_max_hold"] = spd[ph.hold].max()
    f["speed_pre_release"] = _window(spd, g1 - WIN, g1).mean()
    f["speed_at_release"] = _window(spd, g1 - NEAR, g1 + NEAR).mean()
    f["speed_post_release"] = _window(spd, g1, g1 + WIN).mean()
    f["vz_pre_release"] = np.diff(_window(P[:, 2], g1 - WIN, g1)).mean() * FPS if g1 > 1 else 0.0
    f["speed_pre_grasp"] = _window(spd, g0 - WIN, g0).mean()
    f["decel_pre_release"] = _window(spd, g1 - 2 * WIN, g1 - WIN).mean() - f["speed_pre_release"]

    # --- 매끄러움 ---
    f["jerk_mean"] = jerk.mean()
    f["jerk_hold"] = _window(jerk, g0, g1).mean()
    f["peaks_approach"] = _n_peaks(spd[ph.approach]) if g0 > 3 else 0
    f["peaks_hold"] = _n_peaks(spd[ph.hold])
    path = np.linalg.norm(np.diff(P[ph.hold], axis=0), axis=1).sum()
    f["path_efficiency_hold"] = f["carry_dist"] / path if path > 1e-6 else 1.0
    f["post_release_jitter"] = _window(P[:, 2], g1, g1 + WIN).std()

    # --- 추종 오차 (지령 vs 실제) ---
    err = np.abs(s - a).mean(axis=1)
    f["track_err_mean"] = err.mean()
    f["track_err_max"] = err.max()
    f["track_err_hold"] = err[ph.hold].mean()
    f["track_err_release"] = _window(err, g1 - WIN, g1 + WIN).mean()
    f["grip_track_err_hold"] = np.abs(grip - grip_signal(ep.df, ep.arm, "action"))[ph.hold].mean()

    # --- 쉬는 팔 (거의 안 움직여야 정상) ---
    r = ep.arr("state", ep.idle_arm, ARM_JOINTS)
    f["idle_arm_motion"] = np.ptp(r, axis=0).mean()
    return {k: float(v) for k, v in f.items()}


def _resample(x: np.ndarray, a: int, b: int, m: int) -> np.ndarray:
    """x[a..b] 를 m개 점으로 선형 보간. x: (T, d)."""
    b = max(b, a + 1)
    t = np.linspace(a, b, m)
    idx = np.arange(len(x))
    return np.stack([np.interp(t, idx, x[:, j]) for j in range(x.shape[1])], axis=1)


def trajectory_features(ep: Episode, m: tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    """단계별(다가가기/잡고 옮기기/놓은 뒤)로 길이를 맞춘 작업하는 팔 7관절 + 쥠 궤적을 이어 붙인 벡터."""
    ph = ep.phases
    x = np.column_stack([ep.arr("state", None, ARM_JOINTS), grip_signal(ep.df, ep.arm)])
    parts = [
        _resample(x, 0, ph.grasp, m[0]),
        _resample(x, ph.grasp, ph.release, m[1]),
        _resample(x, ph.release, ep.n - 1, m[2]),
    ]
    return np.concatenate(parts).ravel()


def feature_table(episodes: list[Episode]) -> pd.DataFrame:
    df = pd.DataFrame([handcrafted_features(e) for e in episodes], index=[e.name for e in episodes])
    df.index.name = "episode"
    return df


def trajectory_matrix(episodes: list[Episode], m=(20, 20, 20)) -> np.ndarray:
    return np.stack([trajectory_features(e, m) for e in episodes])
