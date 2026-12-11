"""에피소드 CSV 불러오기와 단계(phase) 분할. 입력은 2차 데이터 형식이다.

2차 형식 (테스트 데이터와 같은 형식)
- 팔:  observation.state.{l,r}_{sh_p,...}        / action.{l,r}_{sh_p,...}
- 손:  observation.state.{left,right}_{index,...} / action.{left,right}_{index,...}
- 관리용 열: timestamp, frame_index, episode_index, index, task_index

- 레이블은 상위 폴더 이름(success / fail)에서 읽는다. 다른 이름이면 label=None (테스트 데이터).
- 작업하는 팔은 손가락 쥠 범위가 큰 쪽으로 자동으로 정한다 (real = 왼팔, sim = 오른팔).
- 기록 속도는 에피소드마다 timestamp로 계산한다 (real 30fps, sim 약 9.3fps).
- 단계 분할: 작업하는 손의 네 손가락 쥠 값 평균으로 '잡고 있는 구간'을 찾는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ARM_JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
FINGERS = ["index", "middle", "ring", "pinky"]
THUMB = ["thumb", "thumb_aux"]   # 1차→2차 변환 때 대응을 추정했으므로 특징에는 쓰지 않는다
HAND_JOINTS = THUMB + FINGERS
JOINTS = ARM_JOINTS + HAND_JOINTS  # 한쪽 팔 13개
LABELS = {"success": 1, "fail": 0}
PREFIX = {"state": "observation.state", "action": "action"}
SIDE_NAME = {"l": "left", "r": "right"}


def col(kind: str, side: str, joint: str) -> str:
    """col('state', 'l', 'sh_p') -> 'observation.state.l_sh_p'
    col('state', 'l', 'index') -> 'observation.state.left_index'"""
    s = side if joint in ARM_JOINTS else SIDE_NAME[side]
    return f"{PREFIX[kind]}.{s}_{joint}"


def cols(kind: str, side: str, joints=JOINTS) -> list[str]:
    return [col(kind, side, j) for j in joints]


@dataclass
class Phases:
    grasp: int          # 손을 쥐기 시작한 프레임
    release: int        # 손을 펴기 시작한 프레임 (쥔 구간의 마지막)
    n: int              # 전체 프레임 수
    ok: bool = True     # 쥠 구간을 제대로 찾았는지

    @property
    def approach(self) -> slice:
        return slice(0, self.grasp)

    @property
    def hold(self) -> slice:
        return slice(self.grasp, self.release + 1)

    @property
    def after(self) -> slice:
        return slice(self.release + 1, self.n)


@dataclass
class Episode:
    name: str
    path: Path
    df: pd.DataFrame
    label: int | None
    arm: str = field(init=False)      # 작업하는 팔 'l' 또는 'r'
    fps: float = field(init=False)
    phases: Phases = field(init=False)

    def __post_init__(self):
        self.arm = active_arm(self.df)
        self.fps = estimate_fps(self.df)
        self.phases = segment_phases(self.df, self.arm)

    @property
    def n(self) -> int:
        return len(self.df)

    @property
    def idle_arm(self) -> str:
        return "r" if self.arm == "l" else "l"

    def arr(self, kind: str = "state", side: str | None = None, joints=JOINTS) -> np.ndarray:
        """(T, len(joints)) 배열. side를 생략하면 작업하는 팔."""
        return self.df[cols(kind, side or self.arm, joints)].to_numpy(dtype=float)

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.fps


def estimate_fps(df: pd.DataFrame) -> float:
    dt = np.median(np.diff(df["timestamp"].to_numpy(dtype=float)))
    return float(1.0 / dt) if dt > 0 else 30.0


def grip_signal(df: pd.DataFrame, side: str, kind: str = "state") -> np.ndarray:
    """네 손가락 쥠 값의 평균 (0=폄, 클수록 쥠)."""
    return df[cols(kind, side, FINGERS)].to_numpy(dtype=float).mean(axis=1)


def active_arm(df: pd.DataFrame) -> str:
    """손가락 쥠 범위가 큰 쪽이 작업하는 팔."""
    return "l" if np.ptp(grip_signal(df, "l")) >= np.ptp(grip_signal(df, "r")) else "r"


def _longest_run(mask: np.ndarray) -> tuple[int, int] | None:
    """True가 가장 길게 이어진 구간의 (시작, 끝) 인덱스."""
    best, start = None, None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if best is None or i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return best


def segment_phases(df: pd.DataFrame, side: str, thresh: float = 0.5) -> Phases:
    """쥠 신호가 (최소 + thresh·범위)를 넘는 가장 긴 구간을 '잡고 있는 구간'으로 본다."""
    g = grip_signal(df, side)
    n = len(g)
    lo, hi = g.min(), g.max()
    if hi - lo < 0.2:  # 손을 거의 안 쥠 → 분할 실패, 가운데 1/3을 잡은 구간으로 가정
        return Phases(grasp=n // 3, release=2 * n // 3, n=n, ok=False)
    grasp, release = _longest_run(g > lo + thresh * (hi - lo))
    return Phases(grasp=grasp, release=release, n=n)


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    if "observation.state.l_sh_p" not in df.columns:
        raise ValueError(f"2차 데이터 형식(observation.state.*)이 아닙니다: {path}")
    label = LABELS.get(path.parent.name.lower())
    return Episode(name=path.stem, path=path, df=df, label=label)


def load_dir(root: str | Path) -> list[Episode]:
    """root 아래 모든 CSV를 (하위 폴더 포함) 이름순으로 불러온다."""
    root = Path(root)
    # .ipynb_checkpoints 같은 숨김 폴더의 사본은 건너뛴다
    paths = sorted((p for p in root.rglob("*.csv") if not any(part.startswith(".") for part in p.relative_to(root).parts)),
                   key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"CSV 파일이 없습니다: {root}")
    return [load_episode(p) for p in paths]


def labels(episodes: list[Episode]) -> np.ndarray:
    return np.array([e.label for e in episodes])
