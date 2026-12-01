"""에피소드 CSV 불러오기와 단계(phase) 분할.

- 레이블은 상위 폴더 이름(success / fail)에서 읽는다. 다른 이름이면 label=None (테스트 데이터).
- 단계 분할: 왼손 네 손가락 쥠 값의 평균으로 '잡고 있는 구간'을 찾는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30.0
ARM_JOINTS = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
HAND_JOINTS = ["hand_index", "hand_middle", "hand_pinky", "hand_ring", "hand_thumb_y", "hand_thumb_p"]
FINGERS = ["hand_index", "hand_middle", "hand_pinky", "hand_ring"]
JOINTS = ARM_JOINTS + HAND_JOINTS  # 한쪽 팔 13개
LABELS = {"success": 1, "fail": 0}


def cols(kind: str, side: str, joints=JOINTS) -> list[str]:
    """예: cols('state', 'l', ARM_JOINTS) -> ['state.l_sh_p', ...]"""
    return [f"{kind}.{side}_{j}" for j in joints]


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
    phases: Phases = field(init=False)

    def __post_init__(self):
        self.phases = segment_phases(self.df)

    @property
    def n(self) -> int:
        return len(self.df)

    def arr(self, kind: str = "state", side: str = "l", joints=JOINTS) -> np.ndarray:
        """(T, len(joints)) 배열."""
        return self.df[cols(kind, side, joints)].to_numpy(dtype=float)

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / FPS


def grip_signal(df: pd.DataFrame, side: str = "l", kind: str = "state") -> np.ndarray:
    """네 손가락 쥠 값의 평균 (0=폄, ~1.57=쥠)."""
    return df[cols(kind, side, FINGERS)].to_numpy(dtype=float).mean(axis=1)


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


def segment_phases(df: pd.DataFrame, side: str = "l", thresh: float = 0.5) -> Phases:
    """쥠 신호가 (최소 + thresh·범위)를 넘는 가장 긴 구간을 '잡고 있는 구간'으로 본다."""
    g = grip_signal(df, side)
    n = len(g)
    lo, hi = g.min(), g.max()
    if hi - lo < 0.2:  # 손을 거의 안 쥠 → 분할 실패, 가운데 1/3을 잡은 구간으로 가정
        return Phases(grasp=n // 3, release=2 * n // 3, n=n, ok=False)
    run = _longest_run(g > lo + thresh * (hi - lo))
    grasp, release = run
    return Phases(grasp=grasp, release=release, n=n)


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    label = LABELS.get(path.parent.name.lower())
    return Episode(name=path.stem, path=path, df=df, label=label)


def load_dir(root: str | Path) -> list[Episode]:
    """root 아래 모든 CSV를 (하위 폴더 포함) 이름순으로 불러온다.
    .ipynb_checkpoints 처럼 점(.)으로 시작하는 숨김 폴더 안의 파일은 건너뛴다."""
    root = Path(root)
    paths = sorted((p for p in root.rglob("*.csv")
                    if not any(part.startswith(".") for part in p.relative_to(root).parts)),
                   key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"CSV 파일이 없습니다: {root}")
    return [load_episode(p) for p in paths]


def labels(episodes: list[Episode]) -> np.ndarray:
    return np.array([e.label for e in episodes])
