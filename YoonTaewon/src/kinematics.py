"""근사 순기구학 (robot_arm_viewer.html 의 fk 와 같은 식).

링크 길이와 어깨 위치는 **추정값**이다 (실제 Alice M1 사양 아님).
실제 값을 멘토에게 받으면 LEN / SHOULDER 만 바꾸면 된다.
좌표: x=앞, y=왼쪽, z=위 (m). 바닥 격자는 z=0.9 (골반 높이).
"""
from __future__ import annotations

import numpy as np

LEN = {"u": 0.28, "f": 0.25, "h": 0.09}  # 위팔, 아래팔, 손목→손바닥 중심
SHOULDER = {"l": np.array([0.0, 0.2, 1.4]), "r": np.array([0.0, -0.2, 1.4])}


def _rx(t):
    c, s = np.cos(t), np.sin(t)
    o, z = np.ones_like(t), np.zeros_like(t)
    return np.stack([o, z, z, z, c, -s, z, s, c], -1).reshape(*t.shape, 3, 3)


def _ry(t):
    c, s = np.cos(t), np.sin(t)
    o, z = np.ones_like(t), np.zeros_like(t)
    return np.stack([c, z, s, z, o, z, -s, z, c], -1).reshape(*t.shape, 3, 3)


def _rz(t):
    c, s = np.cos(t), np.sin(t)
    o, z = np.ones_like(t), np.zeros_like(t)
    return np.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(*t.shape, 3, 3)


def forward_kinematics(arm: np.ndarray, side: str = "l") -> dict[str, np.ndarray]:
    """arm: (T, 7) = sh_p, sh_r, sh_y, el_p, wr_y, wr_p, wr_r.
    반환: 팔꿈치 E, 손목 W, 손바닥 중심 P 의 위치 (각각 (T, 3))."""
    sh_p, sh_r, sh_y, el_p, wr_y, wr_p, wr_r = arm.T
    S = SHOULDER[side]
    R = _ry(sh_p) @ _rx(sh_r) @ _rz(sh_y)
    E = S + R @ np.array([0, 0, -LEN["u"]])
    R = R @ _ry(el_p)
    W = E + R @ np.array([0, 0, -LEN["f"]])
    R = R @ _rz(wr_y) @ _ry(-wr_p) @ _rx(wr_r)
    P = W + R @ np.array([0, 0, -LEN["h"]])
    return {"E": E, "W": W, "P": P, "R": R}
