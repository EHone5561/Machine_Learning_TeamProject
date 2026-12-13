"""Source audit, trajectory features and conditional torso-frame kinematics."""

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import periodogram
from scipy.spatial.transform import Rotation


JOINTS = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
FINGERS = ("index", "middle", "ring", "pinky")
REFLECTION = np.array([1, -1, -1, 1, -1, 1, -1])
META = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


@dataclass
class Episode:
    key: str
    domain: int
    label: int
    t: np.ndarray
    q: np.ndarray
    a: np.ndarray
    hand: np.ndarray
    hand_a: np.ndarray


def digest(path):
    with Path(path).open("rb") as file:
        h = sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_archive(path, domain):
    episodes, audit, channels = [], [], []
    with ZipFile(path) as archive:
        members = sorted(n for n in archive.namelist()
                         if re.search(r"/(fail|success)/episode_\d+\.csv$", n) and "__MACOSX" not in n)
        for member in members:
            data = archive.read(member)
            df = pd.read_csv(BytesIO(data))
            label_folder, filename = member.split("/")[-2:]
            stem = Path(filename).stem
            key = f"{'second' if domain else 'first'}/{stem}"
            time = df.timestamp.to_numpy(float)
            t = time - time[0]
            dt = np.diff(t)
            number = int(stem.split("_")[-1])
            channel_names = list(df.columns.difference(list(META), sort=False))
            values = df[channel_names].to_numpy(float)
            finite = np.isfinite(values)
            if not finite.all() or not np.isfinite(t).all() or np.any(dt <= 0):
                raise ValueError(f"Nonfinite telemetry or non-increasing timestamp in {member}")
            frame = df.frame_index.to_numpy()
            changed = np.any(np.diff(values, axis=0) != 0, axis=1)
            changed_indices = np.flatnonzero(changed)
            audit.append(dict(key=key, member=member, bytes=len(data),
                              sha256=sha256(data).hexdigest(),
                              motion_sha256=sha256(values.tobytes()).hexdigest(),
                              rows=len(df), columns=len(df.columns), first_timestamp=time[0],
                              duration=t[-1], dt_min=dt.min(), dt_median=np.median(dt),
                              dt_max=dt.max(), nominal_hz=1 / np.median(dt),
                              missing=int((~finite).sum()),
                              row_frame_nonconsecutive=int(np.sum(np.diff(frame) != 1)),
                              episode_id_mismatch=int(np.sum(df.episode_index != number)),
                              global_index_nonconsecutive=int(np.sum(np.diff(df["index"]) != 1)),
                              first_global_index=int(df["index"].iloc[0]), task_count=df.task_index.nunique(),
                              constant_channels=int(np.sum(np.ptp(values, axis=0) == 0)),
                              repeated_motion_rows=int((~changed).sum()),
                              initial_frozen_rows=int(changed_indices[0] + 1) if changed.any() else len(df),
                              terminal_frozen_rows=int(len(df) - changed_indices[-1] - 1) if changed.any() else len(df)))
            for name, x in zip(channel_names, values.T):
                dx = np.diff(x)
                channels.append(dict(key=key, channel=name, min=x.min(), max=x.max(),
                                     initial=x[0], terminal=x[-1], unique=len(np.unique(x)),
                                     repeated_steps=int(np.sum(dx == 0)),
                                     jumps_gt_pi=int(np.sum(np.abs(dx) > np.pi)),
                                     on_1e4_grid=np.mean(np.abs(x * 10000 - np.rint(x * 10000)) < 1e-6)))
            state = "observation.state." if "observation.state.l_sh_p" in df else "state."
            arm_names = [[f"{side}_{joint}" for joint in JOINTS] for side in "lr"]
            if domain:
                hand_names = [[f"{side}_{finger}" for finger in FINGERS] for side in ("left", "right")]
            else:
                hand_names = [[f"{side}_hand_{finger}" for finger in FINGERS] for side in "lr"]

            def extract(prefix, names):
                return np.stack([df[[prefix + name for name in side]].to_numpy(float)
                                 for side in names], axis=1)

            episodes.append(Episode(key, domain, int(label_folder == "success"), t,
                                    extract(state, arm_names), extract("action.", arm_names),
                                    extract(state, hand_names), extract("action.", hand_names)))
    return episodes, audit, channels


def interpolate(t, x, grid):
    shape = x.shape
    columns = [np.interp(grid, t, col) for col in x.reshape(len(t), -1).T]
    return np.asarray(columns).T.reshape(len(grid), *shape[1:])


def resample(e, grid):
    return replace(e, t=grid, **{name: interpolate(e.t, getattr(e, name), grid)
                                for name in ("q", "a", "hand", "hand_a")})


def observed_prefix(e, seconds):
    keep = (e.t <= seconds + 1e-10).sum()
    return replace(e, t=e.t[:keep], q=e.q[:keep], a=e.a[:keep],
                   hand=e.hand[:keep], hand_a=e.hand_a[:keep])


def velocity(t, x):
    return np.gradient(x, t, axis=0)


def smooth(t, x):
    return gaussian_filter1d(x, 0.16 / np.median(np.diff(t)), axis=0, mode="nearest")


def active_arm(q):
    return int(np.argmax(np.linalg.norm(np.quantile(q, .95, axis=0) -
                                        np.quantile(q, .05, axis=0), axis=1)))


def correlation(a, b):
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide((a * b).sum(axis=0), denom, out=np.zeros_like(denom), where=denom > 1e-12)


def alignment(t, q, hand):
    """Episode-local descriptive boundaries. The hand event can be absent."""
    v = velocity(t, smooth(t, q))
    energy = np.linalg.norm(v, axis=1)
    cumulative = np.cumsum(energy * np.gradient(t))
    if cumulative[-1] > 1e-12:
        energy_bounds = np.interp([.05, .35, .65, .95], cumulative / cumulative[-1], t)
    else:
        energy_bounds = t[-1] * np.array([.05, .35, .65, .95])
    # Normalization within each recorded finger avoids borrowing amplitude across domains.
    lo, hi = np.quantile(hand, [.05, .95], axis=0)
    movable = hi - lo > .01
    grip = np.zeros(len(t))
    close = opening = np.nan
    if movable.any():
        grip = np.median((hand[:, movable] - lo[movable]) / (hi - lo)[movable], axis=1)
        grip = smooth(t, grip)
        middle = t >= .15 * t[-1]
        peak = np.flatnonzero(middle)[np.argmax(grip[middle])]
        closed = np.flatnonzero((grip >= .65) & (np.arange(len(t)) <= peak))
        opened = np.flatnonzero((grip <= .40) & (np.arange(len(t)) > peak))
        if len(closed) and len(opened) and grip[peak] >= .65:
            close, opening = t[closed[0]], t[opened[0]]
    change = changepoints(np.column_stack([np.log1p(energy), grip]), 4)
    return energy, grip, energy_bounds, close, opening, t[change]


def changepoints(x, phases):
    """Exact piecewise-constant segmentation of an evenly spaced 48-point profile."""
    sample = np.linspace(0, len(x) - 1, min(48, len(x))).astype(int)
    x = x[sample]
    n = len(x)
    if n < 2 * phases:
        return sample[np.linspace(1, n - 1, phases - 1).astype(int)]
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    cs = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
    cs2 = np.r_[0, np.cumsum(np.sum(x * x, axis=1))]
    cost = np.full((phases + 1, n + 1), np.inf)
    prev = np.zeros((phases + 1, n + 1), dtype=int)
    cost[0, 0] = 0
    for k in range(1, phases + 1):
        for j in range(2 * k, n + 1):
            i = np.arange(2 * (k - 1), j - 1)
            cc = cost[k - 1, i] + cs2[j] - cs2[i] - ((cs[j] - cs[i]) ** 2).sum(axis=1) / (j - i)
            prev[k, j] = i[np.argmin(cc)]
            cost[k, j] = cc.min()
    j = n
    bounds = []
    for k in range(phases, 1, -1):
        j = prev[k, j]
        bounds.append(sample[j])
    return np.array(bounds[::-1], dtype=int)


def joint_metrics(t, q):
    qs = smooth(t, q)
    v = velocity(t, qs)
    a = velocity(t, v)
    jerk = velocity(t, a)
    uniform_x = interpolate(t, qs, np.linspace(0, t[-1], len(t)))
    f, power = periodogram(uniform_x, fs=(len(t) - 1) / t[-1], axis=0, detrend="linear")
    active = np.abs(v) >= np.maximum(.1 * np.max(np.abs(v), axis=0), 1e-8)
    signed = np.sign(np.where(active, v, 0))
    reversals = np.array([np.sum(np.diff(s[s != 0]) != 0) for s in signed.T])
    tail = t >= .85 * t[-1]
    last = np.max(np.where(active, t[:, None], 0), axis=0)
    return dict(displacement=q[-1] - q[0], span=np.ptp(q, axis=0),
                variation=np.sum(np.abs(np.diff(q, axis=0)), axis=0),
                rate_q95=np.quantile(np.abs(v), .95, axis=0), rate_peak=np.max(np.abs(v), axis=0),
                rate_rms=np.sqrt(np.mean(v * v, axis=0)),
                accel_q95=np.quantile(np.abs(a), .95, axis=0),
                jerk_q95=np.quantile(np.abs(jerk), .95, axis=0), reversals=reversals,
                settled_tail_seconds=t[-1] - last,
                terminal_rate=np.sqrt(np.mean(v[tail] ** 2, axis=0)),
                endpoint_excursion=np.maximum(np.max(q, axis=0) - np.maximum(q[0], q[-1]),
                                               np.minimum(q[0], q[-1]) - np.min(q, axis=0)),
                spectral_centroid=(f[:, None] * power).sum(axis=0) / np.maximum(power.sum(axis=0), 1e-15))


def pack(features, family, values, names):
    for name, value in zip(names, np.ravel(values), strict=True):
        features[f"{family}|{name}"] = float(value)


def phase_features(features, family, t, q, a, bounds):
    for j, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        length = max(hi - lo, 1e-8)
        grid = np.linspace(lo, hi, 13)
        qs, acts = interpolate(t, q, grid), interpolate(t, a, grid)
        v, cmd = np.diff(qs, axis=0), np.diff(acts, axis=0)
        values = np.r_[np.sum(np.abs(v), axis=0), np.quantile(np.abs(v), .90, axis=0),
                       np.quantile(np.abs(np.diff(v, axis=0)), .9, axis=0),
                       correlation(v, cmd), length / t[-1]]
        names = [f"{j}_{metric}_{name}" for metric in ("variation", "rate_proxy", "roughness_proxy", "agreement")
                 for name in JOINTS] + [f"{j}_fraction"]
        pack(features, family, values, names)


def features(e, samples=64, complete=True):
    side = active_arm(e.q)
    reflect = REFLECTION if side else np.ones(7)
    q, action = e.q[:, side] * reflect, e.a[:, side] * reflect
    h, ha, t = e.hand[:, side], e.hand_a[:, side], e.t
    progress = np.linspace(0, t[-1], samples)
    normalized = interpolate(t, q, progress)
    anchored = normalized - normalized[0]
    dq = np.diff(anchored, axis=0)
    v = velocity(t, smooth(t, q))
    u = velocity(t, smooth(t, action))
    values = {}
    pack(values, "clock", [t[-1], len(t), np.median(np.diff(t)), np.std(np.diff(t))],
         ["duration", "rows", "median_step", "step_sd"])
    pack(values, "identity", [side], ["dominant_side"])
    pack(values, "pose", q[0], [f"initial_{j}" for j in JOINTS])
    pack(values, "pose", q[-1], [f"terminal_{j}" for j in JOINTS])
    pack(values, "path", abs(anchored[-1]), [f"displacement_{j}" for j in JOINTS])
    pack(values, "path", np.ptp(normalized, axis=0), [f"span_{j}" for j in JOINTS])
    pack(values, "path", np.sum(np.abs(dq), axis=0), [f"variation_{j}" for j in JOINTS])
    pack(values, "path", np.quantile(np.abs(dq), .95, axis=0), [f"increment_q95_{j}" for j in JOINTS])
    pack(values, "shape", np.quantile(np.abs(np.diff(dq, axis=0)), .95, axis=0), [f"roughness_{j}" for j in JOINTS])
    pack(values, "shape", np.mean(np.abs(dq[-9:]), axis=0), [f"tail_{j}" for j in JOINTS])
    pack(values, "shape", np.mean(np.abs(dq[:9]), axis=0), [f"start_{j}" for j in JOINTS])
    pack(values, "rates", np.quantile(np.abs(v), .95, axis=0), [f"rate_q95_{j}" for j in JOINTS])
    pack(values, "rates", np.quantile(np.abs(velocity(t, v)), .95, axis=0), [f"accel_q95_{j}" for j in JOINTS])
    pack(values, "response", correlation(v, u), [f"rate_agreement_{j}" for j in JOINTS])
    pack(values, "response", correlation(np.diff(h, axis=0), np.diff(ha, axis=0)), FINGERS)
    pack(values, "response", correlation(dq, np.diff(interpolate(t, action, progress), axis=0)),
         [f"progress_agreement_{j}" for j in JOINTS])
    pack(values, "fingers", np.quantile(h, .95, axis=0) - np.quantile(h, .05, axis=0), FINGERS)
    pack(values, "precision", [np.mean(np.abs(q * 1e4 - np.rint(q * 1e4)) < 1e-6),
                               np.mean(np.diff(q, axis=0) == 0)], ["grid_1e4", "repeated_fraction"])
    centered = dq - dq.mean(axis=0)
    cov = centered.T @ centered
    scale = np.sqrt(np.diag(cov))
    cov /= np.maximum(scale[:, None] * scale[None, :], 1e-15)
    i, j = np.triu_indices(len(JOINTS), k=1)
    pack(values, "coord", cov[i, j], [f"{JOINTS[i]}_{JOINTS[j]}" for i, j in zip(i, j)])
    singular = np.linalg.svd(centered, compute_uv=False) ** 2
    pack(values, "coord", singular[:3] / max(singular.sum(), 1e-15), ["pc1", "pc2", "pc3"])
    if not complete:
        return values, None, None
    energy, grip, energy_b, close, opening, change = alignment(t, q, h)
    fixed = np.linspace(0, t[-1], 5)
    phase_features(values, "phase_fixed", t, q, action, fixed)
    phase_features(values, "phase_energy", t, q, action, np.r_[0., energy_b[[0, 2, 3]], t[-1]])
    phase_features(values, "phase_change", t, q, action, np.r_[0., change, t[-1]])
    valid = np.isfinite(close + opening) and close > 0 and opening < t[-1]
    event_bounds = np.array([0., close, (close + opening) / 2, opening, t[-1]]) if valid else fixed
    phase_features(values, "phase_grip", t, q, action, event_bounds)
    pack(values, "phase_grip", [valid], ["detected"])
    events = dict(arm=side, onset=energy_b[0], energy_35=energy_b[1], energy_65=energy_b[2],
                  rest=energy_b[3], close=close, opening=opening, has_event=valid,
                  cp1=change[0], cp2=change[1], cp3=change[2])
    event_grid = np.interp(np.linspace(0, 4, samples), np.arange(5), event_bounds)
    event_path = interpolate(t, q, event_grid) - q[0]
    curves = np.column_stack([progress, normalized, anchored, event_path,
                             np.interp(progress, t, energy), np.interp(progress, t, grip)])
    return values, events, curves


class Kinematics:
    def __init__(self, path, expected_hash):
        if digest(path) != expected_hash:
            raise ValueError("URDF does not match the inspected manufacturer revision")
        self.joints = {j.attrib["name"]: j for j in ET.parse(path).getroot().findall("joint")}

    def forward(self, q, side):
        pos = np.zeros((len(q), 3))
        rot = np.tile(np.eye(3), (len(q), 1, 1))
        axes, origins, limits = [], [], []
        for i, name in enumerate([f"{side}_{name}" for name in (*JOINTS, "hand")]):
            joint = self.joints[name]
            origin = joint.find("origin").attrib
            xyz, rpy = [np.fromstring(origin[key], sep=" ") for key in ("xyz", "rpy")]
            pos += rot @ xyz
            rot = rot @ Rotation.from_euler("xyz", rpy).as_matrix()
            if i == len(JOINTS):
                break
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            axis /= np.linalg.norm(axis)
            origins.append(pos.copy())
            axes.append(rot @ axis)
            lim = joint.find("limit").attrib
            limits.append([float(lim["lower"]), float(lim["upper"])])
            rot = rot @ Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
        jac = np.cross(np.stack(axes, axis=1), pos[:, None, :] - np.stack(origins, axis=1))
        sigma = np.linalg.svd(jac.transpose(0, 2, 1), compute_uv=False)
        limits = np.asarray(limits)
        margin = np.minimum(q - limits[:, 0], limits[:, 1] - q)
        return pos, rot, sigma[:, -1], margin
