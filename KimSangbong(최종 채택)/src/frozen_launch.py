"""Resource loading and the original Centered-Motion launcher sequence."""

from hashlib import sha256
from io import BytesIO
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import pandas as pd
from guarded_chart import score_guarded
from centered_runtime import replace_sim
from mixed_demo.telemetry import read_csv
from motion import add_var, assign, describe

MODEL_DIR = (Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]) / "models"
MODEL_VERSION = "M1-COORDINATION10-SHARED2D-20261212"
MODEL_HASHES = {
    "coordination10_sim.json": "62374ae29a3b69a0882305177320f9cf9cafe2d69edc1fd0b3ce226e63a6ee9e",
    "demo_model.joblib": "51ac8b00e040832f7f67bdd2bdde4490ce8169f6f2739ee4595d4780028e659c",
    "centered_sim.json": "634deb1e7e1bd2611b893a3d1954371e41b2ab7f0b4d3ba17157588aca14d0eb",
    "motion_reference.json": "af3a6fc0683c24700eb05c34d11f4aec82a5e590ba51244706d4dbdb6fdb8c07",
}


def with_motion(result, paths, reference):
    rows = []
    for path, domain in zip(paths, result.domain_route, strict=True):
        features, var_input = describe(read_csv(path), domain)
        model = reference[domain]
        if model["var_transition"] is not None:
            add_var(features, var_input, model["var_transition"])
        rows.append(assign(features, domain, model))
    return pd.concat([result, pd.DataFrame(rows, index=result.index)], axis=1)


def load_models(variant="coordination10"):
    if variant not in ("coordination10", "centered91"):
        raise ValueError(f"Unknown variant: {variant}")
    checkpoint = "coordination10_sim.json" if variant == "coordination10" else "centered_sim.json"
    payloads = {}
    for filename, expected in MODEL_HASHES.items():
        payload = (MODEL_DIR / filename).read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"Frozen resource checksum mismatch: {filename}")
        payloads[filename] = payload
    return (joblib.load(BytesIO(payloads["demo_model.joblib"])),
            json.loads(payloads[checkpoint]),
            json.loads(payloads["motion_reference.json"]))


def score_paths(paths, models):
    guarded, centered, motion = models
    return with_motion(replace_sim(score_guarded(paths, guarded), paths, centered), paths, motion)
