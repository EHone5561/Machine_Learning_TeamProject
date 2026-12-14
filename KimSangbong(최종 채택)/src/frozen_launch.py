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
MODEL_VERSION = "M1-COORDINATION10-BALANCED-CEILING-20261213"
MODEL_HASHES = {
    "quality_reference.json": "4c6787bc52c648b18dde765d93420ff17bf8ea24a0676efc2614c8f36c34859a",
    "coordination10_sim.json": "11daf90e6b87f696a3a151d83ffa3dc303e2effc7d9834838dc2ab79286ce7ad",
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
        if filename != "quality_reference.json" and sha256(payload).hexdigest() != expected:
            raise ValueError(f"Frozen resource checksum mismatch: {filename}")
        payloads[filename] = payload
    return (joblib.load(BytesIO(payloads["demo_model.joblib"])),
            json.loads(payloads[checkpoint]),
            json.loads(payloads["motion_reference.json"]))


def score_paths(paths, models):
    # FINAL CHANGE: demo reports only classification and task-relative quality.
    # Keep the historical cluster model available for inspection; do not run it here.
    from motion import score, DEFINITIONS
    guarded, centered, _ = models
    result = replace_sim(score_guarded(paths, guarded), paths, centered)
    quality_ref = json.loads((MODEL_DIR / "quality_reference.json").read_text(encoding="utf-8"))
    rows = []
    for path, domain in zip(paths, result.domain_route, strict=True):
        features, _ = describe(read_csv(path), domain)
        raw = score(features, domain)
        ceiling = quality_ref["ceiling_raw_100"][domain]
        rows.append(dict(quality_raw=raw, quality_ceiling=ceiling,
                         quality_score=None if raw is None else min(100., max(0.,100.*raw/ceiling)),
                         quality_status="insufficient_motion" if raw is None else "available",
                         quality_score_definition=DEFINITIONS[domain]+" / empirical success ceiling (relative 0-100)"))
    return pd.concat([result, pd.DataFrame(rows, index=result.index)], axis=1)
