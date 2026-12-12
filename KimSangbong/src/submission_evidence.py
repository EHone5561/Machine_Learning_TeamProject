"""Read and reconcile the saved development evidence without fitting models."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OOF = "averaged_scores_pooled_OOF"
REPLAY = "full_fit_resubstitution"
BLOCKS = {"averaged_scores_block_0": "Late → early",
          "averaged_scores_block_1": "Early → late"}
PERFORMANCE_COLUMNS = ["model", "domain", "n", "balanced_accuracy", "auroc", "auprc", "f1"]


def table(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def record(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def cohort():
    metadata = table("inspection/episode_integrity")
    assert metadata["key"].is_unique and metadata["sha256"].is_unique
    assert metadata["motion_sha256"].is_unique and len(metadata) == 91
    return metadata.assign(domain=metadata.domain.map({0: "Real", 1: "Sim"}))


def domain_shift():
    metadata = cohort()
    features = table("inspection/episode_features")[["key", "pose|initial_el_p"]]
    return metadata.merge(features, on="key", validate="one_to_one")


def performance(scope):
    rows = table("method/performance")
    return rows[rows.scope.eq(scope)].copy()


def block_performance():
    rows = table("method/performance")
    selected = rows[rows.scope.isin(BLOCKS) & rows.domain.isin(["Real", "Sim"])]
    return selected.assign(direction=selected.scope.map(BLOCKS))


def centered_oof():
    archive = table("classification/integrated_predictions")
    selection = archive.query('candidate == "B" and method == "raw_neutral_prior_score"')
    keys = ["key", "domain", "block", "label"]
    assert selection.groupby(keys).pairing.nunique().eq(2).all()
    output = selection.groupby(keys, as_index=False).score.mean()
    output["prediction"] = output.score.ge(.5).astype(int)
    output["domain"] = output.domain.map({0: "Real", 1: "Sim"})
    return output


def confusion(frame):
    return pd.crosstab(frame.label, frame.prediction).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()


def oof_confusions():
    episodes = centered_oof()
    archived = performance(OOF).query('model == "Centered"').set_index("domain")
    matrices = {domain: confusion(episodes[episodes.domain.eq(domain)]) for domain in ("Real", "Sim")}
    for domain, matrix in matrices.items():
        expected = archived.loc[domain, ["tn", "fp", "fn", "tp"]].to_numpy(dtype=float)
        np.testing.assert_array_equal(matrix.ravel(), expected)
    return matrices


def optional_inference(inference_path=None, labels_path=None):
    if inference_path is None:
        return "Optional inference file has not been selected.", None, None
    predicted = pd.read_csv(inference_path)
    required = {"episode_id", "prediction", "domain", "quality_score"}
    if not required.issubset(predicted.columns) or predicted.episode_id.isna().any() or not predicted.episode_id.is_unique:
        raise ValueError("Inference CSV must have unique, nonempty episode_id and the exported prediction, domain and quality fields.")
    if not predicted.prediction.isin(["success", "fail"]).all():
        raise ValueError("Expected prediction entries of success or fail.")
    summary = predicted.groupby("domain").agg(episodes=("episode_id", "size"),
                                               median_quality=("quality_score", "median"))
    if labels_path is None:
        return "Inference labels were not supplied. Outcome-dependent metrics are disabled for this file.", summary, None
    labels = pd.read_csv(labels_path)
    if (not {"episode_id", "label"}.issubset(labels.columns) or labels.episode_id.isna().any()
            or not labels.episode_id.is_unique or not labels.label.isin([0, 1]).all()):
        raise ValueError("Labels CSV must have unique, nonempty episode_id and verified binary label (0 or 1).")
    matched = predicted.merge(labels[["episode_id", "label"]], on="episode_id", validate="one_to_one")
    if matched.empty:
        return "No supplied labels match the inference episode IDs.", summary, None
    matched["correct"] = matched.prediction.eq(matched.label.map({0: "fail", 1: "success"}))
    accuracy = matched.groupby("domain").agg(labeled_episodes=("episode_id", "size"), accuracy=("correct", "mean"))
    return f"Matched {len(matched)} of {len(predicted)} predictions to explicit label IDs.", summary, accuracy
