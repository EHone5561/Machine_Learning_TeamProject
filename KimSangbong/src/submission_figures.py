"""Render slide-ready figures from saved ALICE-M1 development artifacts."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

from submission_evidence import (
    ROOT, OOF, block_performance, domain_shift, oof_confusions, performance, record, table,
)

INK, BLUE, GOLD, GREEN = "#243448", "#285C8F", "#AF641E", "#18715F"
GRID = "#E2E7EC"
DOMAIN = {"Real": BLUE, "Sim": GOLD}
OUTCOME = {"Success": GREEN, "Failure": INK}
FEATURES = {
    "transport": "Closed-window directness", "release_travel": "Near-opening travel",
    "roughness": "Increment roughness", "coordination": "Leading coordination share",
    "path_length": "Total joint travel", "path_directness": "Whole-episode directness",
    "tail_fraction": "Late travel fraction", "tracking": "Command agreement",
}


def style():
    sns.set_theme(context="notebook", style="white",
                  rc={"font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
                      "text.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                      "axes.spines.right": False, "figure.facecolor": "white", "svg.fonttype": "none",
                      "svg.hashsalt": "alice-m1-submission", "axes.labelpad": 8,
                      "legend.frameon": False, "axes.titlesize": 11})


def canvas(title, subtitle, size=(7.6, 4.5)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.suptitle(title, x=.018, ha="left", fontsize=17, fontweight="bold")
    ax.set_title(subtitle, loc="left", color=INK, pad=13)
    return fig, ax


def architecture():
    fig, ax = canvas("ALICE-M1 inference hierarchy",
                     "Frozen Centered-Motion release · one trajectory per decision", (10.2, 6.0))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")

    def node(x, y, width, height, heading, detail, color=INK):
        box = FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                             boxstyle="round,pad=0.06,rounding_size=0.13",
                             facecolor="white", edgecolor=color, linewidth=1.6)
        ax.add_patch(box)
        ax.text(x, y + .20, heading, ha="center", va="center", fontweight="bold", color=color)
        ax.text(x, y - .24, detail, ha="center", va="center", fontsize=9, linespacing=1.2)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.2, "shrinkA": 2, "shrinkB": 3})

    node(5, 9.05, 5.1, 1.04, "Normalize named CSV channels", "Timestamps · bilateral observed and commanded joints")
    node(5, 7.35, 5.1, 1.04, "Infer the domain and active arm", "Calibrated physical gate g · arm motion and signed chart")
    arrow((5, 8.48), (5, 7.92))
    node(2.47, 5.3, 4.55, 1.48, "Real route   g < 0.5",
         "Legacy efficiency and VAR4\nGuarded right-arm retry · pooled fallback", BLUE)
    node(7.53, 5.3, 4.55, 1.48, "Sim route   g ≥ 0.5",
         "Centered path, shape, coordination and response\nRemove the training source prior for the decision", GOLD)
    arrow((4.35, 6.78), (2.47, 6.07))
    arrow((5.65, 6.78), (7.53, 6.07))
    node(5, 3.29, 5.82, 1.28, "Guarded mixture and binary outcome",
         "Continuous weighting · original Sim head on the Real route\nCentered replacement on the Sim route · decision cutoff 0.5")
    arrow((2.47, 4.52), (4.33, 3.96))
    arrow((7.53, 4.52), (5.67, 3.96))
    node(5, 1.25, 7.1, 1.48, "Motion outputs within the inferred domain",
         "Nearest frozen profile · distance and boundary status\nReal joint-path efficiency or Sim command agreement", GREEN)
    arrow((5, 2.60), (5, 2.02))
    return fig


def domain_distribution(column, label, title):
    frame = domain_shift()
    fig, ax = canvas(title, "Archived development recordings · Real n=48 · Sim n=43")
    sns.boxplot(data=frame, x=column, y="domain", hue="domain", order=list(DOMAIN),
                palette=DOMAIN, fliersize=0, width=.44, ax=ax, legend=False)
    sns.stripplot(data=frame, x=column, y="domain", order=list(DOMAIN), color=INK,
                  jitter=False, alpha=.36, size=4, ax=ax)
    ax.set(xlabel=label, ylabel="")
    ax.grid(axis="x", color=GRID)
    return fig


def classification():
    rows = performance(OOF).query('domain in ["Real", "Sim", "pooled", "domain_macro"]')
    names = {"pooled": "Pooled  (n=91)", "domain_macro": "Domain macro",
             "Real": "Real  (n=48)", "Sim": "Sim  (n=43)"}
    fig, ax = canvas("Centered improves pooled balanced accuracy",
                     "Pairing-averaged out-of-fold · ○ Guarded · ◆ Centered · cutoff 0.5")
    for i, domain in enumerate(names):
        points = rows[rows.domain.eq(domain)].set_index("model").balanced_accuracy
        ax.plot(points[["Guarded", "Centered"]], [i, i], color=GRID, linewidth=2.5)
        for model, color, marker in (("Guarded", INK, "o"), ("Centered", GREEN, "D")):
            if model == "Guarded" and points.Guarded == points.Centered:
                ax.scatter(points[model], i, edgecolor=INK, marker=marker, s=115, facecolors="none", zorder=3)
            else:
                ax.scatter(points[model], i, edgecolor=color, marker=marker, s=58, zorder=3,
                           facecolors="none" if model == "Guarded" else color)
        ax.text(.965, i, f"{points.Centered:.3f}", ha="right", va="center", color=GREEN, fontweight="bold")
    ax.set(xlim=(.35, 1), yticks=range(len(names)), yticklabels=list(names.values()),
           xlabel="Balanced accuracy")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    return fig


def block_transfer(domain):
    rows = block_performance().query("domain == @domain")
    fig, ax = canvas(f"{domain} performance by transfer direction",
                     "Pairing-averaged out-of-fold scores · cutoff 0.5")
    positions = np.arange(2)
    for offset, model, color in ((-.18, "Guarded", INK), (.18, "Centered", DOMAIN[domain])):
        values = rows.query("model == @model").set_index("direction").reindex(["Late → early", "Early → late"])
        bars = ax.bar(positions + offset, values.balanced_accuracy, width=.31, color=color, label=model)
        ax.bar_label(bars, fmt="%.3f", padding=4, color=INK, fontsize=10)
    ax.axhline(.5, ls="--", lw=1, color=INK, alpha=.6)
    ax.set(ylim=(0, 1), ylabel="Balanced accuracy", xticks=positions,
           xticklabels=[f"Late → early\n(n={int(values.iloc[0].n)})",
                        f"Early → late\n(n={int(values.iloc[1].n)})"])
    ax.legend(loc="upper left")
    return fig


def confusion_figure(domain):
    matrix = oof_confusions()[domain]
    fig, ax = canvas(f"{domain} outcome confusion matrix",
                     f"Centered · pairing-averaged out-of-fold · n={matrix.sum()} · cutoff 0.5", (6.2, 4.8))
    sns.heatmap(matrix, cmap=sns.light_palette(DOMAIN[domain], as_cmap=True), annot=True, fmt="d",
                annot_kws={"size": 19}, linewidths=1.2, linecolor="white", cbar=False,
                xticklabels=["Failure", "Success"], yticklabels=["Failure", "Success"], ax=ax)
    ax.set(xlabel="Predicted outcome", ylabel="Recorded outcome")
    ax.tick_params(axis="y", labelrotation=0)
    return fig


def attribution(domain):
    frame = table("method/group_attribution").query("domain == @domain").copy()
    labels = {"E": "Transport efficiency", "VAR4": "VAR4", "coord": "Coordination", "path": "Path",
              "shape": "Shape", "response": "Response", "coord+response": "Coordination + response"}
    groups = frame.groupby("group").delta_logloss_permutation.mean().sort_values().index
    fig, ax = canvas(f"{domain} feature attribution",
                     "Held-out perturbations · dots are pairing × block · diamonds are fold means")
    for i, group in enumerate(groups):
        scores = frame[frame.group.eq(group)].delta_logloss_permutation
        ax.scatter(scores, np.full(len(scores), i), s=40, color=DOMAIN[domain], alpha=.52)
        ax.scatter(scores.mean(), i, marker="D", s=56, color=INK)
    ax.axvline(0, color=INK, ls="--", linewidth=1)
    ax.set(yticks=np.arange(len(groups)), yticklabels=[labels.get(group, group) for group in groups],
           xlabel="Increase in held-out log loss after shuffling")
    return fig


def projection(domain):
    frame = table("motion/cluster_projection").query("scope == @domain.lower()")
    fig, ax = canvas(f"{domain} motion profile projection",
                     f"Descriptive development PCA · n={len(frame)} · cluster reference fitted in-domain")
    for i, (profile, points) in enumerate(frame.groupby("cluster_id")):
        ax.scatter(points.pc1, points.pc2, color=DOMAIN[domain], s=44, alpha=.8,
                   marker=("o", "^")[i], edgecolor="white", linewidth=.45, label=f"{profile}  n={len(points)}")
    ax.set(xlabel=f"PC 1 ({frame.pc1_share.iloc[0]:.0%} of variance)",
           ylabel=f"PC 2 ({frame.pc2_share.iloc[0]:.0%} of variance)")
    ax.grid(color=GRID)
    ax.legend()
    return fig


def profiles(domain):
    checkpoint = json.loads((ROOT / "models" / "motion_reference.json").read_text(encoding="utf-8"))
    model = checkpoint[domain.lower()]
    matrix = np.asarray(model["centroids"]) / model["weight"]
    limit = max(1.3, np.abs(matrix).max())
    counts = table("motion/episode_assignments").query("domain == @domain.lower()").cluster_id.value_counts()
    fig, ax = canvas(f"{domain} motion profile centroids",
                     "Frozen feature coordinates · descriptive development reference", (7.8, 4.2))
    sns.heatmap(matrix.T, center=0, vmin=-limit, vmax=limit,
                cmap=sns.diverging_palette(240, 42, as_cmap=True), fmt="+.2f", annot=True,
                xticklabels=[f"{name} · n={counts[name]}" for name in model["ids"]],
                yticklabels=[FEATURES.get(feature, feature) for feature in model["columns"]],
                cbar_kws={"label": "Centroid (within-domain SD)"}, ax=ax)
    ax.tick_params(axis="y", labelrotation=0)
    return fig


def trajectories(domain):
    frame = table("motion/representative_wrist_paths").query("domain == @domain")
    fig, ax = canvas(f"Representative {domain} wrist trajectories",
                     "One nearest-centroid episode per profile · nominal torso-frame kinematics")
    for i, (profile, trajectory) in enumerate(frame.groupby("cluster_id")):
        trajectory = trajectory.sort_values("sample")
        color = DOMAIN[domain]
        label = f"{profile} · episode {trajectory.key.iloc[0][-6:]}"
        ax.plot(trajectory.x, trajectory.z, color=color, ls=("-", "--")[i], lw=2, label=label)
        ax.scatter(trajectory.x.iloc[0], trajectory.z.iloc[0], s=55, facecolor="white", edgecolor=color, zorder=3)
        ax.scatter(trajectory.x.iloc[-1], trajectory.z.iloc[-1], s=24, color=color, zorder=3)
    ax.set(xlabel="Torso x (m)", ylabel="Torso z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(title="Open marker = start")
    ax.grid(color=GRID)
    return fig


def composition():
    episodes = table("motion/episode_assignments")
    counts = pd.crosstab(episodes.cluster_id, episodes.label)
    fig, ax = canvas("Every motion profile contains both outcomes",
                     "Descriptive cluster assignments · 91 development episodes")
    left = np.zeros(len(counts))
    for label, outcome in ((1, "Success"), (0, "Failure")):
        bars = ax.barh(counts.index, counts[label], left=left, color=OUTCOME[outcome], label=outcome)
        ax.bar_label(bars, label_type="center", color="white", fontsize=11)
        left += counts[label].to_numpy()
    ax.invert_yaxis()
    ax.set(xlabel="Recorded episodes", ylabel="Motion profile", xlim=(0, 36))
    ax.legend(loc="lower right")
    return fig


def quality(domain):
    frame = table("motion/episode_assignments").query("domain == @domain.lower()").copy()
    frame["outcome"] = frame.label.map({0: "Failure", 1: "Success"})
    counts = frame.outcome.value_counts()
    descriptor = {"Real": "Closed-window joint-path efficiency", "Sim": "Command–observation increment agreement"}[domain]
    fig, ax = canvas(f"{domain} trajectory quality", f"{descriptor} · descriptive development distributions")
    sns.boxplot(data=frame, x="quality_score", y="outcome", hue="outcome", order=list(OUTCOME),
                palette=OUTCOME, fliersize=0, width=.42, ax=ax, legend=False)
    sns.stripplot(data=frame, x="quality_score", y="outcome", order=list(OUTCOME), color=INK,
                  jitter=False, size=4, alpha=.55, ax=ax)
    ax.set(xlabel="Quality score (0–100 scale, observed range)", ylabel="")
    ax.set_yticks([0, 1], [f"{name}  (n={counts[name]})" for name in OUTCOME])
    ax.grid(axis="x", color=GRID)
    return fig


def rotation():
    rows = table("rotation/paired_rotation_loss").query(
        'cohort == "all" and model == "interaction_ridge" and reference == "mean"')
    rows = rows.set_index("test").reindex(["Early", "Later"])
    fig, ax = canvas("Ordinal rotation inference varies by acquisition block",
                     "Held-out Sim video targets · interaction fit against the train-mean baseline")
    y = np.arange(len(rows))
    delta = rows.paired_mae_delta
    ax.errorbar(delta, y, xerr=[delta - rows.conditional_bootstrap_low, rows.conditional_bootstrap_high - delta],
                fmt="o", color=GOLD, markersize=8, capsize=4, lw=2)
    ax.axvline(0, color=INK, ls="--", linewidth=1.2)
    ax.set(yticks=y, yticklabels=[f"{row.train} → {index}  (n={row.n})" for index, row in rows.iterrows()],
           xlabel="Difference in ordinal MAE · conditional 95% bootstrap interval", ylim=(1.55, -.55))
    ax.grid(axis="x", color=GRID)
    return fig


def observability():
    counts = record("rotation/validation")["rotation_endpoint_counts"]
    fig, ax = canvas("Post-release rotation is sparsely observed",
                     "Sim video measurement coverage · 43 development episodes")
    names = ["All Sim episodes", "Informative ordinal intervals", "Exact ordinal categories",
             "Eligible projected-angle steps"]
    bars = ax.barh(names, [43, counts[1], counts[2], counts[0]], color=GOLD)
    ax.bar_label(bars, padding=5, fontweight="bold")
    ax.set(xlim=(0, 48), xlabel="Episodes")
    ax.invert_yaxis()
    return fig


def reflection():
    receipt = record("motion/executable_verification")
    frame = table("motion/executable_outputs")
    motion = receipt["arm_reflection_motion"]
    classifier = receipt["arm_reflection_classifier_existing_delta"]
    fig, ax = canvas("Synthetic arm reflection preserves outcome calls",
                     f"Paired reflections · Real n={(frame.domain_route == 'real').sum()} · Sim n={(frame.domain_route == 'sim').sum()}")
    names = ["Domain route flips", "Outcome flips", "Motion profile flips"]
    ax.set(xlim=(-.55, 7.0), ylim=(-.52, 3.1))
    ax.axis("off")
    for y, label in zip((2.4, 1.65, .9), names, strict=True):
        ax.text(0, y, label, va="center", fontsize=14)
        ax.text(6.65, y, "0 / 91", ha="right", va="center", fontsize=17, color=GREEN, fontweight="bold")
        ax.axhline(y - .31, color=GRID, linewidth=1)
    ax.text(0, .25, f"Largest decision-score shift {classifier['decision_score']:.5f} (Sim)", fontsize=10.5)
    ax.text(0, -.10, f"Largest quality-score shift {motion['max_absolute_delta']['quality_score']:.1f} / 100", fontsize=10.5)
    return fig


def generate(directory="figures"):
    style()
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    items = []
    def add(slug, fig, source, message):
        name = f"{len(items) + 1:02d}_{slug}"
        fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.18)
        fig.savefig(output / f"{name}.svg", bbox_inches="tight", pad_inches=.18, metadata={"Date": None})
        plt.close(fig)
        items.append({"figure": name, "source": source, "message": message})

    add("architecture", architecture(), "src/frozen_launch.py; docs/METHODOLOGY.md",
        "The continuous gate weights the experts. The branch controls the prior adjustment and motion descriptor.")
    add("sampling_rate", domain_distribution("nominal_hz", "Nominal sample rate (Hz)", "Real and Sim differ in sampling cadence"),
        "results/inspection/episode_integrity.csv", "Acquisition cadence differs. The deployed gate uses physical trajectory features.")
    add("initial_elbow", domain_distribution("pose|initial_el_p", "Initial active-arm elbow position (rad)", "Initial arm pose differs across domains"),
        "results/inspection/episode_features.csv", "Initial elbow position reflects acquisition and the native arm chart.")
    add("classification", classification(), "results/method/performance.csv",
        "Centered improves pooled balanced accuracy on the archived development transfer protocol.")
    for domain in DOMAIN:
        slug = domain.lower()
        add(f"{slug}_block_transfer", block_transfer(domain), "results/method/performance.csv",
            "Each direction holds out the target block. Real uses ID halves as a sensitivity check.")
        add(f"{slug}_confusion", confusion_figure(domain),
            "results/classification/integrated_predictions.csv; results/method/performance.csv",
            "Confusion counts use one score per episode averaged over the two pairings.")
        add(f"{slug}_attribution", attribution(domain), "results/method/group_attribution.csv",
            "Held-out permutation stress estimates model dependence on feature groups.")
        add(f"{slug}_projection", projection(domain), "results/motion/cluster_projection.csv",
            "The PCA projection visualizes frozen descriptive motion profiles.")
        add(f"{slug}_feature_profiles", profiles(domain),
            "models/motion_reference.json; results/motion/episode_assignments.csv",
            "Within-domain standardized centroid values characterize the profile contrasts.")
        add(f"{slug}_representative_trajectories", trajectories(domain), "results/motion/representative_wrist_paths.csv",
            "Nominal wrist paths illustrate the representative arm motion in the sagittal plane.")
        add(f"{slug}_quality", quality(domain), "results/motion/episode_assignments.csv",
            "Within-domain quality scores overlap across recorded outcomes.")
    add("cluster_composition", composition(), "results/motion/episode_assignments.csv",
        "Each motion profile includes successes and failures.")
    add("rotation_inverse", rotation(), "results/rotation/paired_rotation_loss.csv",
        "Both conditional bootstrap intervals include zero. Improvement is inconsistent across directions.")
    add("rotation_observability", observability(), "results/rotation/validation.json",
        "Projected silhouettes and ordinal intervals provide limited coverage of the released object.")
    add("arm_reflection", reflection(), "results/motion/executable_verification.json; results/motion/executable_outputs.csv",
        "All categorical outputs shown were stable under synthetic reflection. Sim decision scores could shift.")

    with (output / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["figure", "source", "message"])
        writer.writeheader()
        writer.writerows(items)
    return pd.DataFrame(items)
