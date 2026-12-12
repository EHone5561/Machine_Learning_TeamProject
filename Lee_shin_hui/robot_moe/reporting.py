
"""Tables and plots shared by the notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .models import TITLES

METHOD_NAMES = {"compact": "Compact baseline", "coordination": "Coordination Soft-MoE",
                "adaptive": "Inner-CV selection"}
PROTOCOL_NAMES = {"holdout": "Fixed holdout", "repeated": "Repeated stratified CV",
                  "ordered": "File-order blocks"}
METHOD_COLORS = {"compact": "#758293", "coordination": "#176654", "adaptive": "#b05d3f"}


def preview_predictions(run, limit=12):
    labels = {"fail": "실패", "success": "성공"}
    rows = run.predictions.head(limit).copy()
    preview = pd.DataFrame({
        "파일": rows["file"],
        "예측": rows["prediction"].map(labels).where(rows["status"].eq("ok"), "처리 실패"),
        "정답": rows["actual"].map(labels).fillna("—"),
        "성공 점수": rows["success_score"].round(3),
    })
    if "inferred_environment" in rows:
        preview["추정 환경"] = rows["inferred_environment"].map({"real": "실제", "sim": "시뮬레이션"})
    if "quality_score_0_100" in rows:
        preview["품질"] = rows["quality_score_0_100"].round(1)
    return preview


def weight_table(packet):
    return pd.DataFrame(
        [{"환경": domain, "전문가": TITLES[name], "비중": f"{weight:.0%}",
          "내부 기준": f"{expert['threshold']:.2f}"}
         for domain, expert in packet["classifier"]["experts"].items()
         for name, weight in expert["weights"].items()]
    )


def metrics_table(metrics):
    table = metrics.loc[:, ["protocol", "model", "scope", "episodes", "repetitions", "accuracy",
                            "balanced_accuracy", "auc"]].copy()
    table["protocol"] = table["protocol"].map(
        {"holdout": "고정 분할", "repeated": "반복 층화", "ordered": "수집 순서 구간"}
    )
    table["model"] = table["model"].map(
        {"compact": "기존 Compact", "coordination": "기본 Coordination", "adaptive": "내부 선택"}
    )
    table["scope"] = table["scope"].map({"all": "전체", "real": "실제", "sim": "시뮬레이션"})
    for col in ("accuracy", "balanced_accuracy"):
        table[col] = table[col].map(lambda value: f"{value:.1%}")
    table["auc"] = table["auc"].round(3)
    return table.rename(columns={"protocol": "검증", "model": "방법", "scope": "환경", "episodes": "에피소드",
                                 "repetitions": "반복", "accuracy": "정확도",
                                 "balanced_accuracy": "균형 정확도", "auc": "AUROC"})


def comparison_plot(metrics):
    total = metrics.loc[metrics["scope"].eq("all")]
    protocols = [name for name in PROTOCOL_NAMES if name in set(total["protocol"])]
    methods = [name for name in METHOD_NAMES if name in set(total["model"])]
    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    x = np.arange(len(protocols))
    width = .69 / len(methods)
    for offset, method in enumerate(methods):
        scores = total[total["model"].eq(method)].set_index("protocol")["accuracy"].reindex(protocols)
        bars = ax.bar(x + width*(offset-(len(methods)-1)/2), 100*scores, width,
                      label=METHOD_NAMES[method], color=METHOD_COLORS[method])
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in scores], fontsize=9, padding=4)
    ax.set(xticks=x, xticklabels=[PROTOCOL_NAMES[p] for p in protocols], ylim=(0, 100),
           ylabel="Accuracy (%)", title="Outcome accuracy by evaluation protocol")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -0.12), ncols=len(methods), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(alpha=.19)
    ax.set_axisbelow(True)
    return fig


def holdout_plot(predictions):
    data = predictions[predictions["protocol"].eq("holdout")]
    methods = [name for name in ("compact", "coordination") if name in set(data["model"])]
    fig, axes = plt.subplots(1, len(methods), figsize=(7.5, 3.3), layout="constrained", squeeze=False)
    max_count = max(confusion_matrix(data.loc[data["model"].eq(m), "y"],
                                    data.loc[data["model"].eq(m), "predicted"], labels=[0, 1]).max()
                    for m in methods)
    for method, ax in zip(methods, axes.ravel()):
        rows = data[data["model"].eq(method)]
        matrix = confusion_matrix(rows["y"], rows["predicted"], labels=[0, 1])
        ax.imshow(matrix, cmap="Greens", vmin=0, vmax=max_count)
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, str(value), ha="center", va="center", fontsize=16,
                    color="white" if value > max_count*.6 else "#13251e")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Fail", "Success"], yticklabels=["Fail", "Success"],
               xlabel="Predicted", ylabel="Actual", title=METHOD_NAMES[method])
    return fig


def correlation_selection_table(selected):
    subset = selected[(selected["protocol"] == "repeated") & (selected["model"] == "coordination")
                      & (selected["expert"] == "coord10")]
    pairs = subset["coordination_pairs"].dropna().str.split(" | ", regex=False).explode()
    return pairs.loc[pairs.ne("")].value_counts().head(10).rename("선택된 폴드 수").rename_axis("관절 쌍").reset_index()


def save_figures(output):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(output / "metrics.csv")
    predictions = pd.read_csv(output / "evaluation_predictions.csv")
    for name, figure in (("accuracy_comparison", comparison_plot(metrics)),
                         ("holdout_confusion", holdout_plot(predictions))):
        figure.savefig(figures / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(figure)