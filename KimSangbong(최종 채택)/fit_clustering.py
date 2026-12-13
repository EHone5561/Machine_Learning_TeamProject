"""Fit the shared 2D reference from saved development descriptors; no outcome labels used."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent

def fit(df):
    cols = ["coordination", "roughness"]
    X = np.empty((len(df), 2))
    scalers = {}
    assert set(df.domain) == {"real", "sim"}
    assert df[cols].notna().all().all()
    for d in ("real", "sim"):
        mask = df.domain.eq(d)
        scalers[d] = StandardScaler().fit(df.loc[mask, cols])
        X[mask] = scalers[d].transform(df.loc[mask, cols])
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=3, n_init=50, random_state=20261212).fit(X)
    order = np.argsort(model.cluster_centers_[:, 1])
    labels = np.argsort(order)[model.labels_]
    centers = model.cluster_centers_[order]
    distances = np.linalg.norm(X - centers[labels], axis=1)
    cutoff = [float(np.quantile(distances[labels == i], .95)) for i in range(3)]
    ref = {d: dict(method="shared_kmeans_domain_standardized", columns=cols, weight=[1., 1.],
                   mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), ids=["C1", "C2", "C3"],
                   labels=["Distributed smooth motion", "Coordinated smooth motion", "Irregular motion"],
                   centroids=centers.tolist(), distance95=cutoff, var_transition=None)
           for d, sc in scalers.items()}
    return ref, labels + 1

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT/"results/clustering/assignments.csv")
    p.add_argument("--output", type=Path, default=ROOT/"results/runs/motion_reference_candidate.json")
    args = p.parse_args()
    df = pd.read_csv(args.input)
    ref, labels = fit(df)
    if "cluster" in df:
        print("Reference assignment agreement:", np.mean(labels == df.cluster.to_numpy()))
    if args.output.resolve().is_relative_to(ROOT/"models"):
        p.error("Do not overwrite frozen deployment models.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ref, indent=2) + "\n")
