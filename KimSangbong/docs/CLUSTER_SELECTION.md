# Cluster selection

Candidate models were ranked before opening the post-fit outcome, block, object and video tables. Require the smallest group to contain at least five episodes and 10% of the domain, nearest-centroid training fidelity of at least 90%, and a median adjusted Rand index (ARI) of at least 0.65 over at least 54 valid runs out of 60 random 80% subsamples. Among models within 0.03 silhouette of the best eligible model, choose the smaller (k), then higher stability, silhouette and lower Davies–Bouldin index. Calinski–Harabasz, low-tail stability, centroid drift, occupancy and physical profiles serve as companion diagnostics. This is a descriptive, development-data selection rule.

| Scope | Selected fit | Sizes | Silhouette | Davies–Bouldin | Calinski–Harabasz | Subsample ARI median / 10th percentile | Median centroid drift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Real | Core features, diagonal GMM | 18 / 30 | 0.328 | 1.101 | 28.697 | 0.836 / 0.378 | 0.134 |
| Sim | Core features, K-means | 18 / 25 | 0.284 | 1.244 | 18.074 | 1.000 / 0.490 | 0.000 |
| Pooled | Common features, diagonal GMM | 74 / 17 | 0.331 | 1.698 | 20.215 | 0.762 / 0.643 | 0.211 |

Each replicate refits scaling, any VAR transition and the selected clustering method using its subsample. Nearest-center assignment of all episodes is compared to the descriptive partition with permutation-invariant ARI. For centroid drift, match cluster IDs to the reference by maximum in-subsample overlap, then measure movement of assigned membership centroids in the reference feature chart. For the omitted-only ARI, retain comparisons with more than one reference cluster. The selected Real and Sim centroid rules recover the descriptive partition for 48/48 and 43/43. The pooled rule reproduces 86/91.

Real core K-means (k=3) had silhouette 0.286, ARI 0.721 and sizes 16/24/8. Its eight-case group is a plausible higher-efficiency and higher-opening-travel subdivision. All eight have supplied success labels and six are in the later ID half. It falls 0.042 below the selected silhouette, outside the selection tolerance. (k=4) raises median ARI to 0.819 while reducing silhouette to 0.280. The added VAR4 family contributes measurable signed release information but lowers the best eligible silhouette to 0.276.

Sim core K-means (k=3) improves silhouette to 0.325 with a four-case group. Ward with digit asymmetry reaches silhouette 0.596 by isolating just two episodes. Neither clears the small-group rule. The two-group core K-means has a median ARI of 1.000 with a meaningful lower tail. Under the bounded candidates there is support for two profiles per domain and no retained third profile within a domain.

The pooled split mixes Real and Sim (36 Real / 38 Sim in P1 and 12 Real / 5 Sim in P2, domain ARI 0.002). P1 has lower normalized endpoint directness and roughness, P2 has higher values. Both combine multiple domain-specific strategies. The final output uses independent profiles because they retain Real closed-window transport and opening motion plus Sim coordination and tracking. Pooled assignments also transfer poorly from later to earlier blocks. The independent labels give four domain-conditioned profiles overall, and every profile contains both outcomes.

[All candidate metrics](results/cluster_candidates.csv) · [Resamples](results/cluster_subsamples.csv) · [Real three-group sensitivity](results/real_k3_sensitivity.csv) · [Selection figure](figures/07_cluster_selection_stability.svg)
