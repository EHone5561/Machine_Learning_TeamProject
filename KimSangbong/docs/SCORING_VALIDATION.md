# Scoring validation

## Outcomes and acquisition transfer

The released Real scores have mean 32.82, SD 4.49, and range 22.79–42.38. Sim scores have mean 21.64, SD 3.06, and range 15.30–28.07. There is no min–max remapping to the observed sample. In shuffled or future batches the formula and scale stay fixed. The Real score's medians are 34.99 for success and 29.99 for failure. Sim medians are 22.32 and 20.28. Scores vary inside each cluster and overlap by outcome. R1/R2 medians are 29.29 and 34.25, and S1/S2 medians are 18.64 and 23.26.

| Candidate | Real early / late AUROC | Sim early / late AUROC |
| --- | --- | --- |
| A · Decision score | 0.830 / 0.889 | 0.769 / 0.911 |
| B · Equal physical weights | 0.356 / 0.704 | 0.596 / 0.375 |
| C · Weighted physical candidate | 0.533 / 0.806 | 0.635 / 0.375 |
| D · Cluster-informed candidate | 0.674 / 0.694 | 0.628 / 0.357 |
| E · Hybrid | 0.830 / 0.907 | 0.737 / 0.911 |
| **Released physical component** | **0.741 / 0.852** | **0.596 / 0.607** |

For the table, compare source-trained quantiles and cluster-specific references across blocks and use the archived pair-averaged out-of-fold classifier score for A and E. The two released formulas have no fitted normalizer. The aggregate development AUROCs are 0.827 [0.711, 0.926] Real and 0.606 [0.423, 0.785] Sim. Brackets are conditional percentile intervals from 1,000 stratified bootstrap draws over episodes. Validation uses the original 91 recordings and preserves selection, block and labeling limitations. The binary outcome association cannot calibrate a continuous physical scale.

## Blinded and representative observations

- **Real.** One masked model-assisted reviewer graded eight chronological frames from the estimated closed transport window in 12 clips, sampled as three clips per telemetry-score quartile. The reviewer saw randomized IDs and withheld outcome, cluster and quality values until the ratings were saved. Levels were 1 for a clear substantial detour or reversal, 2 for a curved path with a distinct correction, and 3 for a largely continuous single approach. The eight frames ended by the earlier logged opening or prior video release lower bound. Grades used levels 2 and 3 only, with Spearman rho 0.318 and concordance 24/35 (0.686) among orderable pairs. This is a small, single-reviewer, projected-image check. Estimated clocks and the grade's restricted range can wash out differences. The 48 prior terminal-posture annotations independently agree with supplied outcomes and measure a different endpoint. [Masked ratings](real_blind_ratings.csv) · [Reveal and frames](results/real_blind_video_join.csv)
- **Sim.** Existing blinded projected rotation interval ranks allow 30 earlier and six later orderable pairs. Higher agreement corresponds to lower visible rotation for 10/30 and 5/6 pairs. Within object the counts are 6/19 and 5/6. For eight earlier quantitative angles Spearman rho is +0.429 with angle. One later angle could be used, with no rank statistic. A directional relationship to 3D release stability remains unsupported. Video cannot independently measure correspondence to logged commands. [Video rank table](results/scoring_video_rank.csv)
- **Extrema.** Real episode 3 scores 22.79 and ends sideways. Real 26 scores 42.38 and stays standing. Sim episode 40 scores 15.30 with visible reversal and face changes. Sim episode 55 scores 28.07 and still carries a failure label. Its cube leaves the view after a possible projected rail overlap. These cases illustrate the limits of comparing joint response to object outcomes. [Trajectory examples](figures/09_quality_examples.svg) · [Within-profile scores](figures/08_quality_distributions.svg)

## Perturbation and compatibility

| Perturbation | Real median change / rank rho | Sim median change / rank rho |
| --- | --- | --- |
| Independent 0.001 rad observed-position noise | 1.069 / 0.995 | 0.031 / 0.999 |
| Shift arm command by one native row | 0.000 / 1.000 | 1.548 / 0.884 |
| Resample to 8 Hz | 1.981 / 0.990 | 0.745 / 0.979 |
| Increase observed movement amplitude 10% | 0.000 / 1.000 | 1.288 / 1.000 |

The Sim one-row delay changed a score by as much as 4.382 points. Disabling observed motion produced no Real scores and Sim values of 0 with moving commands. The domain-specific perturbation response matches each equation. Reuse of the existing canonical chart made the new outputs identical under the synthetic reflection. Second-schema conversion gave a maximum quality delta of $2.03\times10^{-13}$ points. Score stability under actual right-arm Real acquisition and simulator timestamp changes remains open.

[Score rows](results/scoring_candidates.csv) · [Outcome statistics](results/scoring_outcomes.csv) · [Stress tests](results/score_perturbation_summary.csv) · [Packaged parity](results/executable_verification.json)
