# ALICE-M1 controlled Real–Sim methodology comparison

`ALICE-M1-CROSS-DOMAIN-20261209-v1` · 2026-12-09 KST

**The observed development blocks support using E + VAR4 for Real and Centered Coordination-and-Response for Sim.** Centered had near-chance ranking in both Real holdouts. On Sim, Centered beat the legacy recipe with the features that were available. Exact Sim E + VAR4 performance is unidentifiable because the frozen VAR4 detector found zero valid release windows. The architecture conclusion is about these tasks, recordings and available inputs.

## Primary acquisition-block results

Each cell averages early→late and late→early equally. Both methods score the same held-out episodes. AUROC and AUPRC use the raw ranking score. BA is balanced accuracy. The original rule uses calibrated 0.5 for E + VAR4 and a training-prior-adjusted 0.5 for Centered.

| Domain | Method | AUROC | AUPRC | Original BA | Common adjusted BA | Scored / feature-valid | Feature failure |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real | E + VAR4 | **0.859** | 0.876 | **0.781** | **0.728** | 48 / 48 | 0% |
| Real | Centered | 0.512 | 0.581 | 0.500 | 0.500 | 48 / 48 | 0% |
| Sim | E + VAR4 recipe, E or prior | 0.357 | 0.354 | 0.438 | 0.396 | 43 / 15 | 65.1% |
| Sim | Centered | **0.837** | 0.813 | **0.726** | **0.726** | 43 / 43 | 0% |

Zero episodes were excluded in the main comparison. Sim legacy fallback supplied scores for 28 episodes. At the original cuts, the summed confusion counts in TN/FP/FN/TP order were Real E + VAR4 **17/4/9/18**, Real Centered **8/13/12/15**, Sim legacy **19/7/16/1**, and Sim Centered **22/4/8/9**. The corresponding common-adjusted legacy counts were **16/5/5/22** in Real and **17/9/16/1** in Sim. Centered's calls coincide for the two requested rules. See [all metrics and confusion counts](results/metrics.csv) and [per-episode scores](results/episode_predictions.csv).

| Paired contrast | AUROC difference (95% interval) | Common adjusted BA difference (95% interval) |
| --- | ---: | ---: |
| ΔReal, Centered − legacy | −0.347 [−0.581, −0.106] | −0.228 [−0.461, +0.011] |
| ΔSim, Centered − available legacy | +0.479 [+0.262, +0.687] | +0.330 [+0.168, +0.492] |
| Interaction, ΔSim − ΔReal | **+0.827 [+0.502, +1.142]** | **+0.557 [+0.267, +0.841]** |

The AUROC interaction is consistent with a reversal of the ranking of the two operational recipes. The intervals condition on the fitted models and two blocks per domain. They do not estimate variation across future blocks. The Real difference in common-adjusted BA is less precisely estimated than its AUROC difference. See [paired comparisons](results/paired_comparisons.csv) and [cell intervals](results/confidence_intervals.csv).

### Both held-out directions

| Domain | Train → test | Held out (success / failure) | Legacy AUROC | Centered AUROC | Legacy adjusted BA | Centered adjusted BA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Real | Late → early | 24 (9 / 15) | 0.830 | 0.496 | 0.622 | 0.500 |
| Real | Early → late | 24 (18 / 6) | 0.889 | 0.528 | 0.833 | 0.500 |
| Sim | Late → early | 25 (13 / 12) | 0.385 | 0.763 | 0.417 | 0.647 |
| Sim | Early → late | 18 (4 / 14) | 0.330 | 0.911 | 0.375 | 0.804 |

### Sim matched feature-availability analysis

Native legacy channels supply zero usable E or VAR4 measurements for Sim. The frozen right-to-left chart reflection recovers E for 5/25 early and 10/18 late cases. It recovers zero VAR4 windows. The outcome mix among the 15 E-available cases is 4 successes and 11 failures, versus 17 and 26 among all 43. On these same 15 episodes and using the same fitted models, mean block AUROC was **0.190 for legacy E and 1.000 for Centered**. Late→early AUROCs were 0.000 and 1.000 from just one positive and four negatives. Early→late AUROCs were 0.381 and 1.000 from three positives and seven negatives. The paired mean difference of +0.810 [0.571, 1.000] conditions on this selected subset. The perfect empirical ranking and limited interval reflect the very small samples. [Feature availability](results/feature_availability.csv) · [Subset results](results/metrics.csv)

## Secondary repeated stratified CV

The 20 archived folds per domain retain the original assignments and seeds. Their training and test sets mix acquisition blocks. Aggregate values are equal means of held-out fold metrics. Each episode contributes five times across repeats, so the fold results are descriptive.

| Domain | Metric | E + VAR4 recipe | Centered |
| --- | --- | ---: | ---: |
| Real | AUROC | 0.881 | 0.647 |
| Real | Original BA | 0.787 | 0.628 |
| Real | Common adjusted BA | 0.780 | 0.628 |
| Sim | AUROC | 0.530 | 0.792 |
| Sim | Original BA | 0.496 | 0.686 |
| Sim | Common adjusted BA | 0.495 | 0.686 |

The Real Centered AUROC was higher in mixed-block CV than in opposite-block transfer. Both evaluation protocols favor the same recipe within each domain. [Archived memberships](evidence/splits.csv) · [Refit membership and calibration](results/fits.csv)

## Interpretation

1. **Does Centered perform well on Real?** In the primary evaluation it ranked near chance, with AUROC 0.496 and 0.528 and prior-adjusted BA 0.500 in both directions. All 48 Real episodes produced all required input features. Mixed-block CV showed some ranking ability at AUROC 0.647.
2. **Does Centered outperform the Real E + VAR4 expert?** E + VAR4 ranked better in each held-out direction, by 0.333 and 0.361 AUROC. It also had higher original and common-adjusted balanced accuracy.
3. **Is E + VAR4 less effective on Sim?** The executable legacy recipe with available features and its training-prior fallback was less effective under matched evaluation. Centered also outperformed E-only scoring on the E-available subset. The full two-component comparison remains unidentified in Sim since no VAR4 release center passed the frozen detector.
4. **Does this support domain-specific representations?** Yes for the observed task-and-sensor settings. Different winners in both protocols, opposite signs for the paired block contrasts, and the conditional interaction support the domain-conditioned expert choice. Domain tags bundle differences in the task label, objects, hardware, active arm, sampling and feature availability. A domain effect independent of these differences remains unidentified.
5. **What explains the difference?** Calibration and prior adjustment move operating-point metrics. They cannot explain the raw ranking gap. For Centered, the unadjusted 0.5 threshold gave Real BA 0.422 and 0.583 in the two directions and Sim BA 0.538 and 0.768. Applying the prior correction improved both Sim directions and left mean Real BA about 0.500. Real Centered features were fully available, but any discrimination visible in CV weakened under block transfer. In the bounded Real attribution, permuting coordination lowered AUROC by a mean 0.111 and 0.042 and permuting response lowered it by 0.040 and 0.024. Shape permutation improved AUROC by 0.051 and 0.034. This describes the two fitted models' behavior and does not establish causal feature effects. In Sim, legacy preprocessing compatibility leaves no usable VAR4 windows, and the E-available subset still favors Centered. [Threshold diagnostics](results/threshold_diagnostics.csv) · [Real Centered attribution](results/real_centered_group_attribution.csv)

## Presentation conclusion

> On the 91 development episodes, the ranking reversed by domain. In opposite-block evaluation, E + VAR4 led on Real (AUROC 0.859 vs 0.512), and Centered led on Sim (0.837 vs 0.357 for the available legacy pipeline). This supports the frozen domain-conditioned expert choice for the observed tasks. The Sim legacy comparison had no valid VAR4 windows, and prospective performance remains unmeasured.

The next independent test should fix both recipes and collect new acquisition blocks with matched objects, both arms and synchronized hand, release and object-pose evidence. That would help distinguish representation effects from domain-associated feature availability and task differences.

## Figures and evidence

| Figure | PNG (300 DPI) | SVG |
| --- | --- | --- |
| 2×2 AUROC | [PNG](figures/01_auroc_heatmap.png) | [SVG](figures/01_auroc_heatmap.svg) |
| AUROC and adjusted balanced accuracy | [PNG](figures/02_grouped_performance.png) | [SVG](figures/02_grouped_performance.svg) |
| Both acquisition-block directions | [PNG](figures/03_acquisition_block_directions.png) | [SVG](figures/03_acquisition_block_directions.svg) |

[Methodology and assumptions](METHODOLOGY.md) · [Run and parity validation](results/validation.json) · [Executed notebook](04_Cross_Domain_Comparison.ipynb)
