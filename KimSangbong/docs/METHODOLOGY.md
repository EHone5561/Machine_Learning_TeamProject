# ALICE-M1-Centered-Motion mathematical methodology

The release combines the frozen Guarded mixture, the Centered Sim score and the fixed domain-specific motion references. The staged notebook run calls the same scoring functions and checks the serialized resources by SHA-256 before loading them.

## Named-channel normalization

Each episode consists of ordered finite samples $(t_i,Q_i,U_i,H_i,V_i)$ with bilateral observed and commanded arm positions $Q_i,U_i\in\mathbb R^{2\times7}$ and four flexor channels on each arm $H_i,V_i\in\mathbb R^{2\times4}$. Require at least 12 rows and strictly increasing timestamps. Subtract the first timestamp. The parser recognizes the original and second-dataset channel names and requires exactly one signal per required channel. File paths, episode IDs, task IDs and supplied outcomes are excluded from prediction. [Frozen parser](../src/mixed_demo/telemetry.py)

## Physical gate and charts

The gate uses active-arm trajectory geometry and command response on the common 8 Hz representation. Higher-rate traces are filtered by a fourth-order forward–backward Butterworth filter before downsampling. When the common grid has fewer than 12 rows, use native samples. The gate arm maximizes cumulative observed joint-path length on the common grid. The Centered Sim branch instead maximizes the native $L_2$ norm of the jointwise 95th-to-5th percentile range. The signed right-arm chart uses $S=\operatorname{diag}(1,-1,-1,1,-1,1,-1)$ for both arm position and command. [Gate and chart](../src/guarded_chart.py) · [Centered features](../src/telemetry.py)

The gate and the original expert heads use frozen standardized logistic scores. The calibration map has the form $C(p)=\sigma(a\,\operatorname{logit}(\operatorname{clip}(p,.002,.998))+b)$. Write $g$ for calibrated Sim gate probability. The route switches to Centered Sim at $g\ge 0.5$. The mixture uses $g$ continuously. [Mixture and calibration](../src/mixed_demo/models.py)

## Guarded Real expert and fallback

On the 30 Hz legacy arm chart, the left flexor mean above 0.8 defines the first and last closed indices. The legacy efficiency feature uses endpoint displacement over the cumulative joint path between those indices. VAR4 uses the signed projection of standardized 14-joint VAR(2) innovations onto the observed left-arm motion direction, averaged over successive lengths 5, 5, 5 and 4 near the qualifying flexor reopening. The checkpoint averages the available legacy component probabilities before calibration. If neither legacy component is available, the mixture uses the calibrated pooled static fallback.

The deployed recovery is attempted when $g<0.5$, the native component count is zero and the right arm has the larger observed path. Exchange the arms, apply the signed chart and recompute the legacy features once. Use the retry only when both legacy components pass. A native single component is used directly. [Legacy tape](../src/mixed_demo/telemetry.py) · [VAR4](../src/mixed_demo/dynamics.py) · [Recovery](../src/guarded_chart.py)

## Centered Sim expert and source-prior adjustment

The Centered branch uses 91 saved path, shape, coordination and response features from a 64-point progress grid. For saved feature means $\mu$, scales $s$, coefficients $\beta$ and intercept $b$,

$$
\ell=b+\sum_j\beta_j(x_j-\mu_j)/s_j,\qquad
p_C=\sigma(\ell),\qquad s_C=\sigma(\ell-\operatorname{logit}(\pi_{\mathrm{src}})).
$$

The deployed source prior is $17/43$. The archived block fits use their own training priors. No target labels or target class proportions enter the score. Let $r$ be the guarded Real mixture component and $o$ the calibrated original Sim head. The Guarded baseline is $B=(1-g)r+g(.25+.5o)$.

| Route | Source-mixture field | Decision score |
| --- | --- | --- |
| $g<0.5$ | $B$ | $B$ |
| $g\ge0.5$ | $B+.5g(p_C-o)$ | $B+.5g(s_C-o)$ |

A decision score at least 0.5 yields success. `p_success_real_expert` can expose a legacy prior when the mixture uses the fallback. The decision score is distinct from the deployment probability field and the motion quality score. [Centered implementation](../src/centered_runtime.py) · [Centered checkpoint](../models/centered_sim.json)

## Motion profile and quality

For the inferred domain, derive episode-local descriptors from the active arm in its signed chart. Apply the frozen feature means, scales and weights to obtain $z_j=w_j(x_j-\mu_j)/s_j$. The nearest centroid under Euclidean distance gives the profile. If the closest distance exceeds the saved profile's 95th-percentile reference distance, flag `outside_reference`. Otherwise flag `near_boundary` when $(d_2-d_1)/\max(d_2,10^{-8})<0.10$. Incomplete descriptor vectors leave the cluster fields blank with `missing_feature`.

For the **Real** route, the closed-window path-efficiency score is

$$
Q_{\mathrm{Real}}=100\,\frac{\|q_b-q_a\|_2}{\sum_{i=a}^{b-1}\|q_{i+1}-q_i\|_2}.
$$

For the **Sim** route, let $D,C$ be the observed and commanded increment matrices on the 64-point progress grid. The agreement score is

$$
Q_{\mathrm{Sim}}=100\left(1-\frac{\|D-C\|_F}{\|D\|_F+\|C\|_F}\right).
$$

Both scores are clipped to 0–100. A degenerate denominator yields a blank score with `insufficient_motion`. A higher Real value indicates a more direct joint path within the estimated closed interval. A higher Sim value indicates stronger agreement between logged command and observation increments. These measures have different units of interpretation. Neither directly observes released-object rotation, actual contact or task quality. [Motion implementation](../src/motion.py) · [Frozen motion reference](../models/motion_reference.json)

## Evaluation scope

The main archived evaluation holds out acquisition blocks and averages each episode's scores over the two historical Real–Sim pairings before thresholding. Real uses ID halves as a transfer sensitivity. The full-fit executable replay on 91 original inputs is a regression check on development recordings. Arm reflection and schema conversion are synthetic compatibility checks. Clustering and quality comparisons are descriptive unless a named held-out analysis is explicitly identified. All plots and tables reuse the archived studies. The package performs no model fitting in the notebook workflows. [Evidence index](EVIDENCE.md)
