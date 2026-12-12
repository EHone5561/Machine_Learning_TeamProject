# Coordination10 (current)

### Sim: Coordination10 — 10개 관절 협응 특징
활동 팔을 원래 Centered와 동일하게 선택하고, 오른팔이면 부호 반사 $S$를 적용한다. 실제 timestamp를 사용해 $t_k=kT/63$에서 관절 위치를 선형 보간한 후 $q'_k=q(t_k)-q(0)$, $d_k=q'_{k+1}-q'_k$를 계산한다. $D\in\mathbb R^{63\times7}$, $X=D-\mathbf1\bar d^\top$, $G=X^\top X$.
$$R_{ij}=\frac{G_{ij}}{\max(\sqrt{G_{ii}G_{jj}},10^{-15})}.$$
21개 관절 쌍 중 학습 데이터에서 ANOVA F-statistic 상위 10개를 선택한다(각 평가 fold에서 독립 선택). $F_j=\mathrm{MS}_{between,j}/\mathrm{MS}_{within,j}$는 성공/실패 간 평균 차이를 군 내 분산과 비교한다. 최종 배포 체크포인트는 전체 Sim 43개에서 다시 선택/적합한 10개 쌍, L2 logistic regression $C=0.1$이다. SVD, Path, Shape, Response는 **Sim 성공·실패 전문가의 입력에서 제외**한다. 단, gate·군집·품질 계산은 기존 별도 특성을 사용한다.
$$z_j=(R_j-\mu_j)/s_j,\qquad\ell=b+\sum_{j=1}^{10}\beta_j z_j,\qquad p_C=\sigma(\ell),\quad s_C=\sigma(\ell-\operatorname{logit}(17/43)).$$
각 $\beta_jz_j$는 해당 episode에서 성공 방향/실패 방향으로 더해지는 logit 기여도다. 계수나 기여도는 인과관계가 아니다. 상관계수는 64점 표현에서 관절 증분의 선형 관계이지 물체 회전각이 아니다.
$g=P(\mathrm{Sim})$, $r$은 보정된 Real 또는 pooled fallback, $o$는 기존 Sim head, $B=(1-g)r+g(0.25+0.5o)$. $g<0.5$에서는 $B$를 사용하고, $g\geq0.5$에서는 $p=B+0.5g(p_C-o)$, decision $s=B+0.5g(s_C-o)$. $s\geq0.5$이면 success. $s$는 calibrated probability가 아니다.

Old METHODOLOGY.md describes the historical 91-feature expert. The gate, Real expert and quality equations remain unchanged. In v3 only the Sim motion reference was updated to three features; see CLUSTER3.md.
