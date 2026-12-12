## 7. 동작 유형 군집화 — Real 및 Sim
**목적:** 성공/실패와 독립적인 운동 프로파일의 발견. 학습에는 결과 라벨을 사용하지 않는다. Real은 기존 3-feature diagonal GMM, Sim은 3-feature K-means ($K=2$)이다. 배포 시 두 환경 모두 표준화 후 동결 중심에 할당한다.

**왜 GMM과 K-means인가?** 원래 핵심 특징에서 $K=2$를 고정한 비교: Real K-means silhouette/median ARI 0.308/0.688, Ward 0.324/0.425, diagonal GMM **0.328/0.836**; Sim 6-feature K-means 0.284/**1.000**, Ward 0.263/0.508, diagonal GMM 0.357/0.596. 최소 군집 크기 5 이상 및 10%, centroid fidelity ≥0.90, 60회 80% subsample median ARI ≥0.65, 54회 이상 유효를 요구했다. GMM은 군집마다 평균과 대각 공분산을 학습하고 K-means는 중심 거리 제곱합을 최소화한다. Real의 실제 분포가 Gaussian임을 입증한 것은 아니다. Sim 축소 비교는 기존 K-means 및 K=2를 고정했다(3-feature 공간에서 GMM과의 재선정은 하지 않음).

**Real:** transport $E$, 전체 진행률 grid에서 $R=\sum_k\|d_{k+1}-d_k\|_2/L$, release travel $L_c=\sum_{t=c-9}^{c+8}\|q_{t+1}-q_t\|_2$. GMM에서 발견한 R1/R2(18/30)는 직행성 및 release 이동량 차이로 해석한다.

**Sim:** $D\in\mathbb R^{63\times7}$, $X=D-\mathbf 1\bar d^\top=U\Sigma V^\top$. 첫 모드의 설명 변동량 비율 $\rho_1=\sigma_1^2/\sum_{i=1}^7\sigma_i^2$, 전체 이동량 $L=\sum_k\|d_k\|_2$, 명령 일치도 $A=1-\|D-C\|_F/(\|D\|_F+\|C\|_F)$. 높은 $\rho_1$은 지배적인 관절 운동 패턴을 의미하며 성공 자체를 뜻하지 않는다. $x=(\rho_1,L,A)^\top$을 표준화하고 동일 가중치로 K-means에 입력한다.

| Sim 특징 수 | Silhouette | Median subsample ARI | Late→Early | Early→Late |
|---:|---:|---:|---:|---:|
| 6 (기존) | .284 | 1.000 | 100% | 38.9% |
| **3 (최종)** | .362 | .734 | 88% | 100% |
| 2 | .343 | .312 | 100% | 33.3% |

3개는 최소 크기/중앙값 안정성 기준을 충족하고 양방향 블록 기준 군집 재현의 균형이 좋다. 다만 부분표본 안정성은 감소했으며, 다른 특징 공간의 silhouette 직접 비교 및 전체 개발 cohort 기준 할당 일치율은 독립 검증이 아니다. Real은 한 방향 블록 재현성이 40% 미만인 한계가 남는다. Sim S1/S2(23/20)는 각각 경로 길이, 협응 집중도, 명령 일치도가 낮은/높은 프로파일이다. 네 군집 모두 실제 성공·실패를 포함한다.

Historical six-feature results remain in results/motion. Current results in results/cluster3.
