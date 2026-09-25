| family | ‖Δc‖_F | measured W2 | Theorem 1 B | ‖m‖ | b | Q̂(A_τ) (95% CP lower) | Theorem 1 + Theorem 2 | Theorem 1 + Corollary 1 |
|---|---|---|---|---|---|---|---|---|
| brightness | 11.8 | 0.00380 | 0.00391 | 0.00376 | 0.000677 | 95.8% (95.0%) | 88.3% | 91.3% |
| brightness | 32.8 | 0.0105 | 0.0114 | 0.0104 | 0.00241 | 95.7% (94.9%) | 83.1% | 89.7% |
| brightness | 91.4 | 0.0298 | 0.0367 | 0.0294 | 0.0113 | 95.6% (94.7%) | 67.9% | 83.2% |
| brightness | 254 | 0.114 | 0.184 | 0.110 | 0.0884 | 93.6% (92.6%) | vacuous | 37.8% |
| contrast | 11.8 | 0.00576 | 0.00584 | 0.00573 | 0.000718 | 95.9% (95.2%) | 86.9% | 91.3% |
| contrast | 32.8 | 0.0161 | 0.0167 | 0.0160 | 0.00240 | 95.8% (95.0%) | 79.7% | 89.5% |
| contrast | 91.3 | 0.0460 | 0.0511 | 0.0460 | 0.00998 | 95.5% (94.6%) | 59.9% | 83.9% |
| contrast | 253 | 0.147 | 0.195 | 0.149 | 0.0626 | 95.0% (94.2%) | vacuous | 52.6% |
| gaussian_blur | 11.8 | 0.00318 | 0.00326 | 0.00314 | 0.000569 | 95.9% (95.1%) | 88.8% | 91.5% |
| gaussian_blur | 32.8 | 0.00916 | 0.00998 | 0.00906 | 0.00220 | 95.9% (95.2%) | 84.0% | 89.6% |
| gaussian_blur | 91.2 | 0.0277 | 0.0397 | 0.0276 | 0.0159 | 95.9% (95.2%) | 66.1% | 80.0% |
| gaussian_blur | 254 | 0.0909 | 0.314 | 0.0919 | 0.233 | 95.1% (94.2%) | vacuous | vacuous |
| noise | 11.8 | 0.00275 | 0.00287 | 0.00271 | 0.000561 | 95.9% (95.1%) | 89.1% | 91.6% |
| noise | 32.8 | 0.00763 | 0.00878 | 0.00749 | 0.00241 | 95.9% (95.1%) | 84.8% | 89.5% |
| noise | 91.3 | 0.0215 | 0.0383 | 0.0210 | 0.0207 | 95.7% (94.8%) | 66.9% | 77.4% |
| noise | 253 | 0.0654 | 0.524 | 0.0650 | 0.470 | 94.9% (94.1%) | vacuous | vacuous |
| saturation | 11.8 | 0.00354 | 0.00356 | 0.00352 | 0.000377 | 95.9% (95.2%) | 88.5% | 91.8% |
| saturation | 32.8 | 0.0103 | 0.0104 | 0.0102 | 0.00121 | 96.0% (95.2%) | 83.7% | 90.6% |
| saturation | 91.3 | 0.0329 | 0.0348 | 0.0327 | 0.00514 | 95.8% (94.9%) | 69.0% | 86.9% |
| saturation | 254 | 0.124 | 0.174 | 0.124 | 0.0611 | 93.4% (92.4%) | 2.2% | 50.0% |
| zoom | 11.8 | 0.00727 | 0.00735 | 0.00724 | 0.000764 | 95.9% (95.1%) | 85.7% | 91.3% |
| zoom | 32.8 | 0.0207 | 0.0213 | 0.0206 | 0.00255 | 95.8% (94.9%) | 76.9% | 89.3% |
| zoom | 91.3 | 0.0615 | 0.0671 | 0.0617 | 0.0108 | 94.9% (94.1%) | 51.3% | 82.1% |
| zoom | 253 | 0.202 | 0.267 | 0.206 | 0.0798 | 89.9% (88.8%) | vacuous | 32.0% |

Clean region A_τ at coverage 0.95. Q̂(A_τ) is the Monte Carlo share of perturbed executed chunks in A_τ, with its one-sided 95% Clopper-Pearson lower bound. Theorem 1 + Theorem 2 reads Theorem 2 at Theorem 1's bound B with the context change known. Theorem 1 + Corollary 1 reads Corollary 1 at Theorem 1's predicted translation m (the mean first-order displacement) and residual budget b (its spread about m plus the nonlinear term T3). Both are plug-in values: B, m and b are Monte Carlo estimates (T1, m and the spread on 128 draws, T3 on 16, its curvature constants M along the realized segment: a posteriori, the best case) and Theorem 2 is read on the clean sample's margins; no confidence band. 'vacuous' marks a certificate of 0, 'diverged' an envelope that diverged (certificate 0), 'not computed' a point not yet run.
