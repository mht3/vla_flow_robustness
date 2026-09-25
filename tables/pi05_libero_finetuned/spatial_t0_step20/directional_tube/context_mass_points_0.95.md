| family | ‖Δc‖_F | measured W2 | Theorem 1 B | ‖m‖ | b | Q̂(A_τ) (95% CP lower) | Theorem 1 + Theorem 2 | Theorem 1 + Corollary 1 |
|---|---|---|---|---|---|---|---|---|
| brightness | 11.8 | 0.00380 | 0.00391 | 0.00376 | 0.000678 | 95.8% (95.0%) | 88.3% | 91.3% |
| brightness | 32.8 | 0.0105 | 0.0114 | 0.0104 | 0.00242 | 95.7% (94.9%) | 83.1% | 89.7% |
| brightness | 91.4 | 0.0298 | 0.0368 | 0.0294 | 0.0114 | 95.6% (94.7%) | 67.8% | 83.2% |
| brightness | 254 | 0.114 | 0.187 | 0.110 | 0.0913 | 93.6% (92.6%) | vacuous | 36.4% |
| contrast | 11.8 | 0.00576 | 0.00584 | 0.00573 | 0.000719 | 95.9% (95.2%) | 86.9% | 91.3% |
| contrast | 32.8 | 0.0161 | 0.0167 | 0.0160 | 0.00241 | 95.8% (95.0%) | 79.7% | 89.5% |
| contrast | 91.3 | 0.0460 | 0.0512 | 0.0460 | 0.0101 | 95.5% (94.6%) | 59.8% | 83.8% |
| contrast | 253 | 0.147 | 0.197 | 0.149 | 0.0650 | 95.0% (94.2%) | vacuous | 51.4% |
| gaussian_blur | 11.8 | 0.00318 | 0.00326 | 0.00314 | 0.000570 | 95.9% (95.1%) | 88.8% | 91.5% |
| gaussian_blur | 32.8 | 0.00916 | 0.00999 | 0.00906 | 0.00221 | 95.9% (95.2%) | 84.0% | 89.6% |
| gaussian_blur | 91.2 | 0.0277 | 0.0399 | 0.0276 | 0.0160 | 95.9% (95.2%) | 66.1% | 79.9% |
| gaussian_blur | 254 | 0.0909 | 0.324 | 0.0919 | 0.243 | 95.1% (94.2%) | vacuous | vacuous |
| noise | 11.8 | 0.00275 | 0.00287 | 0.00271 | 0.000561 | 95.9% (95.1%) | 89.1% | 91.6% |
| noise | 32.8 | 0.00763 | 0.00879 | 0.00749 | 0.00242 | 95.9% (95.1%) | 84.7% | 89.5% |
| noise | 91.3 | 0.0215 | 0.0385 | 0.0210 | 0.0209 | 95.7% (94.8%) | 66.8% | 77.2% |
| noise | 253 | 0.0654 | 0.550 | 0.0650 | 0.496 | 94.9% (94.1%) | vacuous | vacuous |
| saturation | 11.8 | 0.00354 | 0.00356 | 0.00352 | 0.000377 | 95.9% (95.2%) | 88.5% | 91.8% |
| saturation | 32.8 | 0.0103 | 0.0104 | 0.0102 | 0.00121 | 96.0% (95.2%) | 83.7% | 90.6% |
| saturation | 91.3 | 0.0329 | 0.0348 | 0.0327 | 0.00517 | 95.8% (94.9%) | 68.9% | 86.9% |
| saturation | 254 | 0.124 | 0.176 | 0.124 | 0.0637 | 93.4% (92.4%) | 1.3% | 48.7% |
| zoom | 11.8 | 0.00727 | 0.00735 | 0.00724 | 0.000766 | 95.9% (95.1%) | 85.7% | 91.3% |
| zoom | 32.8 | 0.0207 | 0.0213 | 0.0206 | 0.00257 | 95.8% (94.9%) | 76.9% | 89.3% |
| zoom | 91.3 | 0.0615 | 0.0672 | 0.0617 | 0.0110 | 94.9% (94.1%) | 51.3% | 82.0% |
| zoom | 253 | 0.202 | 0.270 | 0.206 | 0.0827 | 89.9% (88.8%) | vacuous | 30.5% |

Clean region A_τ at coverage 0.95. Q̂(A_τ) is the Monte Carlo share of perturbed executed chunks in A_τ, with its one-sided 95% Clopper-Pearson lower bound. Theorem 1 + Theorem 2 reads Theorem 2 at Theorem 1's bound B with the context change known. Theorem 1 + Corollary 1 reads Corollary 1 at Theorem 1's predicted translation m (the mean first-order displacement) and residual budget b (its spread about m plus the nonlinear term T3). Both are plug-in values: B, m and b are Monte Carlo estimates (T1, m and the spread on 128 draws, T3 with the tube constant M-bar, the sup of the curvature over every delta_k within r_k of the first-order prediction (projected gradient ascent, 5 s-points)) and Theorem 2 is read on the clean sample's margins; no confidence band. 'vacuous' marks a certificate of 0, 'diverged' an envelope that diverged (certificate 0), 'not computed' a point not yet run.
