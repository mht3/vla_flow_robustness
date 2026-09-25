| family | ‖Δc‖_F | measured W2 | Theorem 1 B | ‖m‖ | b | Q̂(A_τ) (95% CP lower) | Theorem 1 + Theorem 2 | Theorem 1 + Corollary 1 |
|---|---|---|---|---|---|---|---|---|
| brightness | 11.8 | 0.00380 | 0.00391 | 0.00376 | 0.000678 | 99.1% (98.7%) | 96.2% | 97.8% |
| brightness | 32.8 | 0.0105 | 0.0114 | 0.0104 | 0.00242 | 99.1% (98.7%) | 92.5% | 97.0% |
| brightness | 91.4 | 0.0298 | 0.0368 | 0.0294 | 0.0114 | 99.1% (98.6%) | 81.4% | 92.6% |
| brightness | 254 | 0.114 | 0.187 | 0.110 | 0.0913 | 98.2% (97.6%) | 17.5% | 56.2% |
| contrast | 11.8 | 0.00576 | 0.00584 | 0.00573 | 0.000719 | 99.1% (98.6%) | 95.2% | 97.7% |
| contrast | 32.8 | 0.0161 | 0.0167 | 0.0160 | 0.00241 | 99.1% (98.6%) | 90.0% | 96.9% |
| contrast | 91.3 | 0.0460 | 0.0512 | 0.0460 | 0.0101 | 99.1% (98.7%) | 75.4% | 92.9% |
| contrast | 253 | 0.147 | 0.197 | 0.149 | 0.0650 | 99.0% (98.5%) | 13.5% | 68.2% |
| gaussian_blur | 11.8 | 0.00318 | 0.00326 | 0.00314 | 0.000570 | 99.1% (98.6%) | 96.5% | 97.8% |
| gaussian_blur | 32.8 | 0.00916 | 0.00999 | 0.00906 | 0.00221 | 99.1% (98.7%) | 93.1% | 97.0% |
| gaussian_blur | 91.2 | 0.0277 | 0.0399 | 0.0276 | 0.0160 | 99.1% (98.7%) | 80.2% | 90.2% |
| gaussian_blur | 254 | 0.0909 | 0.324 | 0.0919 | 0.243 | 98.9% (98.4%) | vacuous | vacuous |
| noise | 11.8 | 0.00275 | 0.00287 | 0.00271 | 0.000561 | 99.0% (98.6%) | 96.7% | 97.9% |
| noise | 32.8 | 0.00763 | 0.00879 | 0.00749 | 0.00242 | 99.0% (98.5%) | 93.7% | 96.9% |
| noise | 91.3 | 0.0215 | 0.0385 | 0.0210 | 0.0209 | 98.9% (98.5%) | 80.7% | 88.2% |
| noise | 253 | 0.0654 | 0.550 | 0.0650 | 0.496 | 98.8% (98.4%) | vacuous | vacuous |
| saturation | 11.8 | 0.00354 | 0.00356 | 0.00352 | 0.000377 | 99.0% (98.6%) | 96.3% | 97.9% |
| saturation | 32.8 | 0.0103 | 0.0104 | 0.0102 | 0.00121 | 99.0% (98.5%) | 92.9% | 97.5% |
| saturation | 91.3 | 0.0329 | 0.0348 | 0.0327 | 0.00517 | 99.0% (98.5%) | 82.3% | 95.1% |
| saturation | 254 | 0.124 | 0.176 | 0.124 | 0.0637 | 98.3% (97.8%) | 21.9% | 65.7% |
| zoom | 11.8 | 0.00727 | 0.00735 | 0.00724 | 0.000766 | 99.1% (98.7%) | 94.4% | 97.7% |
| zoom | 32.8 | 0.0207 | 0.0213 | 0.0206 | 0.00257 | 99.1% (98.6%) | 87.9% | 96.7% |
| zoom | 91.3 | 0.0615 | 0.0672 | 0.0617 | 0.0110 | 98.9% (98.5%) | 68.5% | 91.9% |
| zoom | 253 | 0.202 | 0.270 | 0.206 | 0.0827 | 97.8% (97.2%) | vacuous | 49.5% |

Clean region A_τ at coverage 0.99. Q̂(A_τ) is the Monte Carlo share of perturbed executed chunks in A_τ, with its one-sided 95% Clopper-Pearson lower bound. Theorem 1 + Theorem 2 reads Theorem 2 at Theorem 1's bound B with the context change known. Theorem 1 + Corollary 1 reads Corollary 1 at Theorem 1's predicted translation m (the mean first-order displacement) and residual budget b (its spread about m plus the nonlinear term T3). Both are plug-in values: B, m and b are Monte Carlo estimates (T1, m and the spread on 128 draws, T3 with the tube constant M-bar, the sup of the curvature over every delta_k within r_k of the first-order prediction (projected gradient ascent, 5 s-points)) and Theorem 2 is read on the clean sample's margins; no confidence band. 'vacuous' marks a certificate of 0, 'diverged' an envelope that diverged (certificate 0), 'not computed' a point not yet run.
