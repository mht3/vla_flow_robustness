| family | ‖Δc‖_F | measured W2 | Theorem 1 B | ‖m‖ | b | Q̂(A_τ) (95% CP lower) | Theorem 1 + Theorem 2 | Theorem 1 + Corollary 1 |
|---|---|---|---|---|---|---|---|---|
| brightness | 11.6 | 0.00519 | 0.0104 | 0.00460 | 0.00937 | 99.0% (98.5%) | 90.1% | 90.7% |
| brightness | 32.1 | 0.0142 | 0.0298 | 0.0126 | 0.0270 | 99.0% (98.6%) | 76.1% | 78.3% |
| brightness | 89.0 | 0.0377 | 0.0944 | 0.0339 | 0.0870 | 98.7% (98.2%) | 27.5% | 32.9% |
| brightness | 246 | 0.0964 | 4.98 | 0.0874 | 4.96 | 97.9% (97.3%) | vacuous | vacuous |
| contrast | 11.6 | 0.00406 | 0.00594 | 0.00385 | 0.00454 | 99.1% (98.6%) | 93.4% | 94.4% |
| contrast | 32.1 | 0.0109 | 0.0167 | 0.0106 | 0.0128 | 99.0% (98.6%) | 85.7% | 88.4% |
| contrast | 89.0 | 0.0293 | 0.0481 | 0.0291 | 0.0376 | 98.9% (98.5%) | 62.5% | 69.2% |
| contrast | 245 | 0.0735 | 0.153 | 0.0747 | 0.129 | 98.9% (98.5%) | vacuous | vacuous |
| gaussian_blur | 11.6 | 0.00325 | 0.00361 | 0.00311 | 0.00183 | 99.0% (98.6%) | 95.2% | 96.5% |
| gaussian_blur | 32.1 | 0.00873 | 0.00977 | 0.00831 | 0.00502 | 99.0% (98.5%) | 90.5% | 94.1% |
| gaussian_blur | 89.0 | 0.0229 | 0.0265 | 0.0219 | 0.0141 | 98.8% (98.4%) | 78.6% | 87.3% |
| gaussian_blur | 246 | 0.0595 | 0.0746 | 0.0565 | 0.0435 | 98.4% (97.9%) | 42.3% | 63.8% |
| noise | 11.6 | 0.00263 | 0.00296 | 0.00248 | 0.00159 | 99.0% (98.6%) | 95.7% | 96.7% |
| noise | 32.1 | 0.00698 | 0.00776 | 0.00661 | 0.00389 | 99.0% (98.6%) | 91.9% | 94.9% |
| noise | 88.9 | 0.0172 | 0.0187 | 0.0162 | 0.00733 | 99.0% (98.5%) | 84.2% | 92.2% |
| noise | 246 | 0.0384 | 0.0526 | 0.0362 | 0.0323 | 98.9% (98.5%) | 59.0% | 73.9% |
| saturation | 11.6 | 0.00272 | 0.00322 | 0.00260 | 0.00188 | 99.1% (98.6%) | 95.5% | 96.5% |
| saturation | 32.1 | 0.00748 | 0.00928 | 0.00720 | 0.00557 | 99.0% (98.6%) | 90.8% | 93.6% |
| saturation | 89.0 | 0.0206 | 0.0288 | 0.0200 | 0.0186 | 99.1% (98.6%) | 76.9% | 83.6% |
| saturation | 246 | 0.0570 | 0.115 | 0.0559 | 0.0882 | 98.9% (98.4%) | 12.9% | 27.8% |
| zoom | 11.6 | 0.00398 | 0.00406 | 0.00388 | 0.00106 | 99.0% (98.6%) | 94.8% | 97.1% |
| zoom | 32.1 | 0.0111 | 0.0116 | 0.0108 | 0.00322 | 98.9% (98.5%) | 89.2% | 95.4% |
| zoom | 89.0 | 0.0315 | 0.0349 | 0.0304 | 0.0113 | 98.8% (98.3%) | 72.3% | 89.0% |
| zoom | 246 | 0.0943 | 0.123 | 0.0881 | 0.0545 | 97.6% (96.9%) | 7.9% | 51.2% |

Clean region A_τ at coverage 0.99. Q̂(A_τ) is the Monte Carlo share of perturbed executed chunks in A_τ, with its one-sided 95% Clopper-Pearson lower bound. Theorem 1 + Theorem 2 reads Theorem 2 at Theorem 1's bound B with the context change known. Theorem 1 + Corollary 1 reads Corollary 1 at Theorem 1's predicted translation m (the mean first-order displacement) and residual budget b (its spread about m plus the nonlinear term T3). Both are plug-in values: B, m and b are Monte Carlo estimates (T1, m and the spread on 128 draws, T3 with the tube constant M-bar, the sup of the curvature over every delta_k within r_k of the first-order prediction (projected gradient ascent, 5 s-points)) and Theorem 2 is read on the clean sample's margins; no confidence band. 'vacuous' marks a certificate of 0, 'diverged' an envelope that diverged (certificate 0), 'not computed' a point not yet run.
