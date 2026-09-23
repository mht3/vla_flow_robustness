# Directional curvature bound and the new a posteriori analysis (paper draft 15)

Design, 2026-09-22. Supersedes `2026-09-21-curvature-constants-design.md`.

Draft 15 of the paper replaces the worst-case-ball curvature constants with directional ones, collapses four
constants into two, and replaces the a posteriori section with two checks. This design says what the code becomes.

Equation numbers below are draft 15's.

---

## 1. What the theory now says

### 1.1 The two constants

**VLM curvature** (eq. 35–36). For `v_o = Δo/‖Δo‖₂`,

```
M^VLM_{v_o} = sup_{s∈[0,1]} ‖∇²VLM(o + sΔo)[v_o, v_o]‖₂
```

A sup along the observation segment, in the one direction the perturbation is known to take. Draft 15 is explicit
(lines 281–285) that it deliberately does *not* maximize over admissible directions: "we keep the perturbation
direction `v_o` rather than maximizing over directions, to get a tighter bound of higher-order terms for the
perturbation under consideration."

**Flow curvature** (eq. 37–38). At flow step `k`, with the joint state-context input and perturbation

```
x_k  = [z_k; c]        Δx_k = [δ_k; Δc]        v_k = Δx_k/‖Δx_k‖₂

M_{k,v_k} = sup_{s∈[0,1]} ‖∇²u^θ_{t_k}(x_k + sΔx_k)[v_k, v_k]‖₂
```

One scalar per flow step (and draw). Eq. 38 is a *joint* second-order response: it already contains the
state-state, context-context and mixed state-context curvature (lines 296–298). It is not three constants.

### 1.2 Why this is cleaner than draft 14

`Δx_k = [δ_k; Δc]` is a concatenation, so eq. 48 holds by construction (`‖[a;b]‖² = ‖a‖²+‖b‖²`) — not by any
orthogonality between `δ_k` and `Δc`, which live in different spaces and need no condition checked:

```
‖Δx_k‖₂² = ‖δ_k‖₂² + ‖Δc‖₂²          (eq. 48)      — no cross term
```

Expanding eq. 38 bilinearly (all Hessians evaluated at the shifted base point `x_k + sΔx_k`, not at `x_k`):

```
M_{k,v_k}·‖Δx_k‖² = sup_{s∈[0,1]} ‖H_zz[δ,δ] + 2·H_zc[δ,Δc] + H_cc[Δc,Δc]‖₂
```

which is the norm of the *actual combined response*. Draft 14 instead bounded each block by its own operator-norm
sup and added them with the triangle inequality.

**At realized magnitudes (eq. 49's level) draft 15 is never larger.** With `v_k = (a·û_δ, b·Δĉ)`,
`a = ‖δ_k‖/‖Δx_k‖`, `b = ‖Δc‖/‖Δx_k‖`, bilinearity gives `M_{k,v_k} ≤ a²M_zz + 2ab·M_zc + b²M_cc`, hence

```
(h/2)·M_{k,v_k}·(‖δ_k‖² + ‖Δc‖²)  ≤  (h/2)(M_zz‖δ‖² + 2M_zc‖δ‖‖Δc‖ + M_cc‖Δc‖²)
```

**At envelope magnitudes (eq. 52's level) the ordering is regime-dependent, not guaranteed.** Eq. 52 keeps the
*realized* direction weights `(a,b)` inside `M_{k,v_k}` while inflating the *magnitudes* to `(r_k, ρ_c)`:

```
draft 14:  (h/2)(M_zz·r_k² + 2·M_zc·r_k·ρ_c + M_cc·ρ_c²)
draft 15:  (h/2)·M_{k,v_k}·(r_k² + ρ_c²)
```

If `M_zz ≈ 0`, `M_cc` large, `b ≈ 1` and `r_k ≫ ‖δ_k‖`, draft 15 is *larger* — a context-curvature constant gets
applied to a state-magnitude envelope. Eq. 52 remains a valid bound (it follows from eq. 49 plus `‖δ_k‖ ≤ r_k`,
`‖Δc‖ ≤ ρ_c`, `M_{k,v_k}` being a fixed non-negative scalar); it is only the per-block *ordering* that is not
universal. §1.3 measures which regime this policy is in.

### 1.3 A prediction this design is built on

Measured from the stored `run_curvature` output at `spatial_t0_step20` (full 50×32 state norms, not the 7-dim
executed chunk):

| condition | `‖Δo‖` | `‖Δĉ‖` | full-state `‖δ̂_N‖` | state weight `‖δ‖/‖Δx‖` | `H_zz` weight |
|---|---|---|---|---|---|
| `ray_brightness_1` | 1 | 4.141 | 2.51e-3 | 6.07e-4 | 3.7e-7 |
| `ray_brightness_0.05` | 0.05 | 0.207 | 1.26e-4 | 6.07e-4 | 3.7e-7 |
| `ray_noise_1` | 1 | 40.53 | 2.90e-2 | 7.16e-4 | 5.1e-7 |
| `ray_wrist_yaw_1` | 1 | 55.57 | 7.33e-2 | 1.32e-3 | 1.7e-6 |

So `v_k = [δ_k; Δc]/‖Δx_k‖` is ~99.94% context (`b ≈ 1`, `a ≈ 6e-4`). The ratio is **scale-invariant** — identical
at `‖Δo‖ = 1` and `0.05`, since `δ_k` and `Δc` are both linear in `‖Δo‖` — and holds across all three families.

**The divergence driver is the coefficient of `r_k²` in the envelope**, which goes from `M_zz` under draft 14 to
`M_{k,v_k} ≈ a²M_zz + 2ab·M_zc + b²M_cc` under draft 15. With `a ≈ 6e-4`, `b ≈ 1` the three contributions are
`7.5e-9`, `2.6e-8` and `1.75e-6`, so `M_{k,v_k} ≈ M_cc` — **the suppression factor is `M_cc/M_zz`, not `a²`.**
Measured from the same stored `run_curvature` output:

| family | `M_zz` median / max | `M_cc` median / max | suppression `M_zz/M_cc` |
|---|---|---|---|
| brightness | 0.0204 / 1.37 | 1.75e-6 / 4.64e-6 | 11,700× / 295,000× |
| pixel noise | 0.00976 / 0.633 | 1.98e-6 / 4.54e-6 | 4,900× / 139,000× |
| wrist yaw | 0.0182 / 1.32 | 1.47e-6 / 2.55e-6 | 12,400× / 518,000× |
| worst patch | 0.0144 / 1.09 | 2.64e-6 / 4.76e-6 | 5,500× / 229,000× |
| random patch | 0.0156 / 3.82 | 8.27e-6 / 2.03e-5 | 1,900× / 188,000× |

`STATUS.md` records that under draft 14 the flow term was *entirely* `M_zz`, heavy-tailed (median 0.01–2 per step,
but 83–87 at steps 7–8 on draws 16/17), and that this is what drove the quadratic envelope to diverge and made `B`
vacuous well before the noise floor.

**Under eq. 38 that divergence driver is suppressed by 3–5.7 orders of magnitude** (~11,700× at the median,
~295,000× at the max, for brightness). Note also that this is the regime *opposite* to §1.2's counterexample:
`M_zz ≫ M_cc` here by four to six orders, so the per-block ordering does hold for this policy, comfortably.

Section 3's sanity check exists to confirm this end-to-end, on `B` rather than on the constants, before any other
work happens. If it does not reproduce, this design is wrong.

### 1.3b The joint normalisation biases toward the larger block — measured

Author question, 2026-09-22: *why take a joint input at all if we are looking at two deviations — doesn't it bias
toward whichever input change is larger?*

**The joint input is forced, the normalisation is a choice.** `psi_k(z | c)` is a function of both arguments, so
the exact Taylor remainder of eq. 46 is the Hessian applied to the joint displacement; there is no way to write it
otherwise. What is a choice is eq. 38's factoring `grad^2 u[Dx,Dx] = ||Dx||^2 grad^2 u[v,v]`, which normalises by
the *joint* norm. With `dim(c)/dim(z) = 3,300` and `||Dc||/||d_k|| ~ 1,650`, that makes `v` almost purely context.

Measured at `ray_brightness_0.01`, decomposing the joint constant at its realized weights
(`a = 6.008e-4`, `b = 1.000000`):

| term | value | share |
|---|---|---|
| `a^2 M_zz` | 7.66e-09 | 0.4% |
| `2ab M_zc` | 2.67e-08 | 1.5% |
| `b^2 M_cc` | 1.772e-06 | **98.1%** |

So `M_joint` is `H_cc` to within 2%. The bias is real and total.

**It costs nothing at this operating point, and is slightly tighter:**

| | median `M` | flow term T3 | `B` | `B/W2` |
|---|---|---|---|---|
| joint (draft 15) | 1.486e-06 | **1.107e-09** | 1.7482e-05 | 1.045 |
| per-block (draft 14, directional) | `M_zz` 2.12e-02, `M_zc` 2.23e-05, `M_cc` 1.77e-06 | 1.447e-09 | 1.7482e-05 | 1.045 |

`B` agrees to four significant figures, and the joint form is 24% tighter on T3 because the measured
`M_dir = 1.486e-06` sits below the bilinear sum `1.807e-06` — that 18% is exactly the triangle-inequality slack
draft 14 paid by bounding each block separately.

**Why it does not bite, and exactly when it would.** The two forms only part company once the `r_k^2` term does
work. Here it does not: `r_N = 5.262e-05` against `rho_c = 0.04141`, so `r_N / rho_c = 1.27e-03` and
`(r_k^2 + rho_c^2) ~ rho_c^2` in both. **The hazard is that the coefficient on `r_k^2` is `M_cc ~ 1.77e-06` in the
joint form but `M_zz ~ 2.12e-02` in the per-block form — a factor of 12,000.** Eq. 52 keeps the *realized*
direction weights while inflating the *magnitudes* to `(r_k, rho_c)`, so if the envelope ever grew to where `r_k`
matters, the joint form would charge four orders of magnitude less for state curvature, on the strength of a
direction measured when the state component was 0.06% of the displacement.

It stays a valid bound (eq. 49 holds exactly at the realized direction; `M` is a fixed non-negative scalar, so
inflating magnitudes only raises the RHS). But it is valid in a way that is uniformly conservative only while
`r_k << rho_c`. **`make_gap_figure` therefore reports `r_N / rho_c` per condition**, and any condition where it
approaches 1 needs the per-block comparison rerun before its number is trusted.

### 1.3c Perturbation geometry decides the direction set — measured

Author question, 2026-09-22: *is brightness a 1-D input change? If so the constant is easy. Gaussian noise
certainly is not — how should the paper categorise these?*

**Measured geometry.** Unit secant directions `Delta o(theta)/||Delta o(theta)||` at six operator levels per
family, Gram spectrum of the stacked secants (`scratchpad/geometry.py`):

| family | eff. dim | top-1 energy | cos(first,last) | geometry |
|---|---|---|---|---|
| brightness | 1.12 | 98.0% | 0.935 | line |
| contrast | 1.34 | 93.1% | 0.711 | line |
| Gaussian blur | 1.33 | 92.9% | 0.755 | mildly curved 1-D |
| saturation | 1.51 | 88.4% | 0.637 | mildly curved 1-D |
| zoom | **3.66** | 55.6% | 0.175 | **strongly curved**, nearly 4-D |
| pixel noise | **6.00** | 17.3% | **-0.0003** | high-dimensional, orthogonal draws |

Noise's effective dimension equals the number of levels and its secants are mutually orthogonal: every level is an
independent draw. Zoom is the surprise — it is not a gentle arc, it needs real sampling.

**Crucial caveat on everything measured so far.** The `ray_*` conditions are **rank-1 by construction** (one fixed
secant, rescaled; measured pairwise cosines exactly 1.0 for brightness and noise). So every number in this
document, including the `ray_noise` ones, is a LINE. The paper must not present them as characterising the noise
*operator*.

**One mechanism, three instantiations.** Eq. 60's `V_hat_k` with different reductions covers all three regimes:

| geometry | `V_hat_k` | reduction | claim |
|---|---|---|---|
| line | one direction | trivial | deterministic |
| curved 1-D | a grid on the arc | max | deterministic for all theta in range |
| stochastic | n samples from the class | max + tolerance | holds w.p. >= n/(n+1) over the draw |

**The stochastic case, measured** (24 noise realisations, std 0.05, clean point, context block):

| direction set | median | p99 | max | max/median |
|---|---|---|---|---|
| noise-class directions | 9.05e-06 | 2.74e-05 | 3.12e-05 | **3.45x** |
| isotropic random context directions | 2.18e-06 | 3.29e-06 | 3.32e-06 | 1.53x |
| ball: sup over all directions | 0.476 | 24.9 | 25.1 | 52.7x |

Two conclusions:

* **An isotropic quantile is invalid** — it under-states the class by **4.2x**, because `Delta c = VLM(o+eps) -
  VLM(o)` lives on a structured manifold and a uniformly random direction in 5.27M dimensions is nearly orthogonal
  to it. A bound built that way is violated by the real perturbation.
* **A quantile is not even needed.** The class-conditional spread is only 3.45x across 24 draws, so the SAMPLE MAX
  is a usable constant with a distribution-free tolerance statement (`n/(n+1)` coverage; n = 99 for 99%). That is
  simpler than a quantile and keeps the theorem's shape. The ball is **805,000x** the class's own maximum.

Open: this probe is at `||Delta o|| ~ 36`, where `r_N/rho_c` is near 1 for noise. The spread must be rechecked at
`||Delta o|| ~ 0.01-1` before 3.45x is quoted as general.

### 1.3d Why a direction-agnostic bound is impossible — measured

Author question, 2026-09-22: *is a bound over all `Delta o` hopeless given how large the context is?*

**Three separate regimes of backbone curvature**, all at unit `||Delta o||` on `spatial_t0_step20`:

| direction | `M^VLM` | vs random median |
|---|---|---|
| brightness | 0.142 | 0.013x |
| hue | 0.209 | 0.019x |
| contrast | 0.478 | 0.044x |
| saturation | 2.64 | 0.24x |
| zoom | 3.59 | 0.33x |
| pixel noise | 13.7 | 1.3x |
| Gaussian blur | 20.6 | 1.9x |
| wrist camera yaw | 23.0 | 2.1x |
| **isotropic random** (n = 12) | **10.8** (range 6.9-33.4) | **1x** |
| random patch | 1,987 | 184x |
| worst patch | 20,220 | 1,876x |

Natural photometric directions are **two orders below** a random image direction; the patch directions are
**three above** it. The spread across admissible directions is **142,000x**. A constant valid for every admissible
`Delta o` must exceed 20,220, which overcharges brightness by 142,000x and even a *random* direction by 1,876x.
So the worst case is not "conservative for natural perturbations" -- it is conservative for essentially the whole
sphere, because the supremum is attained on a set that neither natural nor random perturbations reach.

**The flow constant behaves oppositely** -- nearly flat across families, and the a priori proxy is free:

| direction | a priori (`Delta c-hat`) | realized (`Delta c`) | ratio | worst case (ball) | worst / realized |
|---|---|---|---|---|---|
| brightness | 4.57e-6 | 3.77e-6 | 1.21 | 25.1 | 6.7e6 |
| contrast | 3.46e-6 | 3.42e-6 | 1.01 | 25.1 | 7.4e6 |
| zoom | 3.42e-6 | 3.38e-6 | 1.01 | 25.1 | 7.4e6 |
| saturation | 8.64e-7 | 8.13e-7 | 1.06 | 25.1 | 3.1e7 |
| pixel noise | 4.59e-6 | 4.63e-6 | 0.99 | 25.1 | 5.4e6 |
| Gaussian blur | 2.86e-6 | 2.86e-6 | 1.00 | 25.1 | 8.8e6 |

(at `||Delta o|| = 0.01`, maxed over flow steps and draws.) So for T3 the direction choice costs almost nothing
between sensible options but **seven orders** against the worst case; for T2 the constant varies by five orders
across the admissible directions themselves, so the threat model has to be declared.

**A correction that was needed, and applies to everything here.** Every constant in this study is a max over a
finite sample and therefore a LOWER estimate of a supremum -- the eps ladder and `s` grid for `M^VLM`, the `s`
grid and 16 draws for `M_flow`, the local Jacobian search for the worst patch, the 12 draws for the random
sample, and the power iteration for the ball. Singling out the power iteration as uniquely unsound was special
pleading; the paper already concedes the general point at eq. 60 ("an empirical estimate of the local curvature
envelope rather than a certified supremum") and one uniform caveat should cover all of them.

**What this does NOT support.** An earlier hypothesis -- that real perturbations occupy a special low-curvature
subspace, so equal-magnitude context changes in other directions would blow the bound up -- is **false**. At equal
`||Delta c||_F` a random context direction moves the executed action distribution about as much as brightness
does (W2 ratio 0.61x at `||Delta o|| = 99.9`, 1.06x at 0.1). The apparent 40x in the operator-norm-matched figure
is 37.6x more Frobenius energy, not direction. The correct claim is about the *extremes*, not about typical
directions.

### 1.3e Reachability: most of context space is not the image of any perturbation

Author question, 2026-09-22: *can we back-propagate from a bad `Delta c` to find the `Delta o` that produces it?*

**Dimension argument (rigorous, no solver needed).** `J_VLM` maps 301,056 image dimensions into 5,271,552 context
dimensions, so its range has dimension at most **301,056 = 5.7% of context space**. A random `Delta c` therefore
has `E ||P_range Delta c||^2 / ||Delta c||^2 = 5.7%`: **at least 94.3% of it is unreachable by any image
perturbation of any magnitude.** The diffuse context perturbation of the isotropy figure is not merely unlikely --
it is outside the image of the map, so the action distribution it produces cannot be caused by any camera input.

**First-order gain, measured** (power iteration alternating jvp and vjp, `scratchpad/jvlm_gain.py`):

| direction | `||Delta c||_F / ||Delta o||` | vs worst |
|---|---|---|
| brightness | 4.17 | 2,560x |
| contrast | 9.42 | 1,133x |
| saturation | 23.3 | 458x |
| zoom | 32.2 | 331x |
| pixel noise | 39.4 | 271x |
| Gaussian blur | 45.2 | 236x |
| **worst image direction** | **>= 10,669** | 1x |

So within the reachable subspace the amplification still varies by **2,560x** across directions. This is the
first-order analogue of the `M^VLM` table's 142,000x, and it is more damaging because T1 is the term that was
tight: a bound over an unrestricted `||Delta o||`-ball must charge `||J_VLM||_op` and is then ~2,560x loose for
brightness. Note also that `25,600 / 10,669 ~ 2.4`, i.e. a **sub-quantisation** image perturbation along the worst
direction could in principle produce a context change as large as the op-matched Gaussian's.

**Least-squares inversion: ATTEMPTED, CONTROL FAILED.** CG on the normal equations `J^T J x = J^T Delta c`, 25
iterations, at `||Delta o|| = 100`:

| target | `||Delta o||` found | residual | explained |
|---|---|---|---|
| real brightness (control) | 0.596 | 0.462 | 78.7% |
| Gaussian (op-matched) | 1.336 | 0.9999 | 0.0% |

The control should have recovered `||Delta o|| ~ 99.9` at ~zero residual, since brightness's `Delta c` is in the
range by construction. It did not: CGNR converges like the SQUARE of the condition number and 25 iterations is far
too few, and at `||Delta o|| = 100` (42% of `||o||`) `Delta c` is not `J_VLM Delta o` at all. **No magnitude from
this run is trustworthy, including the Gaussian's 1.336.** To fix: LSQR rather than CGNR, a few hundred
iterations, and run at `||Delta o|| = 1` where the linearisation is sound, with the brightness control required to
recover 1.0 before the Gaussian number is quoted. The dimension argument above does not depend on any of this.

### 1.4 The bound

```
ε_c  = ½·M^VLM_{v_o}·‖Δo‖₂²
ρ_c  = ‖J_VLM Δo‖₂ + ε_c                                                        (eq. 39)

r_0     = 0                                                                      (eq. 40)
r_{k+1} = ‖J^z_k‖_op·r_k + ‖J^c_k J_VLM Δo‖₂ + ε_c·‖J^c_k‖_op
          + (h/2)·M_{k,v_k}·(r_k² + ρ_c²)
```

Theorem 1 (eq. 41), at the executed chunk `a = S z_N` (so `T_{N,ℓ+1} → S T_{N,ℓ+1}`):

```
T1 = (E‖Σ_{ℓ=0}^{k-1} T_{k,ℓ+1} J^c_ℓ J_VLM Δo‖₂²)^{1/2}
T2 = ½·M^VLM_{v_o}·‖Δo‖₂²·(E[‖Σ_ℓ T_{k,ℓ+1} J^c_ℓ‖_op²])^{1/2}
T3 = (h/2)·(E[(Σ_ℓ ‖T_{k,ℓ+1}‖_op·M_{ℓ,v_ℓ}·(r_ℓ² + ρ_c²))²])^{1/2}

W2(P_k, Q_k) ≤ T1 + T2 + T3
```

T1 and T2 are unchanged in shape from the current code. `operator_norms.sigma = ‖Σ_ℓ S T_{N,ℓ+1} J^c_ℓ‖_op` is
already eq. 41's T2 factor verbatim; `tau_ℓ = ‖S T_{N,ℓ+1}‖_op` is already T3's. **Only T3's bracket and the
envelope's curvature term change.**

### 1.5 The envelope, eq. 40 vs the refined form

Eq. 40 as printed is the unrefined recursion: it pushes the known forcing `‖J^c_k J_VLM Δo‖₂` through `‖J^z_k‖_op`
at every step. `STATUS.md` records that the author confirmed the refined form

```
q_0 = 0,  r_k = ‖δ̂_k‖ + q_k,  q_{k+1} = ‖J^z_k‖_op·q_k + ε_c·‖J^c_k‖_op + (h/2)·M_{k,v_k}·(r_k² + ρ_c²)
```

where `δ̂_k = Σ_{ℓ<k} T_{k,ℓ+1} J^c_ℓ J_VLM Δo` is the a-priori first-order trajectory (row 0 of
`frame_analysis/apriori`, known per draw as a vector).

This is a valid bound in its own right: with `d_k = δ_k − δ̂_k`, the recursion `d_{k+1} = J^z_k d_k + J^c_k(Δc −
J_VLM Δo) + e_k` gives `‖d_{k+1}‖ ≤ ‖J^z_k‖_op q_k + ε_c‖J^c_k‖_op + ‖e_k‖`, so `‖δ_k‖ ≤ ‖δ̂_k‖ + q_k = r_k` by
induction. *Separately*, it is never above eq. 40's `r_k`, because it carries the known first-order trajectory
exactly instead of re-multiplying it by `‖J^z_k‖_op` at every step. Validity and tightness are two independent
facts here — being smaller is not what makes it an upper bound.

Draft 15 defines no symbol for this, so if `B_refined` appears in a figure the paper owes it a remark.

**Decision (author, 2026-09-22): implement both. Eq. 40 is the headline `B`; the refined form is reported as
`B_refined`.** This replaces today's `B_eq46`. Eq. 40 in the paper is left as printed.

### 1.6 Estimating the constants (eq. 60)

```
M̂_k = max_{v ∈ V̂_k, s ∈ S} ‖∇²u^θ_{t_k}(x_k + sεv)[v, v]‖₂                      (eq. 60)
```

`V̂_k` is a finite set of admissible unit directions and `S ⊂ [0,1]` a finite grid, both chosen **independently of
the realized perturbed trajectory**. Draft 15 (lines 461–463) is explicit that `M̂_k` is an empirical estimate of
the local curvature envelope, not a certified supremum. Every docstring must say so.

---

## 2. Decisions taken

Recorded from the author, 2026-09-22.

| # | Question | Decision |
|---|---|---|
| D1 | Held-out calibration dataset? | **No — dropped from this pass** (author, 2026-09-22, superseding the earlier scalar-transfer call). Everything is computed on the **current frame's own directions**. Getting the code correct comes first; offline calibration is §13's TODO. This also removes reviewer 3's objection that §6.1 did not implement eq. 60 — with no transfer, there is no mismatch to explain. |
| D2 | What the experiment compares | **Three rungs on the current frame** (§3.3): worst case = largest singular value; best case = exactly the realized `Δx = [δ; Δc]`; middle = keep only directions whose singular value accounts for ≥ `p`% of the total energy *of the current perturbation's own ensemble*. |
| D3 | Families | **The six `MAIN_SCALE` families** — brightness, pixel noise, contrast, zoom, Gaussian blur, saturation — so `perturbation_scaling_observation` renders complete. Wrist yaw and the patch directions move to a later pass. |
| D4 | May the a priori bound probe `∇²VLM` at `o + sΔo`? | **Yes.** §4.2 permits "the clean observation, the known image perturbation, and quantities computed along the clean flow trajectory". `Δo` is chosen by us. `VLM(o′)` as a context and the perturbed flow `z′_k` remain off limits. |
| D5 | Envelope form | **Both**, eq. 40 headline (§1.5). |
| D6 | Direction-set ensemble for the energy sweep | **State block over draws, `Δc` held at its true direction.** SVD the `δ_k` ensemble (1600-dim, cheap, exact); pair each retained state direction with the one known `Δĉ` direction at the mixing eq. 48 dictates. |
| D7 | Sanity-check scenario | `spatial_t0_step20`, `ray_brightness`, swept over `‖Δo‖`. |
| D8 | Sanity-check axes | **Plot `B` and `W₂` as separate curves, not their ratio**, so divergence along the flow is visible. Two views, one run (§3.4). |
| D9 | First-pass scope | `spatial_t0_step20` first, then `object_t2_step25` as the second frame (§3.6). |
| D10 | Figures | §7. `bound_ratio` and `first_order_ablation` are **kept** (author, on reviewer 3's argument); `perturbation_scaling` stays dropped. |

---

## 3. The direction-set experiment (runs first)

**This runs first and gates everything else.** With the offline calibration dropped (§6.1), it is also the main
experiment of this pass: it measures how much tightness a directional constant buys over the worst-case ball, on
the current frame's own directions, and gives the paper an appendix figure saying by how much.

Families: the six `MAIN_SCALE` families (brightness, pixel noise, contrast, zoom, Gaussian blur, saturation), per
D3, so `perturbation_scaling_observation` renders complete.

### 3.1 Prerequisite: the full-state perturbed trajectory does not exist yet

**This blocks four places in this design and must be built first.** `frame_analysis/flow_steps.py:64` truncates
every perturbed quantity to the executed action channels:

```python
out[key].append(torch.stack(xs)[..., :ACTION_DIM].cpu())      # ACTION_DIM = 7
```

Verified on disk: `clean.npz` holds `z` at `(11, 512, 50, 32)` but `ray_brightness_1.npz` holds `z_prime` at
`(11, 512, 50, 7)`. So `δ_k = z′_k − z_k` on the full 50×32 state **is available nowhere in the repo**.
`flow_residuals.py:81` truncates identically. The repo already knows this is a trap — `curvature.py:85-87`
recomputes the full-state `‖δ̂_k‖` rather than reading the stored 7-dim row, and `collect_figure_data.py:269-275`
carries an explicit branch for runs where the 7-dim block "biases the ratios upward".

The design needs full-state `δ_k` in three places: §3.2's SVD input, §3.3's `M̂_k^dir` and §6.2's check 2. **Zero-padding a 50×7 `δ_k` to 50×32 would make `‖δ_k‖`, `v_k` and every downstream `M` quietly
wrong with no error**, so that is explicitly forbidden.

**Decision.** Add `--full-state` to `run_flow_steps`, which stores `z_prime` on all 32 channels for a named
condition subset. It is cheap at the draw count the constants actually use: **36 MB per condition at 512 draws but
1.1 MB at 16 draws**, and every constant in this design is computed at 16–64 draws. So:

- `run_flow_steps --full-state` is re-run for `spatial_t0_step20` on the ~6 sanity sizes and the a posteriori
  condition set only, at 16 draws — minutes, not the 2.6 h of a full 512-draw stage, and well under 1 GB.
- §13's deferred calibration, when it lands, computes its perturbed trajectory **in-process without persisting
  it** — it needs only the scalar `M` values, so no storage at all.

`reproduce_frames.sh` gains the `--full-state` stage before the new scripts.

### 3.1b INVARIANT: how the executed subset is indexed

**Author flag, 2026-09-22. This is the easiest way to silently corrupt every new module in this design.**

The flow state is `[chunk = 50, dim = 32]`. The executed action coordinates are **the first 7 entries of each
32-wide block**, not the first `50 × 7 = 350` entries of the flattened vector. Flattening `[50, 32] → 1600` and
slicing `[:350]` takes the first ~11 chunk steps in full and none of the rest — a completely different subspace,
with no error raised.

```python
# CORRECT — reshape first, slice the LAST axis, then flatten
x.reshape(..., 50, 32)[..., :ACTION_DIM].reshape(..., 50 * ACTION_DIM)

# WRONG — silently a different subspace
x.reshape(..., 1600)[..., :350]
```

Two distinct selections are in play and must not be confused:

| selection | shape | where |
|---|---|---|
| stored perturbed trajectory | all 50 chunk steps × first 7 dims = **350** | `flow_steps.py:64` `[..., :ACTION_DIM]` |
| executed chunk `S` of the bound | first `N_EXEC = 10` chunk steps × first 7 dims = **70** | `operator_norms.select` `[:, :N_EXEC, :ACTION_DIM]` |

Both existing forms are correct today — `operator_norms.py:188` builds `S^T e_i` as
`unit[idx, idx // ACTION_DIM, idx % ACTION_DIM] = 1.0`, which is the right unravel. The risk is entirely in the new
code of §3.2, §5 and §6, which flattens the state for the SVD.

**The SVD of §3.2 runs on the FULL 1600-dim state**, not on either executed subset: the paper's `δ_k` in eq. 37 is
the whole flow state, and `S` enters only through `τ` and `σ` at the end. §3.1's `--full-state` storage is what
makes that possible. A test asserting `S` picks the strided coordinates, not a contiguous prefix, goes in §10.

### 3.2 The direction sets

New module `frame_analysis/direction_sets.py`.

At flow step `k`, given the full-state realized `δ_k` over `m` draws (§3.1) and the context displacement `Δc`:

```
X_k      = [δ_k^(1) … δ_k^(m)]                     (1600 × m; the state block, full 50×32 state)
U, Σ, V  = svd(X_k)
e_i      = σ_i² / Σ_j σ_j²                          energy share of state direction u_i

V̂_k(p)  = { normalize([α_k·u_i ; β_k·Δĉ]) : e_i ≥ p }
           α_k = ‖δ_k‖_rms,  β_k = ‖Δc‖            so the joint mixing obeys eq. 48
```

`p` is the energy threshold in percent. **Higher `p` keeps fewer directions**, per the author's phrasing. The sweep
runs `p ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}`%, with the retained count capped at 32 directions per step for cost
control (the cap is recorded in `conditions.json`; if a `p` hits it, that point is drawn hollow, since its `M̂_k(p)`
is then a max over a truncated set and is a lower bound on the set's true max).

### 3.3 Two extremes and the filtered middle

The experiment is a ladder of curvature approximations, from the loosest to the tightest, all fed through the
*same* eq. 41 so the comparison is a comparison of `B`. The question it answers: **the worst-case direction may be
nowhere near the direction the perturbation actually excites — how much do we recover by filtering out the
irrelevant directions?**

| rung | label | constant | meaning |
|---|---|---|---|
| **worst** | `B_ball` | `M̂_k^ball` = largest singular value of the joint Hessian bilinear map, i.e. the sup over all unit `v` | worst case; ignores which direction we care about |
| middle | `B(p)` | `M̂_k(p)` over `V̂_k(p)`, `s ∈ S = {0,.25,.5,.75,1}`, radius `ε = ‖Δx_k‖` (realized — §3.5) | filter off the directions the perturbation does not excite; `p` tunes how aggressively |
| **best** | `B_dir` | `M̂_k^dir` = eq. 38 along the single realized `v_k` | the direction of interest alone; the `p → max` limit |
| *aside* | `B_draft14` | draft 14's `(h/2)(M_zz r² + 2M_zc rρ + M_cc ρ²)` with its three per-block sups | what actually diverged before; plotted for reference, **not** one of the three rungs |

`uniform_flow_constants` is **kept in both forms** — the existing three-block version produces `B_draft14`, the new
joint version produces `B_ball`.

**Honest framing of what this can show.** `V̂_k(p′) ⊇ V̂_k(p)` for `p′ < p` and every `V̂_k(p)` is a subset of the
unit ball, and `B` is monotone in `M`, so `B_dir ≤ B(p) ≤ B_ball` holds **by set inclusion**. The ordering cannot
come out wrong. What the experiment measures is therefore the **magnitude of the gap**, not its sign — and that is
the falsifiable part: if `B_ball ≈ B_dir`, the directional apparatus buys nothing and is not worth the paper's
complexity. The caption must say the ordering is forced.

Three implementation constraints on the joint power iteration:

1. **It has never been run.** `uniform.npz` does not exist for `spatial_t0_step20` or anywhere else — every
   draft-14 number in `STATUS.md` is flavour (D). So `M̂_k^ball` is a new measurement, not a recomputation.
2. **It is a power method "from below"** (`curvature.py:17`) with `iters=5, inner=4` and **no convergence
   criterion**, so it *under*-estimates the sup. That is conservative for the "directional is tighter" claim, but
   it means the gap can be made to look smaller by running fewer iterations. **The figure's caption must say
   "power-iteration lower estimate of the joint worst-case constant at N iterations", not "the worst case"**, and
   the iteration count must be recorded in `conditions.json`.
3. **Initialisation bias.** The context block (~968 tokens × layers × 2) dwarfs the 1600-entry state block, so
   random joint initialisation puts essentially all unit norm in the context and converges to `sup‖H_cc[w,w]‖`,
   never seeing the state block. Given §1.3's regime, the iteration **must be restarted from both a state-dominated
   and a context-dominated initialisation** and the larger value kept. It must also **mask padded tokens**
   (`directional_flow_constants` does at `curvature.py:91-93`; `uniform_flow_constants` does not at `:194, 203`),
   or unmasked padding eats joint norm budget belonging to the state block.

It is perturbation-independent, so it runs once per frame, not once per size.

Three implementation constraints on the joint power iteration:

1. **Initialisation bias.** The context block (~968 tokens × layers × 2) dwarfs the 1600-entry state block, so
   random joint initialisation puts essentially all unit norm in the context and the method — explicitly "a local
   maximum, approached from below" (`curvature.py:17`) — converges to `sup‖H_cc[w,w]‖` and never sees the state
   block. Given §1.3 predicts exactly that regime, the iteration **must be restarted from both a state-dominated
   and a context-dominated initialisation** and the larger value kept.
2. **Padded-token masking.** `directional_flow_constants` masks with `keep = c.pad[0].bool()` (`curvature.py:91-93`)
   but `uniform_flow_constants` does not (`curvature.py:194, 203`). Harmless today; load-bearing here, because
   unmasked padding eats joint norm budget that belongs to the state block, and eq. 48's `‖Δc‖` is the *masked*
   `valid_norm`. **The joint iteration must mask.**
3. **It is perturbation-independent**, so it runs once per frame, not once per size.

Every row feeds the *same* envelope and T3 of §1.4 (except `B_draft14`, which keeps draft 14's), so the comparison
is a comparison of `B`.

### 3.4 The two figures, one run

The run sweeps `‖Δo‖ ∈ {0.01, 0.05, 0.2, 1, 5, 20}` for `ray_brightness` on `spatial_t0_step20`, and at each size and each
`p` computes `B(p, ‖Δo‖, k)` for every flow step `k`. That single array gives both views, matching the naming
convention already in the repo (`plot_observation` = ‖Δo‖ axis; `bound_flow_steps` = flow-step axis):

- `appendix/direction_sets.pdf` — x = flow step `k`, at a couple of fixed `‖Δo‖`. Curves: `B(p)` for each `p`,
  plus `B_draft14`, `B_ball`, `B_dir` and measured `W₂(P_k, Q_k)` — **all as separate curves on one axis, no
  ratios.** Shows *where along the flow* the worst-case bounds run away and the directional ones do not.
- `appendix/direction_sets_observation.pdf` — x = `‖Δo‖` at `k = N`, same curve set.

### 3.5 What this figure may and may not claim

The direction sets of §3.2 are built from the **test frame's own realized `δ_k` ensemble**. That is deliberate —
the question being answered is "how much of the ball's looseness is directional slack?", and answering it needs the
directions the perturbation actually excites. But it means this figure is a **diagnostic, not a bound**: the `B`
curves under `M̂_k(p)` are not a priori quantities at this frame, and the figure's caption and the paper text must
say so. The a priori constant is the calibrated one of §6.1; this figure motivates it, it does not certify it.

The only curve here that is a priori at the test frame is the ball reference — draft 14's constant.

### 3.6 Gate

**The gate is "is the gap material", not "is the sign right"** — the sign is forced by set inclusion (§3.3). Pass
means `B_ball / B_dir` is orders of magnitude, with `B(p)` interpolating usefully; fail means they coincide and the
directional apparatus is not worth its complexity.

**Do not expect the directional curves to "track W₂".** `STATUS.md`'s table for `spatial_t0_step20` brightness has
the backbone term alone at 3.5e-2 against `W₂ = 1.4e-3` (**25×**) at `‖Δo‖ = 1`, and 0.91 against 6.9e-3 (**132×**)
at `‖Δo‖ = 5`. Killing the flow term makes `B` *finite* out there, not *tight* — the remaining gap is the `T2`
backbone term, which this experiment does not touch. The criterion is therefore: **finite where `B_ball` is
infinite, and `B/W₂` no worse than the `M = 0` prediction.** A gate phrased as "tracks W₂" would fail for a reason
unrelated to the constant.

**Run it on a second frame.** §1.3 is a single-frame reading, and `STATUS.md` warns three separate times against
those ("Treat any number from one frame as a hypothesis"). `spatial_t0_step20` is the best-conditioned frame in the
study (n_eff 407 vs 1–4 for the pre-grasp frames), i.e. the frame most likely to pass. `object_t2_step25` already
has every input on disk, so the second run is nearly free. See §12 for why this matters more than it looks.

Cost: the SVD is free; the probes are `n_dirs × |S| × N × ceil(draws/batch)` nested jvps per size. Calibrating
against `run_curvature` (~2 min per direction at 64 draws ≈ 240 batched nested jvps) gives ~0.3–0.4 s each, so
`20 × 5 × 10 × 2 = 2,000` per size × 6 sizes ≈ **1.2–1.5 h** on the RTX 5090, plus the `--full-state` re-run of
§3.1 (minutes) and one joint power iteration per frame (~5 min, not per size).

That estimate holds **only if the energy sets are computed as one pass over the `p_min` direction set with a
running max**, exploiting the nesting property §10.3 tests. Eight independent passes would be ~8× the cost.
Note also that with `m = 16` draws the SVD has at most 16 nonzero singular values, so `p → 0` retains ≤ 16
directions, not 1600 — the 32-direction cap of §3.2 is never reached at this draw count.

### 3.6b Measured cost model

Profiled on the RTX 5090 at `spatial_t0_step20`, so the settings below are measurements, not estimates:

| | |
|---|---|
| one `hessian_response` (forward-over-forward) | **249 ms** at batch 16, 214 ms at batch 4 |
| one plain velocity evaluation | 20 ms at batch 8, 32 ms at batch 16 |
| `shifted_context` (`c + s*dc`, a full K/V cache) | 1.1 ms — negligible |

Two things this ruled out, both of which looked like the obvious culprit first:

* **It is not the context shift.** At 1.1 ms against 249 ms, hoisting the `s` loop outside the batch loop saves
  nothing. The shift can stay in the inner loop where it reads most clearly.
* **It is not the attention backend.** `MATH`, `EFFICIENT`, `FLASH` and the default all return byte-identical
  responses in 249 +/- 3 ms, i.e. the `sdpa_kernel` context is not taking effect on this model at all. There is no
  faster kernel to switch to.

The cost is dominated by **fixed** per-call overhead (214 ms at batch 4 vs 249 ms at batch 16, so 53.6 vs 15.5 ms
per draw), which means batching is the one real lever and the total is

    conditions x flow steps x ceil(draws / batch) x |S| x 249 ms

| conditions | draws | batch | \|S\| | calls | minutes |
|---|---|---|---|---|---|
| 42 | 64 | 16 | 9 | 15,120 | 63 |
| 42 | 16 | 16 | 9 | 3,780 | 16 |
| **42** | **16** | **16** | **5** | **2,100** | **8.7** |
| 18 | 16 | 16 | 5 | 900 | 3.7 |

plus ~2 min for the ball (16 draws, batch 4). **Defaults are the bolded row.** The draw count is the cheapest
saving: the constant enters eq. 41 inside the expectation over `z_0` and is reduced by a max, so it needs far
fewer draws than the 512-draw first-order term. Raising `|S|` tightens the max and costs linearly.

### 3.7 Script and its inputs

`scripts/run_direction_sanity.py` writes **raw `M` arrays only**; `collect_figure_data` assembles `B`. This keeps
the repo's existing GPU-script → collector split, and matters because assembling `B` needs a full `record` dict
(`norms`, `step_norms`, `forcing_norm`, `first_order_norm`, `dc_hat_norm`, `h`) that only the collector has.

Inputs (all must already exist for the frame): `run_flow_steps --full-state` (§3.1), `run_operator_norms
--per-step`, `run_apriori`, `run_curvature`. The script takes `--clean`, `--set` and `--directions` like
`run_curvature.py` does.

Output `results/<model>/<frame>/direction_sets/`: per size `M_ball [N, draws]`, `M_p_<p> [N, draws]`,
`M_dir [N, draws]`, and `conditions.json` carrying `‖Δo‖`, `‖Δc‖`, retained direction counts per `p`, the energy
spectrum, the `s` grid and the direction cap.

The `‖Δo‖` grid is a **new named set in `conditions.py`** (`SETS["direction_sanity"]`), not a hard-coded list —
`RAY_NORMS` has 36 sizes and `COARSE_SIZES` 20, neither of which is the 6 this needs.

---

## 4. The math rewrite

`robustness_bound/flow_deviation.py`.

### 4.1 Removed

`curvature_ratios`, `violations`, `TOLERANCE`, `residual_channels`, and the four-name `CONSTANTS` tuple. These are
draft 14's a posteriori apparatus (eq. 56 ratios, the three-way residual split); draft 15 §4.4 replaces them.

### 4.2 Changed

```python
CONSTANTS = ("M_flow", "M_VLM")

def envelope(record, refined=False):
    """r_k of eq. 40 (refined=False, the headline) or the refined form of §1.5."""
    # curvature term, both forms:
    #     h/2 * M_flow[k] * (r_k**2 + rho_c**2)
    # replacing draft 14's  h/2 * (zz*r**2 + 2*zc*r*rho + cc*rho**2)

def flow_slack(record, step=None, refined=False):
    """T3 of eq. 41:  (h/2)·(E[(Σ_ℓ τ_ℓ·M_flow[ℓ]·(r_ℓ² + ρ_c²))²])^{1/2}"""
```

`per_step_draw` keeps its contract (scalar / `[N]` / `[N, draws]` → `[N, draws]`) and is now called for one name.
`context_slack` (T2) and `bound` are unchanged. The default of `refined` flips to `False`, since eq. 40 is now the
headline.

`M_flow` accepts a scalar, a per-step vector (what §13's deferred calibration would produce: `[N]`), or a per-step-and-draw array (what
the sanity check and the a posteriori check produce). The per-draw case is valid because the residual bound of
eq. 49 holds pointwise per draw, inside the expectation over `z_0`.

### 4.3 Kept unchanged

`rms`, `forcing`, `first_order_trajectory`, `one_step_residual`, `jacobian_products`, `step_statistics`,
`step_operators`, `n_eff`, `rms_interval`, `prediction_error`.

`has_slack_inputs` keeps its body but its `refined=True` default **flips to `False`** alongside `envelope` and
`flow_slack`. No external caller exists today (only `context_slack:219` and `flow_slack:234`, both passing
`refined` explicitly), so this changes nothing now — it just stops the next caller inheriting a stale default.

Verified needing **no** change: `per_step_draw` (`flow_deviation.py:117-125`) already handles scalar, `[N]` and
`[N, draws]` and broadcasts each to `(N, draws)`, which is exactly §4.2's three accepted shapes — calling it for
one name instead of three is a one-line edit at `:174` and `:239`. `step_operators` and `context_slack` depend only
on kept keys.

---

## 5. Directional curvature

`frame_analysis/curvature.py` — `directional_flow_constants` is rewritten; `vlm_curvature` gains the segment sup;
`uniform_flow_constants` is rewritten to the joint space (§3.3). `hessian_response` is unchanged and already
supports a joint tangent `(dz, dc)`.

```python
def joint_flow_curvature(policy, c_base, z, delta, dc, s_grid):
    """M_{k,v_k} of eq. 38, [N, draws].

    `c_base` is the BASE context and `dc` SHIFTS it: at interpolation point s the response is evaluated at
    x_k + s*Delta x_k, i.e. state z_k + s*delta_k AND context c_base + s*dc, the latter built as
    c_base.with_tensors(tuple(t + s*d for t, d in zip(c_base.tensors, dc))). `dc` is not merely a tangent.
    Build one shifted Context per s inside the loop; do not materialise all five (each is a full K/V cache at
    the batch size). Getting this wrong evaluates at s = 0 only and silently makes the max over s a no-op.

    ||Delta c|| in eq. 48 is the MASKED valid-token norm (curvature.valid_norm), not the raw tensor norm, or
    the joint mixing is wrong by whatever the padded tokens contribute.

    v_k = [delta_k; Delta c]/||Delta x_k||, ||Delta x_k||^2 = ||delta_k||^2 + ||Delta c||^2 (eq. 48).
    One nested jvp per (k, draw, s). Returns [N, draws], and also the full-state ||delta_hat_k|| of row 0
    (see below).
    """

def vlm_curvature_segment(policy, o, delta_o, c1, s_grid, eps_ladder=...):
    """M^VLM_{v_o} of eq. 36: max over s in s_grid of the eps-ladder central difference of the backbone's jvp at
    the base point o + s*delta_o. At s_grid = (0,) this is exactly today's clean-point value, so the existing
    validation carries over; the max over s is the new part.

    NOT scale-free in the direction: the base points depend on ||Delta o||.
    """
```

**`first_order_norm` must keep a producer.** `directional_flow_constants` currently returns it alongside the three
constants (`curvature.py:94,107`), `run_curvature.py:143` writes it, `collect_figure_data.py:243` reads it, and
`flow_deviation.envelope` uses it as the `refined` drive (`flow_deviation.py:175`). If the rewrite drops it, the
failure is **silent**: `has_slack_inputs` uses `.get`, returns `False`, and `flow_slack(refined=True)` returns
`0.0`, so `B_refined` would quietly equal the bare first-order term. The rewritten `joint_flow_curvature` keeps
returning the full-state row-0 norm (`run_apriori.forcing_norms(...)[1]` already computes the same quantity and is
the alternative home).

**The `scaled` unit-direction cache no longer covers `M^VLM`.** `run_curvature.py:130-140` computes a ray or patch
direction once at unit length and multiplies by `cond["level"]`, justified because everything was scale-free in the
direction. That is still true of the linear row-0 quantities and of `joint_flow_curvature`'s direction, but **false
for `vlm_curvature_segment`**, whose base points `o + sΔo` depend on `‖Δo‖`. Leaving the `units[key]` cache in
place would reuse a sup taken over the *unit-length* segment at every size — silently wrong above `‖Δo‖ = 1`.
`M^VLM` must be recomputed per size.

Cost of that: `vlm_curvature` does 12 backbone jvps per direction; `|S| = 5` makes it 60, and the cache that
reduced ~179 conditions to ~60 computed rows no longer applies to the VLM term. For the ray families at 36 sizes
each this is roughly a 36× increase on the VLM part of `run_curvature` — **hours, not minutes**. Mitigation for
this pass: compute `M^VLM` at the segment sup only for the conditions the rendered figures use, and keep `s = 0`
(today's value) elsewhere, recording which is which in `conditions.json`.

Also: `curvature.vlm_curvature`'s `at(eps)` applies **no clip to [-1, 1]**, so sweeping the base point along
`o + sΔo` at large sizes probes outside the valid image range. The segment version must clip, and record when it did.

`STATUS.md` records that the ε ladder converges at the clean point (yaw 262 for ε ≤ 0.03, worst patch 3900,
brightness 0.058) and agrees with the a posteriori `2‖e_c‖/‖Δo‖²` to a few percent on every ray. The ladder and
Richardson scheme are therefore kept as the second-derivative estimator at each base point; only the base point
sweeps.

---

## 6. The a posteriori checks

### 6.1 No calibration stage in this pass

**Author decision, 2026-09-22:** the held-out offline calibration dataset is **dropped from this pass**. Every
constant is computed on the current frame's own directions (§3.3). Getting the code correct comes first; the
offline dataset is §13's TODO.

What this removes, and what it buys:

- No `scripts/run_curvature_calibration.py`, no `select_frames.py` runs, no six new committed frame `.npz` files,
  no `results/calibration_constants/`, no `M̂^cal_k` symbol, no frame-selection rule to freeze.
- Reviewer 3's DB1 dissolves: with no transfer there is no gap between eq. 60 and what the code does, and §4.2's
  "uses only the clean observation, the known image perturbation, and quantities computed along the clean flow
  trajectory" needs no rewrite.
- Reviewer 3's DB3 (16 draws cannot see the tail, argmax draws lie outside a small window) and DB5 (timestep
  selection can move a max by six orders) were both risks *of the calibration*. They go with it.
- **What is given up:** nothing in this pass is an a priori constant at the test frame. `M̂_k(p)` and `M̂_k^dir`
  are built from the realized perturbed trajectory, so every `B` in §3 is a **diagnostic**, not a certificate.
  §3.5 already says so; with no calibration stage, that caveat now covers the whole pass and the paper must not
  claim otherwise until §13 lands.

`M^VLM_{v_o}` is per-condition at the current frame either way, per D4 — unaffected.

### 6.2 A posteriori — `frame_analysis/aposteriori.py`, `scripts/run_aposteriori.py`

Replaces `flow_residuals.py`. Draft 15 §4.4 and A.2 specify exactly two checks, and for each one both the
Wasserstein bound and the probabilistic bound are recomputed.

| check | quantity | recompute |
|---|---|---|
| **Context linearization** (A.2, eq. 66–67) | exact `Δc = VLM(o′) − VLM(o)` in place of `J_VLM Δo` — see the four substitutions below | `B` and `Q(A_c)` |
| **Curvature estimation** (A.2, eq. 65) | `M̂^post_{k,v_k} = max_{s∈S}‖∇²u_{t_k}(x_k + sΔx_k)[v_k, v_k]‖₂` at the **test** frame along the realized `Δx_k`, against the prespecified `M̂_k` of §6.1 | `B` and `Q(A_c)` |

**Check 1 substitutes `ε_c → 0` in all four places it appears, not just T2.** `ε_c = ½M^VLM‖Δo‖²` is the VLM
linearization remainder; once `Δc` is exact that remainder does not exist, so leaving it anywhere is incoherent:

| # | place | a priori | check 1 |
|---|---|---|---|
| 1 | T1's forcing | `Σ_ℓ T_{k,ℓ+1} J^c_ℓ J_VLM Δo` | `Σ_ℓ T_{k,ℓ+1} J^c_ℓ Δc` |
| 2 | T2 | `½M^VLM‖Δo‖²·rms(σ)` | omitted entirely |
| 3 | `ρ_c` (eq. 39) | `‖J_VLM Δo‖ + ε_c` | `‖Δc‖` exactly |
| 4 | envelope drive (eq. 40) | `‖J^c_k J_VLM Δo‖ + ε_c‖J^c_k‖_op` | `‖J^c_k Δc‖` |

(3) and (4) matter numerically: `ρ_c` enters T3 and the envelope *squared*, and `M^VLM` reaches ~3900 on the worst
patch, so `ε_c` can exceed `‖Δc‖`.

The current code already implements all four correctly — `collect_figure_data` builds the check-1 record as
`{**record, "constants": {..., "M_VLM": 0.0}, "dc_hat_norm": m["dc_fro"]}` with row 1's exact forcing as the drive.
Setting `M_VLM = 0` zeroes `ε_c`, which discharges (2), (3) and (4) at once. The rework must preserve that, not
reintroduce a hybrid.

**Check 1 must also report the `M^VLM` refutation ratio.** Draft 14's `curvature_ratios`/`violations` produced the
single strongest negative result in the whole record: `STATUS.md` logs the patch directions exceeding the
ladder-estimated `M_VLM` by **×4–45 from ‖Δo‖ = 0.01**. Draft 15's two checks as written contain **no test of
`M^VLM_{v_o}` at all** — check 1 omits T2 without ever comparing against it, and check 2 covers `M_flow` only. So
deleting the old apparatus would silently retire the one test that ever fired.

It is free to restore inside check 1, which already forms the exact numerator:

```
2‖Δc − J_VLM Δo‖₂ / ‖Δo‖₂²      against      M̂^VLM_{v_o}
```

Report it per condition and carry it as a third panel of the `aposteriori` figure. This stays within draft 15's two
checks — it *is* "how much conservatism is introduced by approximating the context displacement", measured on the
constant rather than on `B`.

**Check 2's draw count must match §3's, on the same draw indices.** `run_flow_steps` uses the first `--n`
draws of a fixed seed-2 stream, so the draws are the *same z₀ vectors* everywhere. A 64- or 512-draw max at the
frame against a smaller max elsewhere is biased toward refutation by construction. Fix every max in this pass to
**64 draws, identical indices**, and state the choice.

Check 2 otherwise reuses `joint_flow_curvature` with the frame's realized `δ_k` — the same function §3 uses,
compared against §3's `M̂_k(p)` rather than against a transferred constant.

`scripts/run_context_error.py` survives: it already produces the exact `Δc` and the exact forcing under `--clean`,
which is check 1's input. Draft 14's `exact_B` path in `collect_figure_data` becomes check 1.

These are diagnostic, not prospective guarantees (draft 15, lines 767–770). Docstrings must say so.

---

## 7. Figures

Rendered for `spatial_t0_step20` only in this pass.

**Kept** (need only the new constants plugged in): `perturbation_scaling_observation`,
`perturbation_scaling_observation_prediction`, `bound_flow_steps_{0.01,0.05}`,
`probability_mass_{0.7,0.8,0.95}`, `appendix/region_pc_plane`,
`appendix/cloud_geometry_{brightness,wrist}` (already typeset as the draft's Figures 1 and 2),
`perturbation_examples`, `appendix/perturbation_examples_appendix`, `appendix/patch_heatmaps`.

**New**:

- `aposteriori.pdf` (§5.3) — left panel: `B` with exact `Δc` vs `B` with `J_VLM Δo`; right panel: `M̂^post_k` vs
  `M̂_k` per flow step; bottom row: `Q(A_c)` under each against the empirical `Q̂(A_c)`.
- `appendix/direction_sets.pdf` and `appendix/direction_sets_observation.pdf` (§3.4).

**Also kept** — the appendix repeats of kept figures for `APPENDIX_SCALE`, which the current `make_figures` emits
and my earlier draft listed neither way: `appendix/perturbation_scaling_observation_appendix`,
`appendix/bound_flow_steps_appendix_{0.01,0.05}`, `appendix/probability_mass_appendix_0.95`.

**Kept on reviewer 3's argument** (author, 2026-09-22 — reversing my earlier proposal to drop them):

- **`bound_ratio` — promoted to a MAIN figure** (author, 2026-09-22), not appendix. The only figure plotting
  `B/W₂` directly with reference lines at 1 and 10. D8's "separate curves, not ratios" applies to the *flow-step*
  axis; keeping only absolute-scale views would make the bound look tighter than it is.

  **Y axis stays log; only the tick formatter changes.** The author asked whether log makes the result look worse
  and for a linear variant. Both were rendered from the existing data and the answer is the reverse: the
  measured-Δc ratios span 1.001–1.60 (brightness), 1.002–**7.88** (pixel noise), 1.000–**6.89** (contrast),
  1.000–3.10 (zoom), 1.001–2.99 (blur), 1.000–2.00 (saturation). On a linear 0–100 axis all six collapse onto the
  baseline and "tight to 0.1%" is indistinguishable from "8× loose" — **linear makes the bound look better than it
  is.** The interesting band 1–10 is 10% of a linear 0–100 axis and 50% of the log one.

  Also: `B ≥ W₂` by Minkowski, so the ratio floor is **1, not 0** — a `0` tick is unreachable, and 1 is already
  the "tight" reference line. The change is `ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))`
  so the ticks read `1 10 100` rather than `10⁰ 10¹ 10²`. Keep `set_yscale("log")`, `ylim(0.5, 300)`,
  `yticks([1, 10, 100])` as they are.
- `first_order_ablation` (+ `_appendix`) — I wrongly called `aposteriori` a replacement. It is not: this plots
  *prediction vs measured truth* (`rms‖S(δ̂_N − δ_N)‖ / rms‖Sδ_N‖`) across four nested first-order rows, whereas
  `aposteriori` plots *bound vs bound*. The paper's headline position — that the first-order term converges to the
  measured deviation as `‖Δo‖ → 0` — rests on the first kind of figure. It is also the natural home for the
  restored `M^VLM` refutation ratio of §6.2.

**Dropped**: `flow_steps`, `perturbation_scaling` (the physical-units view), `perturbation_scaling_context`,
`flow_fields`.

Edits required in `make_figures.py`: `:60` (`perturbation_scaling.plot`), `:62` (`perturbation_scaling_context`),
`:71` (`flow_steps`), `:73` (`flow_fields`), plus the two new figures. `:49, :58` (`first_order_ablation`) and
`:70` (`plot_ratio`) now stay.

Note the physical-units view is the one that showed the smallest 8-bit change sits at `‖Δo‖ ≈ 4–10`, where the
bound had diverged. Dropping it is defensible only because draft 15 is expected to be finite there; if §3 shows it
is still ∼130× loose at those sizes, reconsider.

Both new figures go through the `dataviz` skill before rendering.

## 8. Deleted code

| path | why |
|---|---|
| `frame_analysis/flow_residuals.py`, `scripts/run_flow_residuals.py` | the three-way residual split is not in draft 15 |
| `plotting/residual_split.py`, `plotting/residual_channels.py` | same |
| `frame_analysis/state_gain.py`, `scripts/run_state_gain.py`, `plotting/state_gain.py` | not in draft 15 |
| `plotting/first_order_ablation.py` | replaced by `aposteriori.py` |
| `flow_deviation`: `curvature_ratios`, `violations`, `TOLERANCE`, `residual_channels` | draft 14's a posteriori apparatus |
| `collect_figure_data`: `collect_flow_residuals`, `condition_violations`, `residual_ratios`, `collect_flow_steps`'s dead `residuals=` parameter and its validation block, the `state_gain.npz` block | same |
| `plotting/style.py: violated()` | reads the removed `violations` key and names `M_zz/M_zc/M_cc`; already called from nowhere, so it is dead code either way |

`curvature.uniform_flow_constants` is **not** deleted — see §3.3. Both the existing three-block form
(for `B_draft14`) and a new joint form (for `B_ball`) are kept.

**Callers that break and are easy to miss** — every one verified by grep against the current tree:

| site | breakage |
|---|---|
| `reproduce.sh:23,24` and `reproduce_frames.sh:33,34` | invoke `run_flow_residuals` and `run_state_gain`; both use `set -euo pipefail`, so **the pipeline aborts**. Both scripts also need the new stages added: `run_flow_steps --full-state`, `run_direction_sanity`, `run_aposteriori` |
| `README.md:113-114` | documents both deleted stages in the cost table |
| `scripts/make_summary.py:15` | `from ..plotting import state_gain, summary_frames` — an **unconditional import**, so `ImportError` on every run. The data is guarded by `.exists()` at `:33,39`; the import is not |
| `plotting/summary_frames.py:200` | `end = broke["channels"][-1]` — a direct subscript, not `.get`, on the removed `channels` key. `tables(...)` is called unconditionally from `make_summary.py:35` |
| `plotting/summary_frames.py:209` | `from .state_gain import gain_n_eff` (deferred import) |
| `tests/test_slack.py:7,9,12` | imports `CONSTANTS`, `curvature_ratios`, `violations` |
| `tests/test_flow_diagnostics.py:9` | imports `residual_channels`; used at `:63,72,111,116`. **Four tests fail at collection** |
| `tests/test_curvature.py:49-62,81-83` | asserts the old `M_zz/M_zc/M_cc` keys and `uniform_flow_constants`' three returns. It is `gpu`+`sim`+`slow`, so a CPU run will **not** catch this |

My earlier draft named `tests/test_flow_deviation.py` here. That was wrong — it imports only
`first_order_trajectory, jacobian_products, one_step_residual, rms`, all of which §4.3 keeps. It needs no change.

`ruff` selects `F` (`pyproject.toml:58`), so the import-level half of these is caught automatically; the
`summary_frames.py:200` subscript is not.

**Orphaned by §7's figure drops** (delete or keep deliberately, but say which): `plotting/flow_fields.py`,
`plotting/perturbation_scaling_context.py`, `plotting/flow_steps.py`. `plotting/residual_split.py` and
`plotting/residual_channels.py` are *already* orphaned from `make_figures.py`, so deleting them costs nothing.

## 9. Schema changes

`collect_figure_data` → `flow_steps.json`:

- `constants` block: `{"M_flow": ..., "M_VLM": ...}` replacing `{"M_zz", "M_zc", "M_cc", "M_VLM"}`; the `source`
  string records the direction set, the `s` grid, the `p` threshold, the power-iteration count for the ball, and
  that eq. 60 is an estimate of the envelope, not a certified sup — and that nothing in this pass is a priori.
- per condition: `B_refined` replaces `B_eq46`; `violations` is removed; `channels` is removed; a new
  `aposteriori` block holds the two checks of §6.2.
- `flow_residuals.json` and `state_gain.npz` are no longer produced. Add both to the stale-file cleanup list at
  `collect_figure_data.py:510-511` so old outputs do not linger and feed `make_summary`.

**`B_exact_context` stays where it is.** It is tempting to move it into the new `aposteriori` block, but three
kept figures read it through `.get`, so relocating it would **drop curves with no error**:

| consumer | key |
|---|---|
| `plotting/bound_flow_steps.py:81-82, 99-101` | the measured-Δc curve and its legend entry |
| `plotting/perturbation_scaling.py:97, 209-216` | same curve on the observation axis |
| `plotting/probability_mass.py:105, 119` | via `mass` rows' `bound_exact_context` (`collect_figure_data.py:436`) |

So `B_exact_context`, `B_exact_context_steps` and `exact_context_resolved` keep their current home in the `bound`
block, and the `aposteriori` block **references** them rather than owning them.

Verified free to change: the top-level `constants` block is read by **nothing** (every `plotting/*.py`,
`make_figures.py` and `make_summary.py` read only `conditions`, `floor`, `floors`); `B_eq46` is written but never
read; `violations` is read only by the uncalled `style.violated()`; `uniform.npz` has no consumer at all, and
`run_curvature.py:89-91` iterates the returned dict generically, so changing `uniform_flow_constants`' return
survives the script unmodified.

## 10. Testing

TDD throughout; the numpy recursions in `flow_deviation` stay the tested reference of the identities.

1. `test_slack.py` rewritten: eq. 40 and the refined envelope against hand-computed small cases; `flow_slack`
   against a direct `Σ_ℓ` evaluation; the refined envelope is never above eq. 40's for random non-negative inputs.
2. `test_curvature.py` rewritten: the joint response reduces to `H_zz[v,v]` when the context block of the tangent
   is zero and to `H_cc[w,w]` when the state block is; a finite-difference check of `joint_flow_curvature` on a
   small analytic velocity field; `vlm_curvature_segment` at `s_grid = (0,)` equals today's `vlm_curvature`.
3. New `test_direction_sets.py`: the energy shares sum to 1; higher `p` retains a subset of what lower `p`
   retains; `p → 0` retains every direction with nonzero singular value; a set of one direction reproduces the
   realized-direction constant when that direction is the realized one.
3b. **New `test_executed_indexing.py` — the §3.1b invariant.** Assert that selecting the executed coordinates of a
   `[50, 32]` state yields the **strided** index set `{i*32 + j : i < 50, j < 7}` and *not* the contiguous prefix
   `[:350]`; that `operator_norms.select`'s `S^T e_i` unravel (`idx // ACTION_DIM, idx % ACTION_DIM`) round-trips;
   and that a flatten→slice→reshape helper used by the new modules agrees with `x[..., :ACTION_DIM]`. Build the
   fixture so the wrong slice gives a *different* answer (distinct values per coordinate), or the test passes
   vacuously on zeros.
4. New `test_aposteriori.py`: check 2 with `M̂^post = M̂_k` reproduces the a priori `B` exactly. For check 1 the
   criterion is **not** "a priori `B` minus T2" — under the full `ε_c → 0` substitution the envelope also loses
   `ε_c‖J^c_k‖_op` and `ρ_c` loses its `ε_c`, so `B_check1 < B_apriori − T2` strictly whenever `ε_c > 0`, even when
   the injected `Δc` happens to equal `J_VLM Δo`. The test asserts instead: (a) injecting `Δc = J_VLM Δo` **and**
   `M^VLM = 0` reproduces `B_apriori` with T2 dropped; (b) with `M^VLM > 0`, `B_check1` is strictly below that.
   This is the test that stops a hybrid from being baked in.
5. `tests/test_flow_diagnostics.py` — imports `residual_channels` at `:9` and uses it at `:63, 72, 111, 116`.
   Four tests fail at collection unless those cases are removed. My earlier draft missed this file entirely.
6. `tests/migration/test_bound_numbers.py` needs **no** change: it imports only `bound, forcing, step_statistics`
   and compares W₂ / `paired_rms` / `step_statistics` against stored JSON — it touches no curvature constant. If
   drift-catching on the new constants is wanted, that is a **new** test with its own stored reference, not an
   edit here. (My earlier draft mischaracterised this file.)

Baseline to preserve: **108 CPU tests pass today** (`pytest tests/ --ignore=tests/test_vlm_jvp.py`, 6m33s).
Existing GPU tests (`test_vlm_jvp.py`) must still pass. `ruff` clean.

Note `tests/test_curvature.py` is marked `gpu`+`sim`+`slow`, so a CPU-only run will **not** catch a break in the
rewritten curvature functions. It must be run explicitly on the GPU before the calibration stage.

## 11. Order of work

0. **`run_flow_steps --full-state`** (§3.1) — the prerequisite nothing else can proceed without.
1. **The direction-set experiment** (§3) on `spatial_t0_step20`, then on `object_t2_step25` — gate on the
   `B_ball / B_dir` gap being material (§3.6).
2. `flow_deviation` rewrite + tests (§4, §10), including the caller sweep of §8 and the §3.1b indexing test.
3. A posteriori module + run (§6.2).
4. `collect_figure_data` schema (§9), `make_figures` list (§7), `dataviz` for the two new figures.
5. Re-render `spatial_t0_step20` only. Other frames, the remaining four families and the offline calibration
   dataset (§13) follow in later passes.

Steps 0–1 are the gate. Nothing from step 2 onward starts until §3 reproduces §1.3 on **both** frames — if it
does not, the constant structure, not the plumbing, is what needs rethinking.

## 12. Open risks

- **The joint direction is almost entirely context** (§1.3), measured at 99.94% across all three families and
  invariant in `‖Δo‖`. So `M_{k,v_k} ≈ ‖H_cc[Δĉ,Δĉ]‖` and the flow term is effectively a context-curvature term.
  This is a correct consequence of eq. 38, not a bug, but the paper should say it, because it means the state
  curvature of the flow barely enters the bound at all.

- **The joint norm stacks two incommensurable spaces.** `‖Δx_k‖² = ‖δ_k‖² + ‖Δc‖²` adds a 1600-dim flow state to
  the Frobenius norm of the K/V tensors over 18 layers × 561 valid tokens. The relative weight of the two blocks —
  and hence the direction `v_k`, and hence `M_{k,v_k}` — is therefore set by an arbitrary choice of how the context
  is vectorized. Normalising `Δc` per token or per layer instead would change `v_k` and change the constant. The
  99.94% figure above is a consequence of that choice, not of the policy. The paper should state the convention
  explicitly (eq. 12's vectorized form) and acknowledge that eq. 38's constant is convention-dependent.
- **§1.3's premise holds at the median and inverts at the max.** Measured block shares of the joint constant at
  the *argmax* draw: `spatial_t0_step20`/brightness stays context-dominated (zz 0.04, cc 0.91), but
  `object_t2_step25`/brightness goes to **zz 0.98** and `object_t5_step40`/brightness to **zz 1.00**, with
  `M_joint` max/median = **1.16e6**. The `(‖δ‖/‖Δx‖)² ≈ 4e-7` weight is more than compensated by `M_zz` reaching
  87–655 on one draw while `M_cc` stays ~2e-6. Since every constant here is a **max over draws**, two of three
  measured frames put it exactly in the regime where §1.3's premise fails — and §1.2's counterexample stops being
  hypothetical. This is why §3.6 requires the second frame, and why `spatial_t0_step20` alone is not enough:
  it is the best-conditioned frame in the study (n_eff 407 vs 1–4 for the pre-grasp frames), i.e. the one most
  likely to pass.

- **Nothing in this pass is an a priori constant.** With the offline calibration deferred (§6.1), `M̂_k(p)` and
  `M̂_k^dir` are built from the realized perturbed trajectory at the frame being reported. Every `B` here is a
  diagnostic. The paper must not claim a prospective guarantee until §13 lands.

- **Eq. 60 is an estimate, not a certificate**, even once §13 lands. Max over a finite direction set and a finite
  `s` grid. Every docstring and the paper must say so; §6.2's check 2 is what keeps it honest.

- **`ε` in eq. 60.** Set to `‖Δx_k‖` so the probe spans the same segment the theory integrates over. This is
  realized information; the a-priori-legal radius, once §13 lands, is `sqrt(r_k² + ρ_c²)`, which is computable from
  clean-side quantities. Any other choice needs justifying in the paper.

## 13. Deferred — the offline calibration dataset

Dropped from this pass by the author on 2026-09-22 so the code can be made correct first. When it returns, the
design is already worked out and the objections are on record:

1. **Build `V̂_k` from held-out frames, transfer the state directions, not a scalar.** The padding-mask objection
   that motivated scalar transfer applies only to the *context* block; the **state** block is 50×32 = 1600-dim
   regardless of frame, so state directions transfer cleanly. Pair each with the test frame's own `Δĉ` (a priori,
   `= J_VLM Δo`) and evaluate at the test frame's own `x_k` with `ε = sqrt(r_k² + ρ_c²)`. That is **eq. 60 exactly
   as printed**, needs no paper edit, and keeps §4.2's a-priori claim true.
2. **Per suite, per family, max-reduced** — `libero_spatial` frames calibrate a `libero_spatial` constant.
3. **Freeze the frame-selection rule in writing before running `select_frames.py`.** A max is movable by six
   orders of magnitude through an unstated timestep choice (`M_joint` max spans 5.1e-6 → 2.41 across measured
   frames). Fix tasks, timestep, pre-grasp exclusion and draw indices up front, and record the per-frame,
   per-draw argmax in `provenance` so a reader can see whether one frame or one `z₀` set the max.
4. **Use ≥ 64 draws, with the same indices on both sides.** The draws are fixed `z₀` vectors, so the heavy tail is
   a property of `z₀`: at `object_t5_step40` draw 59 sets the max in 102 of 102 conditions and a 16-draw max
   undershoots the 64-draw max by a median of 38× and up to 216×.
5. **State the constant count.** A (suite × family × flow step) table is 6 families × 10 steps = 60 constants, not
   one number, and a deployer needs one table per (suite, family) pair.
6. `select_frames.py:61` writes into the package source tree (`package-data` in `pyproject.toml:47-48`), so
   held-out frames become committed `.npz` files.
