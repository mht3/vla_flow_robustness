"""How a context change c -> c' = c + Delta c propagates through the N Euler steps of the sampler.

Shared-noise runs z_k (context c) and z'_k (context c') start from the same z_0. With delta_k = z'_k - z_k and, at
the clean point (z_k, c), the state Jacobian J^z_k = d psi_k / dz and the context Jacobian J^c_k = d psi_k / dc,
the one-step recursion is

    delta_{k+1} = J^z_k delta_k + J^c_k Delta c + e_k.

With T_{k,j} = J^z_{k-1} ... J^z_j (T_{j,j} = I) and delta_0 = 0,

    delta_k = sum_l T_{k,l+1} J^c_l Delta c + sum_l T_{k,l+1} e_l,

and W2(P_k, Q_k) <= (E||first-order term||^2)^(1/2) + (E||sum_l T_{k,l+1} e_l||^2)^(1/2) (eq. 34). The first-order term is
the trajectory delta_hat_{k+1} = J^z_k delta_hat_k + J^c_k Delta c (delta_hat_0 = 0); frame_analysis/flow_steps also
measures two diagnostic variants that replace J^c_k Delta c by the exact forcing phi_k = psi_k(z_k | c') - psi_k(z_k | c)
and, in addition, J^z_k by the state Jacobian J^z'_k under c'.

The numpy recursions below (first_order_trajectory, one_step_residual, jacobian_products) are the tested reference
of these identities; on the policy each step is applied by torch.func.jvp. Arrays are indexed [k, draw, ...];
statistics are taken over draws.
"""

import numpy as np


def rms(x):
    """(E ||x||^2)^(1/2) over the leading (draw) axis."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(x.reshape(x.shape[0], -1) ** 2, axis=1))))


def forcing(v, v_prime, dt):
    """phi_k = psi_k(z_k | c') - psi_k(z_k | c) = dt [v(z_k | c') - v(z_k | c)], both at the clean states z_k."""
    return dt * (np.asarray(v_prime, dtype=np.float64) - np.asarray(v, dtype=np.float64))


def first_order_trajectory(jvp, drive):
    """delta_hat_0 = 0, delta_hat_{k+1} = J_k delta_hat_k + drive_k; jvp(k, x) applies J_k to x."""
    delta_hat = [np.zeros_like(drive[0])]
    for k in range(len(drive)):
        delta_hat.append(jvp(k, delta_hat[-1]) + drive[k])
    return np.stack(delta_hat)


def one_step_residual(delta, J_delta, drive):
    """e_k = delta_{k+1} - J_k delta_k - drive_k, for k = 0 .. N-1."""
    return delta[1:] - J_delta - drive


def jacobian_products(J):
    """T[k][j] = T_{k,j} = J_{k-1} ... J_j for 0 <= j <= k <= N (T_{j,j} = I), from matrices J[k]."""
    N, d = len(J), J[0].shape[0]
    T = [[None] * (N + 1) for _ in range(N + 1)]
    for j in range(N + 1):
        T[j][j] = np.eye(d)
        for k in range(j, N):
            T[k + 1][j] = J[k] @ T[k][j]
    return T


def step_statistics(delta, delta_hat, phi):
    """Per flow step k, as rms over draws: the true deviation, the first-order trajectory, the accumulated residual
    delta_k - delta_hat_k (sum_l T_{k,l+1} e_l for the exact-Delta-c row 1) and the exact forcing phi_k."""
    steps = []
    for k in range(len(delta)):
        s = {"k": k, "true": rms(delta[k]), "first_order": rms(delta_hat[k]),
             "residual": rms(delta[k] - delta_hat[k])}
        if k < len(phi):
            s["forcing"] = rms(phi[k])
        steps.append(s)
    return steps


CONSTANTS = ("M_zz", "M_zc", "M_cc", "M_VLM")

# Norms the a priori bound uses (Section 3 of the paper; no norm below is a Frobenius norm of a map):
#
#   ||Delta o||, ||Delta c||, ||Delta c-hat||, ||delta_k||, ||delta_hat_k||    l2 norms of the vectorized objects (eq. 12);
#       for the K/V tensors of the context this is the Frobenius norm of the tensors (record keys dc_*); flow states
#       are the FULL 50 x 32 state, the executed chunk enters only through S
#   ||J^z_k||_2, ||J^c_k||_2 (record["norms"]["a"], ["b"])         spectral norms, power iteration (from below)
#   tau_l = ||S T_{N,l+1}||_2, sigma = ||sum_l S T_{N,l+1} J^c_l||_2    spectral norms, exact SVD of the 70-row maps
#       (operator_norms.exact_norms) or power iteration (from below)
#   M_zz, M_zc, M_cc, M_VLM     the theorem's constants are operator norms of the Hessian bilinear maps,
#       ||H[v, w]||_2 <= M ||v||_2 ||w||_2, uniform over the neighbourhood. What the code puts in their place:
#       flavour (D) of frame_analysis/curvature, the norm of the Hessian response at the clean point along the one
#       direction pair the perturbation is known to take a priori (a directional value, not an operator norm: an
#       assumed local curvature, checked a posteriori by curvature_ratios, eq. 56); or flavour (U), a power-iteration
#       estimate of the sup over directions (from below). Neither certifies the uniform constants, and B is an
#       estimate of the bound wherever it is drawn.


def curvature_ratios(e_zz, e_cc, e_zc, delta, dc_norm, h, floor=1e-5):
    """The curvature each draw and flow step actually met (eq. 56 of the paper, a posteriori):

        2 ||e^zz_k|| / (h ||delta_k||^2),    ||e^zc_k|| / (h ||delta_k|| ||Delta c||),    2 ||e^cc_k|| / (h ||Delta c||^2)

    as arrays {"M_zz", "M_zc", "M_cc"} [N, draws], nan where the residual is under `floor` (float32 roundoff, where
    the ratio is noise over a vanishing denominator). These are segment averages of the directional curvature along
    the evaluated trajectories, NOT the uniform constants the theorem quantifies over: a ratio above the constant
    assumed a priori refutes the assumption (violations), one below it certifies nothing.
    """
    def norm(x):
        x = np.asarray(x, dtype=np.float64)
        return np.linalg.norm(x.reshape(*x.shape[:2], -1), axis=2)

    d = norm(delta)[: len(e_zz)]
    out = {}
    for name, e, scale in (("M_zz", e_zz, d**2 / 2), ("M_zc", e_zc, d * dc_norm),
                           ("M_cc", e_cc, np.full_like(d, dc_norm**2 / 2))):
        n = norm(e)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where((n > floor) & (scale > 0), n / (h * scale), np.nan)
    return out


def per_step_draw(M, name, N, draws):
    """A constant as an array [N, draws]: a scalar, a per-step vector [N] or a per-step-and-draw array as given.
    The theorem only ever uses the constant of the step (and draw) whose residual it bounds."""
    x = np.asarray(M[name], dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim == 2:
        x = x[:, :draws]
    return np.broadcast_to(x, (N, draws))


TOLERANCE = 0.1     # a ratio within 10% of its constant is not a refutation: the constants and the ratios each carry a few
                    # percent of numerical error (the eps ladder, float32 residuals)


def violations(ratios, constants, tolerance=TOLERANCE):
    """How often the a posteriori curvature of eq. 56 exceeded the constant assumed a priori (by more than
    `tolerance`) at the same flow step (and draw, for a per-draw constant): {"M_zz": {"exceeded", "pairs",
    "max_excess"}, ...} over the measurable (step, draw) pairs, max_excess the largest ratio / constant. Only an
    excess is informative: the ratios are segment averages, so staying under them never certifies the sup."""
    out = {}
    for name, x in ratios.items():
        if name not in constants:
            continue
        finite = np.isfinite(x)
        limit = per_step_draw(constants, name, *x.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = x[finite] / limit[finite]
        out[name] = {"exceeded": int(np.sum(excess > 1 + tolerance)), "pairs": int(finite.sum()),
                     "max_excess": float(excess.max()) if excess.size else None}
    return out


def envelope(record, refined=True):
    """r_k, the a priori envelope of ||delta_k|| per draw, from the record of a condition.

    With delta_k = delta_hat_k + eps_k, where delta_hat_k = sum_l T_{k,l+1} J^c_l J_VLM Delta o is row 0 (known a
    priori per draw, as a vector) and eps_k the error of that first-order trajectory, eq. 23 gives
    eps_{k+1} = J^z_k eps_k + J^c_k e_c + e_k with eps_0 = 0, ||e_c|| <= (M_VLM / 2) ||Delta o||^2 (eq. 43) and
    ||e_k|| bounded by eq. 41 at ||delta_k|| <= r_k, so by induction

        q_{k+1} = ||J^z_k|| q_k + (M_VLM / 2) ||Delta o||^2 ||J^c_k|| + (h / 2) (M_zz r_k^2 + 2 M_zc r_k rho_c + M_cc rho_c^2),
        r_k = ||delta_hat_k|| + q_k >= ||delta_k||,        q_0 = 0,

    with rho_c = ||J_VLM Delta o|| + (M_VLM / 2) ||Delta o||^2 >= ||Delta c|| (eq. 44). The known first-order part is
    carried exactly (record["first_order_norm"], per draw) and only the unknown eps_k passes through the operator
    norms: no norm is taken until Delta o has propagated, as in the first term of Theorem 1. Returns (r [N+1, draws],
    rho_c); the recursion is quadratic and a diverged envelope is inf, by design.

    `refined=False` is the form of eq. 46 of the paper's draft 14, which accumulates the first-order forcing
    ||J^c_k J_VLM Delta o|| (record["forcing_norm"]) through ||J^z_k|| as well: r_{k+1} = ||J^z_k|| r_k +
    ||J^c_k J_VLM Delta o|| + ...; it is never below the refined r_k and is kept as a reference (B_eq46).
    """
    M, norms, h = record["constants"], record["norms"], record["h"]
    N, draws = norms["a"].shape
    eps_c = float(M["M_VLM"]) / 2 * record["du_norm"] ** 2
    rho = record["dc_hat_norm"] + eps_c
    zz, zc, cc = (per_step_draw(M, name, N, draws) for name in ("M_zz", "M_zc", "M_cc"))
    drive = np.asarray(record["first_order_norm" if refined else "forcing_norm"], dtype=np.float64)
    if drive.shape[1] < draws:
        raise ValueError(f"the envelope has {draws} draws of operator norms but {drive.shape[1]} of its drive")

    def curve(rk):
        return h / 2 * (zz[k] * rk**2 + 2 * zc[k] * rk * rho + cc[k] * rho**2)

    r = []
    with np.errstate(over="ignore", invalid="ignore"):
        if refined:                                 # r_k = ||delta_hat_k|| + q_k, q the error's own envelope
            q = np.zeros(draws)
            for k in range(N):
                r.append(drive[k, :draws] + q)
                q = norms["a"][k] * q + norms["b"][k] * eps_c + curve(r[-1])
            r.append(drive[N, :draws] + q)
        else:                                       # eq. 46
            r.append(np.zeros(draws))
            for k in range(N):
                r.append(norms["a"][k] * r[-1] + drive[k, :draws] + norms["b"][k] * eps_c + curve(r[-1]))
    return np.array(r), float(rho)


def has_slack_inputs(record, refined=True):
    drive = "first_order_norm" if refined else "forcing_norm"
    return all(record.get(k) is not None for k in ("constants", "norms", drive, "dc_hat_norm"))


def step_operators(record, step):
    """(tau [l, draws], sigma [draws]) of the theorem at flow step `step` (None: the endpoint N) from record["norms"],
    or from record["step_norms"] of operator_norms.step_norms for an intermediate step."""
    if step is None or step == len(record["norms"]["a"]):
        return record["norms"]["tau"], record["norms"]["sigma"]
    return record["step_norms"]["tau"][step - 1, :step], record["step_norms"]["sigma"][step - 1]


def context_slack(record, step=None, refined=True):
    """The second term of the a priori bound at the executed chunk, for the endpoint k = N (or the same theorem at
    flow step `step`, with S the executed coordinates of z_k):

        eps_c (E ||sum_l S T_{N,l+1} J^c_l||_2^2)^(1/2),      eps_c = (M_VLM / 2) ||Delta o||^2,

    what using Delta c-hat = J_VLM Delta o in place of Delta c can cost. 0 when the record lacks its inputs (then B is
    the first-order prediction). sigma is the worst case over the directions e_c could take.
    """
    if not has_slack_inputs(record, refined) or step == 0:
        return 0.0
    eps_c = float(record["constants"]["M_VLM"]) / 2 * record["du_norm"] ** 2
    return float(eps_c * np.sqrt(np.mean(step_operators(record, step)[1] ** 2)))


def flow_slack(record, step=None, refined=True):
    """The third term of Theorem 1 (eq. 47) at the executed chunk, for the endpoint k = N (or at flow step `step`):

        (h / 2) (E (sum_l ||S T_{N,l+1}||_op (M_zz r_l^2 + 2 M_zc r_l rho_c + M_cc rho_c^2))^2)^(1/2),

    with the envelope r_l of `envelope` (refined, or eq. 46's form); the constants may be per step and per draw
    (inside the expectation over z_0, which is valid: the residual bound holds pointwise per draw). 0 when the
    record lacks its inputs.
    """
    if not has_slack_inputs(record, refined) or step == 0:
        return 0.0
    M, h = record["constants"], record["h"]
    r, rho = envelope(record, refined)
    N, draws = r.shape[0] - 1, r.shape[1]
    zz, zc, cc = (per_step_draw(M, name, N, draws) for name in ("M_zz", "M_zc", "M_cc"))
    curve = zz * r[:-1] ** 2 + 2 * zc * r[:-1] * rho + cc * rho**2                          # [N, draws]
    tau = step_operators(record, step)[0]
    with np.errstate(over="ignore", invalid="ignore"):
        return float(h / 2 * np.sqrt(np.mean(np.sum(tau * curve[: len(tau)], axis=0) ** 2)))


def bound(delta_hat_N, delta_N, w2):
    """B = first-order term + accumulated residual at the last step, and rho = B / W2 (>= 1 by Minkowski).

    This is an A-POSTERIORI quantity: the residual is measured as delta_N - delta_hat_N, which needs the perturbed
    flow trajectory, so B is not available before the perturbed observation is passed through the model and is not a
    certificate. The a-priori part is `first_order` alone, the term the paper's theorem bounds; turning it into a
    certificate needs a slack that upper-bounds the residual from clean-side quantities, which the theory does not
    yet supply.
    """
    first = rms(delta_hat_N)
    residual = rms(np.asarray(delta_N, dtype=np.float64) - delta_hat_N)
    B = first + residual
    return dict(w2=w2, first_order=first, residual=residual, B=B,
                rho=B / w2 if w2 > 0 else float("nan"),
                first_order_over_w2=first / w2 if w2 > 0 else float("nan"))


def n_eff(x):
    """Draws the rms of `x` effectively rests on: (sum w)^2 / sum w^2 for per-draw weights w_i = ||x_i||^2.

    n_eff = n when every draw contributes equally, and falls to O(1) when a few draws carry the second moment,
    which is when the rms stops being a meaningful summary of the cloud."""
    x = np.asarray(x, dtype=np.float64)
    w = (x.reshape(len(x), -1) ** 2).sum(1)
    total = (w**2).sum()
    return float(w.sum() ** 2 / total) if total > 0 else float("nan")     # an exactly zero term has no n_eff


def rms_interval(x, alpha=0.05, draws=2000, seed=0):
    """Bootstrap (1 - alpha) interval of rms(x) over draws, resampling the per-draw second moments."""
    x = np.asarray(x, dtype=np.float64)
    w = (x.reshape(len(x), -1) ** 2).sum(1)
    s = np.sqrt(np.random.default_rng(seed).choice(w, (draws, len(w))).mean(1))
    lo, hi = np.percentile(s, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def prediction_error(delta_hat_N, delta_N):
    """How well the first-order term predicts the measured deviation, beyond the rms ratio it is usually judged by.

    `rel` is the ratio of rms over draws, rms(delta_hat - delta) / rms(delta), which must vanish as ||Delta o|| -> 0
    wherever the linearization is valid; `rel_median` is the median of the per-draw ratios, which says the same thing
    without letting a couple of draws speak for the cloud, and the two part company exactly when `n_eff` is small.
    `corr` correlates the two per-draw magnitudes, so a large ratio with a small correlation means the term is not
    tracking individual draws at all. `n_eff` is that of the prediction and `n_eff_true` that of the measured
    deviation, while `n_eff_resid` is the one that governs `rel`, since `rel` is an rms of the error: a large
    `n_eff` with a small `n_eff_resid` is a `rel` that rests on a couple of draws however well sampled the
    prediction itself is.
    """
    d_hat, d = np.asarray(delta_hat_N, dtype=np.float64), np.asarray(delta_N, dtype=np.float64)
    lo, hi = rms_interval(d_hat)
    scale = rms(d)
    if scale == 0:                      # Delta o below the 8-bit step: o' is o, so both sides are exactly zero
        return dict(rel=float("nan"), rel_median=float("nan"), corr=float("nan"), n_eff=float("nan"),
                    n_eff_true=float("nan"), n_eff_resid=float("nan"), first_order_lo=lo, first_order_hi=hi)
    per_draw = np.linalg.norm(d_hat - d, axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-300)
    m_hat, m = np.linalg.norm(d_hat, axis=1), np.linalg.norm(d, axis=1)
    corr = float(np.corrcoef(m_hat, m)[0, 1]) if m_hat.std() > 0 and m.std() > 0 else float("nan")
    return dict(rel=rms(d_hat - d) / scale, rel_median=float(np.median(per_draw)), corr=corr,
                n_eff=n_eff(d_hat), n_eff_true=n_eff(d), n_eff_resid=n_eff(d_hat - d),
                first_order_lo=lo, first_order_hi=hi)


def residual_channels(delta, delta_hat_1, delta_hat_2, delta_hat_0=None):
    """Split the accumulated residual of the first-order term into the channels of the paper's Section 4.4.

    The nested first-order rows differ in one ingredient each, so their differences are the accumulated channels
    exactly, at every flow step k:

        delta_hat_1 - delta_hat_0 = sum_l T_{k,l+1} J^c_l e_c        the VLM linearization, e_c = Delta c - Delta c-hat
        delta_hat_2 - delta_hat_1 = sum_l T_{k,l+1} e^cc_l           context curvature, e^cc_l = phi_l - J^c_l Delta c
        delta       - delta_hat_2 = sum_l T_{k,l+1} (e^zz_l + e^zc_l)  state curvature and the mixed term

    Row 0 is the a-priori trajectory of frame_analysis/apriori; without it the residual is that of row 1 and the
    first channel is absent. With delta_0 = 0 the state channel is exactly zero for k <= 1, so it is reported as
    zero rather than as the float32 roundoff the subtraction leaves behind.

    Returns, per flow step k and for the total residual and each channel: its rms over draws, the median of its
    per-draw norms, and the n_eff of the rms. The channels are propagated through the products T, which is where a
    few draws come to own the second moment, so which channel is largest can differ between the rms and the median;
    a reader needs both. The vectors add exactly; their rms's do not, so the channels are shares of the total only
    as a decomposition of the underlying displacement, never of the plotted numbers.
    """
    base = delta_hat_1 if delta_hat_0 is None else delta_hat_0
    rows = []
    for k in range(len(delta)):
        parts = {"total": delta[k] - base[k], "context_curvature": delta_hat_2[k] - delta_hat_1[k],
                 "state_pair": delta[k] - delta_hat_2[k] if k > 1 else np.zeros_like(delta[k])}
        if delta_hat_0 is not None:
            parts["vlm_linearization"] = delta_hat_1[k] - delta_hat_0[k]
        row = {"k": k}
        for name, x in parts.items():           # the channels pass through T, where the heavy tail comes from
            row[name] = rms(x)
            row[f"median_{name}"] = float(np.median(np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1)))
            row[f"n_eff_{name}"] = n_eff(x)
        rows.append(row)
    return rows
