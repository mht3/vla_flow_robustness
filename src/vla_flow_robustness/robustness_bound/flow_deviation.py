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


CONSTANTS = ("M_flow", "M_VLM")

# Norms the a priori bound uses (Section 3 of the paper, draft 15; no norm below is a Frobenius norm of a map):
#
#   ||Delta o||, ||Delta c||, ||Delta c-hat||, ||delta_k||, ||delta_hat_k||    l2 norms of the vectorized objects
#       (eq. 12); for the K/V tensors of the context this is the Frobenius norm on the VALID tokens (record keys
#       dc_*). Flow states are the FULL 50 x 32 state -- the executed chunk enters only through S.
#   ||J^z_k||_2, ||J^c_k||_2 (record["norms"]["a"], ["b"])         spectral norms, power iteration
#   tau_l = ||S T_{N,l+1}||_2, sigma = ||sum_l S T_{N,l+1} J^c_l||_2    spectral norms (operator_norms.exact_norms)
#   M_flow      ONE joint directional curvature per flow step (eq. 38), replacing draft 14's three per-block
#       operator norms M_zz, M_zc, M_cc. It is the second-order response along the joint unit direction
#       v_k = [delta_k; Delta c] / ||Delta x_k||, so it already contains the state-state, context-context and mixed
#       curvature; eq. 48's ||Delta x_k||^2 = ||delta_k||^2 + ||Delta c||^2 is a concatenation identity, so the
#       remainder carries no cross term. frame_analysis/curvature supplies it two ways: joint_flow_curvature (the
#       realized direction, the tightest rung) and ball_flow_curvature (the worst case over all unit directions,
#       a power-iteration estimate from below). NEITHER certifies a uniform constant, and B is an estimate of the
#       bound wherever it is drawn.
#   M_VLM       the backbone's directional curvature along v_o = Delta o / ||Delta o|| (eq. 36).


def per_step_draw(M, name, N, draws):
    """A constant as an array [N, draws]: a scalar, a per-step vector [N] or a per-step-and-draw array as given.
    The theorem only ever uses the constant of the step (and draw) whose residual it bounds."""
    x = np.asarray(M[name], dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim == 2:
        x = x[:, :draws]
    return np.broadcast_to(x, (N, draws))


def envelope(record, refined=False, segment=False):
    """r_k, the a priori envelope of ||delta_k|| per draw, from the record of a condition (eq. 40 of draft 15).

    With rho_c = ||J_VLM Delta o|| + eps_c >= ||Delta c|| (eq. 39), eps_c = (M_VLM / 2) ||Delta o||^2, and the
    one-step residual bounded by eq. 47-49 as ||e_k|| <= (h/2) M_flow[k] (||delta_k||^2 + ||Delta c||^2),

        r_0 = 0,
        r_{k+1} = ||J^z_k|| r_k + ||J^c_k J_VLM Delta o|| + eps_c ||J^c_k|| + (h/2) M_flow[k] (r_k^2 + rho_c^2).

    That is eq. 40 exactly as the paper prints it, and it is the headline B. The single quadratic coefficient
    M_flow[k] replaces draft 14's (M_zz r^2 + 2 M_zc r rho + M_cc rho^2): the cross term is gone because eq. 48 is
    a concatenation identity, and the three separate operator-norm sups collapse into one directional response.

    `refined=True` instead carries the a-priori-known first-order trajectory delta_hat_k exactly and applies the
    operator norms only to the unknown error q_k:

        q_0 = 0,  r_k = ||delta_hat_k|| + q_k,
        q_{k+1} = ||J^z_k|| q_k + eps_c ||J^c_k|| + (h/2) M_flow[k] (r_k^2 + rho_c^2).

    It is a valid bound in its own right (induction on d_k = delta_k - delta_hat_k) and, separately, is never above
    eq. 40's r_k -- validity and tightness are independent facts here. Reported as B_refined.

    `segment=True` also carries the backbone remainder with its direction instead of charging it ||J^c_k||:

        r_k = ||delta_hat_k|| + ||L_k e_c||-bound + q_k,
        q_{k+1} = ||J^z_k|| q_k + (h/2) M_flow[k] (r_k^2 + rho_c^2),

    with record["ec_segment_full"] [N+1, draws] = (1/2) ||Delta o||^2 sup_s ||L_k grad^2 VLM(o + s Delta o)[v_o, v_o]||
    on the full state (curvature.propagated_vlm_curvature), L_k = sum_{l<k} T_{k,l+1} J^c_l. Valid by the same
    induction: delta_k = delta_hat_k + L_k e_c + E_k (eq. 30 with eq. 42 split off), the middle term bounded through
    eq. 42's integral remainder, and E_k = sum_{l<k} T_{k,l+1} e_l obeys E_{k+1} = J^z_k E_k + e_k, so
    ||E_{k+1}|| <= ||J^z_k|| q_k + ||e_k|| <= q_{k+1}. The eps_c ||J^c_k|| drive is gone; eps_c stays only inside
    rho_c >= ||Delta c||. Reported as B_propagated.

    Returns (r [N+1, draws], rho_c); the recursion is quadratic and a diverged envelope is inf, by design.
    """
    M, norms, h = record["constants"], record["norms"], record["h"]
    N, draws = norms["a"].shape
    eps_c = float(M["M_VLM"]) / 2 * record["du_norm"] ** 2
    rho = record["dc_hat_norm"] + eps_c
    flow = per_step_draw(M, "M_flow", N, draws)
    drive = np.asarray(record["first_order_norm" if refined or segment else "forcing_norm"], dtype=np.float64)
    if drive.shape[1] < draws:
        raise ValueError(f"the envelope has {draws} draws of operator norms but {drive.shape[1]} of its drive")

    r = []
    with np.errstate(over="ignore", invalid="ignore"):
        if segment:                                 # r_k = ||delta_hat_k|| + ||L_k e_c||-bound + q_k
            ec = np.asarray(record["ec_segment_full"], dtype=np.float64)
            if ec.shape[1] < draws:
                raise ValueError(f"the envelope has {draws} draws of operator norms but {ec.shape[1]} of the "
                                 "propagated backbone remainder")
            known = drive[:, :draws] + ec[:, :draws]
            q = np.zeros(draws)
            for k in range(N):
                r.append(known[k] + q)
                q = norms["a"][k] * q + h / 2 * flow[k] * (r[-1] ** 2 + rho**2)
            r.append(known[N] + q)
        elif refined:                               # r_k = ||delta_hat_k|| + q_k, q the error's own envelope
            q = np.zeros(draws)
            for k in range(N):
                r.append(drive[k, :draws] + q)
                q = norms["a"][k] * q + norms["b"][k] * eps_c + h / 2 * flow[k] * (r[-1] ** 2 + rho**2)
            r.append(drive[N, :draws] + q)
        else:                                       # eq. 40 as printed: the headline
            r.append(np.zeros(draws))
            for k in range(N):
                r.append(norms["a"][k] * r[-1] + drive[k, :draws] + norms["b"][k] * eps_c
                         + h / 2 * flow[k] * (r[-1] ** 2 + rho**2))
    return np.array(r), float(rho)


def has_slack_inputs(record, refined=False, segment=False):
    """Whether `record` holds what the envelope of that form needs (see `envelope`)."""
    if segment:
        drive = ("first_order_norm", "ec_segment_full")
    elif refined:
        drive = ("first_order_norm",)
    else:
        drive = ("forcing_norm",)
    return all(record.get(k) is not None for k in ("constants", "norms", *drive, "dc_hat_norm"))


def step_operators(record, step):
    """(tau [l, draws], sigma [draws]) of the theorem at flow step `step` (None: the endpoint N) from record["norms"],
    or from record["step_norms"] of operator_norms.step_norms for an intermediate step."""
    if step is None or step == len(record["norms"]["a"]):
        return record["norms"]["tau"], record["norms"]["sigma"]
    return record["step_norms"]["tau"][step - 1, :step], record["step_norms"]["sigma"][step - 1]


CONTEXT_SLACK_FORMS = ("operator", "directional", "segment")
PROPAGATED = {"directional": "ec_propagated", "segment": "ec_segment"}   # record key of each propagated form


def context_slack(record, step=None, refined=False, form="operator"):
    """The second term of the a priori bound at the executed chunk (T2 of eq. 41), in one of three forms.

    form="operator" -- EQ. 41 AS THE PAPER PRINTS IT, and the default:

        eps_c (E ||sum_l S T_{N,l+1} J^c_l||_2^2)^(1/2),     eps_c = (M^VLM / 2) ||Delta o||^2.

    form="directional" -- the record's "ec_propagated" (run_context_direction, wired by collect_figure_data's
    --ec-dir), None when the record has none:

        (E ||sum_l S T_{N,l+1} J^c_l e_c-hat||^2)^(1/2),     e_c-hat = (1/2) grad^2 VLM(o)[Delta o, Delta o],

    the VLM remainder carried through the same clean jvp chain that produces the first-order term, so T2 has the
    same shape as T1. "ec_propagated" is [N+1, draws] of that norm, already scaled to this condition's size.

    Eq. 36 keeps the perturbation's own direction v_o in the CONSTANT, then eq. 41 discards the direction the
    remainder actually points in by charging it sigma, the gain of the worst context direction. Measured on
    spatial_t0_step20 against the true propagated remainder (row 1 - row 0, 1 <= ||Delta o|| <= 20) that costs
    650x to 10,000x, and it is what takes B / W2 from ~1 to 1903: T2 grows as ||Delta o||^2 while W2 grows linearly, so the operator-norm T2 overtakes the measurement
    at ||Delta o|| ~ 0.04 whatever the first-order term does.

    The directional form is a LEADING-ORDER PREDICTION, not a bound: e_c-hat is the Hessian at s = 0 while e_c
    is the integral over the segment (eq. 42), so making it a bound needs a third-derivative constant on
    ||e_c - e_c-hat|| (frame_analysis/curvature.vlm_curvature(..., third=True) measures it) or the composite
    reformulation of frame_analysis/composite, which removes the Delta c split and the operator norm together.

    form="segment" -- the record's "ec_segment" (run_propagated_curvature), the directional form made a bound:

        (1/2) ||Delta o||^2 (E sup_s ||sum_l S T_{N,l+1} J^c_l grad^2 VLM(o + s Delta o)[v_o, v_o]||^2)^(1/2),

    by eq. 42's integral remainder, with the linear chain taken inside the integral. It needs the same sup along
    the segment as eq. 36 and no operator norm; the sup is a grid max, as for M_flow. None when the record has none.

    The forms are reported side by side; which one is the headline is a THEORY choice, not this function's.

    0 when the record lacks the operator form's inputs (then B is the first-order prediction).
    """
    if form not in CONTEXT_SLACK_FORMS:
        raise ValueError(f"context_slack form must be one of {CONTEXT_SLACK_FORMS}, not {form!r}")
    if form in PROPAGATED:
        prop = record.get(PROPAGATED[form])
        if prop is None:
            return None
        if step == 0:
            return 0.0
        prop = np.asarray(prop, dtype=np.float64)
        return float(rms(prop[len(prop) - 1 if step is None else step][:, None]))
    if step == 0 or not has_slack_inputs(record, refined):
        return 0.0
    eps_c = float(record["constants"]["M_VLM"]) / 2 * record["du_norm"] ** 2
    return float(eps_c * np.sqrt(np.mean(step_operators(record, step)[1] ** 2)))


def flow_slack(record, step=None, refined=False, segment=False):
    """The third term of Theorem 1 (eq. 41) at the executed chunk, for the endpoint k = N (or at flow step `step`):

        (h / 2) (E (sum_l ||S T_{N,l+1}||_op M_flow[l] (r_l^2 + rho_c^2))^2)^(1/2),

    with the envelope r_l of `envelope`. The constant may be per step and per draw, which is the faithful shape:
    eq. 49 holds pointwise per draw and M_{l,v_l} sits inside the expectation over z_0 in eq. 41. 0 when the record
    lacks its inputs. `refined` and `segment` pick the envelope (see `envelope`).
    """
    if not has_slack_inputs(record, refined, segment) or step == 0:
        return 0.0
    M, h = record["constants"], record["h"]
    r, rho = envelope(record, refined, segment)
    N, draws = r.shape[0] - 1, r.shape[1]
    flow = per_step_draw(M, "M_flow", N, draws)
    curve = flow * (r[:-1] ** 2 + rho**2)                                                # [N, draws]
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
