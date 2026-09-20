"""How a context change c -> c' = c + Delta c propagates through the N Euler steps of the sampler.

Shared-noise runs z_k (context c) and z'_k (context c') start from the same z_0. With delta_k = z'_k - z_k and, at
the clean point (z_k, c), the state Jacobian J^z_k = d psi_k / dz and the context Jacobian J^c_k = d psi_k / dc,
the one-step recursion is

    delta_{k+1} = J^z_k delta_k + J^c_k Delta c + e_k.

With T_{k,j} = J^z_{k-1} ... J^z_j (T_{j,j} = I) and delta_0 = 0,

    delta_k = sum_l T_{k,l+1} J^c_l Delta c + sum_l T_{k,l+1} e_l,

and W2(P_k, Q_k) <= (E||first-order term||^2)^(1/2) + (E||sum_l T_{k,l+1} e_l||^2)^(1/2). The first-order term is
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
    delta_k - delta_hat_k (sum_l T_{k,l+1} e_l for the theorem's row 1) and the exact forcing phi_k."""
    steps = []
    for k in range(len(delta)):
        s = {"k": k, "true": rms(delta[k]), "first_order": rms(delta_hat[k]),
             "residual": rms(delta[k] - delta_hat[k])}
        if k < len(phi):
            s["forcing"] = rms(phi[k])
        steps.append(s)
    return steps


def bound(delta_hat_N, delta_N, w2):
    """B = first-order term + accumulated residual at the last step, and rho = B / W2 (>= 1 by Minkowski)."""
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
    return float(w.sum() ** 2 / (w**2).sum())


def rms_interval(x, alpha=0.05, draws=2000, seed=0):
    """Bootstrap (1 - alpha) interval of rms(x) over draws, resampling the per-draw second moments."""
    x = np.asarray(x, dtype=np.float64)
    w = (x.reshape(len(x), -1) ** 2).sum(1)
    s = np.sqrt(np.random.default_rng(seed).choice(w, (draws, len(w))).mean(1))
    lo, hi = np.percentile(s, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def prediction_error(delta_hat_N, delta_N):
    """How well the first-order term predicts the measured deviation, beyond the rms ratio it is usually judged by.

    `rel` is the per-draw relative error rms(delta_hat - delta) / rms(delta), which must vanish as ||Delta o|| -> 0
    wherever the linearization is valid; `corr` correlates the two per-draw magnitudes, so a large ratio with a small
    correlation means the term is not tracking individual draws at all. `n_eff` is that of the prediction.
    """
    d_hat, d = np.asarray(delta_hat_N, dtype=np.float64), np.asarray(delta_N, dtype=np.float64)
    lo, hi = rms_interval(d_hat)
    scale = rms(d)
    if scale == 0:                      # Delta o below the 8-bit step: o' is o, so both sides are exactly zero
        return dict(rel=float("nan"), corr=float("nan"), n_eff=float("nan"), n_eff_true=float("nan"),
                    first_order_lo=lo, first_order_hi=hi)
    return dict(rel=rms(d_hat - d) / scale, corr=float(np.corrcoef(np.linalg.norm(d_hat, axis=1),
                np.linalg.norm(d, axis=1))[0, 1]), n_eff=n_eff(d_hat), n_eff_true=n_eff(d),
                first_order_lo=lo, first_order_hi=hi)


def residual_channels(delta, delta_hat_1, delta_hat_2):
    """Split the accumulated first-order residual of row 1 into the channels the paper's eqs. 46-48 name.

    Rows 1 and 2 differ only in their drive, J^c_k Delta c against the exact forcing phi_k, so their difference is
    the accumulated context curvature exactly:

        delta_hat_2_k - delta_hat_1_k = sum_l T_{k,l+1} e^cc_l,     e^cc_l = phi_l - J^c_l Delta c,

    and what row 2 still misses is the state-side pair, sum_l T_{k,l+1} (e^zz_l + e^zc_l) = delta_k - delta_hat_2_k.
    Both follow from arrays a finished run_flow_steps already holds, so no perturbed pass is repeated; separating
    e^zz from e^zc is the one part that needs the extra evaluation v(z'_k | c).

    Returns, per flow step k, the rms over draws of the total residual and of the two channels.

    With delta_0 = 0 the state channel is exactly zero for k <= 1, so it is reported as zero rather than as the
    float32 roundoff the subtraction leaves behind.
    """
    return [{"k": k, "total": rms(delta[k] - delta_hat_1[k]), "context_curvature": rms(delta_hat_2[k] - delta_hat_1[k]),
             "state_pair": rms(delta[k] - delta_hat_2[k]) if k > 1 else 0.0} for k in range(len(delta))]
