"""W2 of all five families against the size of the context change, ||Delta c||_op = max_l max(||Delta K_l||_2,
||Delta V_l||_2) over the 18 layers' keys and values on the valid prefix tokens. The worst patch's line folds back:
its direction is worst to first order at the clean frame, and beyond ||Delta o|| ~ 0.5 both ||Delta c|| and W2 fall
and no longer track ||Delta o|| monotonically (pixels clip from ||Delta o|| = 10)."""

from .dose_response import plot_against


def plot(dose, out):
    plot_against(dose, out, "dc_op", r"context change $\|\Delta c\|_{\mathrm{op}}$ (largest spectral norm of "
                 r"$\Delta K_l, \Delta V_l$ over layers)", "dose_response_context")
