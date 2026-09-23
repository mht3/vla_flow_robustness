"""Equal magnitude, unequal consequence: a real context change against isotropic ones of the same norm.

Everything is the EXECUTED action chunk S z_N (the first N_EXEC steps of the real action dims, 70 numbers), which
is the distribution the bound is about. PCA is fitted once on the clean executed cloud and every panel shares that
frame and those limits, so the two rows are directly comparable.

  top     clean vs the action cloud under the REAL context change from a brightness perturbation
  bottom  clean vs the action clouds under ISOTROPIC context changes of the same ||Delta c||

W2 is reported once per row, on the full 70-dimensional executed chunk -- not per projection, which would only
measure the share of the shift that happens to land in two of the principal directions.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..robustness_bound.transport import executed, w2
from .style import GRID, INK, TEXTW, save, use_style

PAIRS = ((0, 1), (1, 2), (0, 2))
CLEAN_A, REAL_A = "#3B7EA1", "#E4703A"        # top row: clean blue, brightness orange
ISO_B = "#C0504D"                             # perturbed context (row 2)
IMG_C = "#2E7D5B"                             # Gaussian IMAGE perturbation (row 3)


def pca(clean, k=3):
    """Principal axes of the clean executed cloud, and the mean it is centred on."""
    mu = clean.mean(0)
    _, _, vt = np.linalg.svd(clean - mu, full_matrices=False)
    return mu, vt[:k]


def plot(clouds, meta, out, size, norm="fro", name=None):
    """One size, three rows: the real change, a context-space Gaussian, and an image-space Gaussian.

    Row 3 is the one that matters for realisability: a Gaussian applied to the IMAGE is a perturbation the world
    can actually produce, so whatever `Delta c` it induces is reachable. A context-space Gaussian may not be.
    Every row's title carries both norms of its own `Delta c`, so the reader can see what was matched and what
    came along with it.
    """
    tag = f"{size:g}"
    if f"real_{tag}" not in clouds:
        return
    clean = executed(clouds["clean"])                       # [draws, 70]: the executed chunk, not the whole 50 x 7
    real = executed(clouds[f"real_{tag}"])
    iso = [executed(v) for k, v in sorted(clouds.items()) if k.startswith(f"iso_{norm}_{tag}_")]
    img = [executed(v) for k, v in sorted(clouds.items()) if k.startswith(f"img_{tag}_")]

    m = meta[tag]
    iso_m = (m.get("isotropic", {}).get(norm) or [{}])[0]
    img_m = (m.get("image_gaussian") or [{}])[0]

    def norms(fro, op):
        if fro is None:
            return ""
        return f"     $\\|\\Delta c\\|_F$ = {fro:.4g},  $\\|\\Delta c\\|_{{\\mathrm{{op}}}}$ = {op:.4g}"

    rows = [(real, REAL_A, f"real brightness, $\\|\\Delta o\\|_2$ = {m['du_norm']:.4g}",
             norms(m["dc_fro"], m["dc_op"])),
            (iso, ISO_B, f"Gaussian context, matched $\\|\\cdot\\|_{{\\mathrm{{{norm}}}}}$",
             norms(iso_m.get("fro"), iso_m.get("op")))]
    if img:
        rows.append((img, IMG_C,
                     f"Gaussian image, $\\|\\Delta o\\|_2$ = {img_m.get('du_norm', float('nan')):.4g}",
                     norms(img_m.get("fro"), img_m.get("op"))))

    mu, basis = pca(clean)
    p_clean = (clean - mu) @ basis.T
    proj = [[(q - mu) @ basis.T for q in r[0]] if isinstance(r[0], list) else [(r[0] - mu) @ basis.T]
            for r in rows]
    lim = [1.05 * np.abs(np.vstack([p_clean, *[q for g in proj for q in g]])[:, i]).max() for i in range(3)]

    use_style(7.5, 0.7)
    n = len(rows)
    fig, axs = plt.subplots(n, 3, figsize=(TEXTW, 1.55 * n + 1.0),
                            gridspec_kw=dict(wspace=0.28, hspace=0.62), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.13)
    for row, ((group, colour, label, nrm), pg) in enumerate(zip(rows, proj, strict=True)):
        w = np.median([w2(clean, q) for q in (group if isinstance(group, list) else [group])])
        for col, (a, b) in enumerate(PAIRS):
            ax = axs[row, col]
            for q in pg:
                ax.scatter(q[:, a], q[:, b], s=2.2, c=colour, lw=0, alpha=0.45, rasterized=True)
            ax.scatter(p_clean[:, a], p_clean[:, b], s=2.2, c=CLEAN_A, lw=0, alpha=0.65, rasterized=True)
            ax.set_xlim(-lim[a], lim[a])
            ax.set_ylim(-lim[b], lim[b])
            ax.set_xlabel(f"PC{a + 1}", fontsize=6.6, labelpad=1.2)
            ax.set_ylabel(f"PC{b + 1}", fontsize=6.6, labelpad=1.2)
            ax.grid(alpha=0.6, color=GRID, lw=0.5)
            ax.tick_params(length=2, width=0.5, pad=1.2, labelsize=6.1)
        axs[row, 1].set_title(f"{label}     $W_2$ = {w:.4g}{nrm}", fontsize=6.6, pad=4, color=INK)

    fig.suptitle("executed action chunk", fontsize=7.5, color=INK, y=0.985)
    handles = [Line2D([], [], ls="", marker="o", ms=3, color=CLEAN_A),
               Line2D([], [], ls="", marker="o", ms=3, color=REAL_A),
               Line2D([], [], ls="", marker="o", ms=3, color=ISO_B)]
    labels = ["clean", "brightness", "Gaussian context"]
    if img:
        handles.append(Line2D([], [], ls="", marker="o", ms=3, color=IMG_C))
        labels.append("Gaussian image")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 0.005))
    save(fig, out, name or f"context_isotropy_{norm}_{tag}")


def spread_table(clouds, meta, norm="fro"):
    """Per size: W2 and the rms shift from clean, on the executed chunk, real against isotropic."""
    clean = executed(clouds["clean"])
    rows = []
    for tag in meta:
        if f"real_{tag}" not in clouds:
            continue
        real = executed(clouds[f"real_{tag}"])
        iso = [executed(v) for k, v in sorted(clouds.items()) if k.startswith(f"iso_{norm}_{tag}_")]

        def rms(q, base=clean):
            return float(np.sqrt(np.mean(np.sum((q - base) ** 2, 1))))

        rows.append({"size": tag, **{k: meta[tag][k] for k in ("du_norm", "dc_fro", "dc_op")},
                     "w2_real": w2(clean, real),
                     "w2_iso_median": float(np.median([w2(clean, q) for q in iso])),
                     "rms_real": rms(real),
                     "rms_iso_median": float(np.median([rms(q) for q in iso]))})
    return rows
