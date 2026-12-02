"""Figures shared by the training scripts (parity plots, Mach distributions, input relevance)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"zeta": "Loss coefficient ζ [%]", "alpha2_deg": "Exit flow angle α₂ [deg]",
          "mdot_per_m": "Mass flow [kg/s/m]", "zweifel": "Zweifel coefficient [-]"}
SCALE = {"zeta": 100.0}     # loss shown in percent


def parity(truth: dict, pred: dict, std: dict, r2: dict, out, title):
    """One panel per scalar (2 x 2 grid): GP prediction with 95 % bars against the CFD value."""
    keys = list(truth)
    n_cols = 2 if len(keys) > 2 else len(keys)
    n_rows = int(np.ceil(len(keys) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.6 * n_rows), squeeze=False)
    for ax, k in zip(axs.ravel(), keys):
        s = SCALE.get(k, 1.0)
        y, m, sd = truth[k] * s, pred[k] * s, std[k] * s
        lo, hi = min(y.min(), m.min()), max(y.max(), m.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.errorbar(y, m, yerr=1.96 * sd, fmt="o", ms=4, capsize=2, c="C0", ecolor="0.6")
        ax.set_title(f"{LABELS.get(k, k)},  R² = {r2[k]:.4f}", fontsize=11)
        ax.set_xlabel("CFD")
        ax.set_ylabel("surrogate")
        ax.grid(alpha=0.3)
    for ax in axs.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def mis_cases(xs, truth, pred_a, std_a, pred_b, titles, out, title, labels=("POD-GP", "MLP ensemble"),
              insets=None):
    """Isentropic Mach on both sides for up to six cases: CFD (black) vs two surrogates.

    truth, pred_a, pred_b are (n, 2 * len(xs)) arrays, suction side first. ``insets`` is an
    optional list of blade outlines drawn in the corner of each panel.
    """
    n = len(xs)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.8), sharex=True)
    for q, ax in enumerate(axs.ravel()):
        if q >= len(truth):
            ax.axis("off")
            continue
        for sl in (slice(0, n), slice(n, 2 * n)):
            first = sl.start == 0
            ax.plot(xs, truth[q, sl], "k", lw=2.2, label="CFD (OpenFOAM)" if first else None)
            ax.plot(xs, pred_a[q, sl], "C0", ls="--", lw=1.5, label=labels[0] if first else None)
            ax.fill_between(xs, pred_a[q, sl] - 1.96 * std_a[q, sl], pred_a[q, sl] + 1.96 * std_a[q, sl],
                            color="C0", alpha=0.15)
            if pred_b is not None:
                ax.plot(xs, pred_b[q, sl], "C3", ls=":", lw=1.8, label=labels[1] if first else None)
        if insets is not None and insets[q] is not None:
            ins = ax.inset_axes([0.03, 0.55, 0.26, 0.42])
            ins.fill(*insets[q].T, color="0.6")
            ins.set_aspect("equal")
            ins.axis("off")
        ax.set_title(titles[q], fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, None)
    for ax in axs[-1]:
        ax.set_xlabel("x / c_ax")
    for ax in axs[:, 0]:
        ax.set_ylabel("Isentropic Mach number")
    h, lab = axs[0, -1].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", ncol=len(lab))     # outside the axes: no curve hidden
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def spread_cases(errors, k=6):
    """Indices of k distinct cases spread from the best to the worst error (worst last)."""
    order = np.argsort(errors)
    ranks = np.unique(np.linspace(0, len(order) - 1, k).round().astype(int))
    return [int(order[r]) for r in ranks], int(order[0]), int(order[-1])


def relevance(gps: dict, input_names, out, title):
    """ARD relevance 1 / length scale, normalised per output."""
    fig, ax = plt.subplots(figsize=(max(6.5, 1.3 * len(input_names)), 4.4))
    w = 0.8 / len(gps)
    for q, (k, gp) in enumerate(gps.items()):
        rel = 1 / np.asarray(gp.length_scales())
        ax.bar(np.arange(len(input_names)) + q * w, rel / rel.max(), w, label=LABELS.get(k, k).split(" [")[0])
    ax.set_xticks(np.arange(len(input_names)) + w * (len(gps) - 1) / 2, input_names, rotation=10)
    ax.set_ylabel("relative relevance (1/ℓ)")
    ax.set_ylim(0, 1.05)
    ncol = len(gps) if len(input_names) >= 6 else 2          # a narrow figure gets a two-row legend
    ax.set_title(title, pad=18 + 14 * -(-len(gps) // ncol))
    # above the axes, under the title: it never covers a bar or a tick label
    ax.legend(frameon=False, fontsize=9, ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(Path(out), dpi=160)
    plt.close(fig)
