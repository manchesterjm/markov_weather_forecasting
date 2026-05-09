"""Generate all paper figures from cached ACIS data and saved model artifacts.

Outputs go to D:\\Projects\\Markov_Weather_Forecasting\\figures\\ as PDFs (vector,
nice for LaTeX) and PNGs (web/markdown).
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

SCRIPTS = Path(r"D:\Scripts")
sys.path.insert(0, str(SCRIPTS))

from weather_markov_forecast import (  # noqa: E402
    STATE_LABELS, build_doy_terciles, classify, fetch_acis,
    fit_climatology, fit_transitions,
)

OUT = Path(r"D:\Projects\Markov_Weather_Forecasting\figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


def save(fig, name):
    """Save both PDF (for LaTeX) and PNG (for markdown/preview)."""
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  -> {name}.pdf, {name}.png")


def fig_transition_matrix(M):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=0.6, aspect="equal")
    ax.set_xticks(range(9)); ax.set_yticks(range(9))
    ax.set_xticklabels(STATE_LABELS, rotation=45, ha="right")
    ax.set_yticklabels(STATE_LABELS)
    ax.set_xlabel("To state (day t+1)")
    ax.set_ylabel("From state (day t)")
    ax.set_title("Markov transition matrix P(j|i)")
    for i in range(9):
        for j in range(9):
            v = M[i, j]
            color = "white" if v < 0.3 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color=color, fontsize=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Transition probability")
    save(fig, "fig_transition_matrix")


def fig_mixing_time(M):
    """Total-variation distance from stationary vs horizon."""
    eigvals, eigvecs = np.linalg.eig(M.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    stationary = np.real(eigvecs[:, idx]); stationary /= stationary.sum()

    horizons = np.arange(1, 21)
    max_tv = []
    for h in horizons:
        Mh = np.linalg.matrix_power(M, int(h))
        max_tv.append(max(0.5 * np.sum(np.abs(Mh[i] - stationary)) for i in range(9)))

    abs_eigs = sorted(np.abs(eigvals), reverse=True)
    lam2 = abs_eigs[1]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(horizons, max_tv, "o-", color="C0", label="max TV distance")
    ax.semilogy(horizons, [lam2**h for h in horizons], "k--",
                alpha=0.5, label=fr"$|\lambda_2|^h = {lam2:.3f}^h$ (theory)")
    ax.axhline(0.25, color="C1", linestyle=":", alpha=0.7, label="0.25 mixing threshold")
    ax.axhline(0.05, color="C2", linestyle=":", alpha=0.7, label="0.05 mixing threshold")
    ax.set_xlabel("Forecast horizon h (days)")
    ax.set_ylabel("max TV distance to stationary")
    ax.set_title("Markov chain mixing: rows of $M^h$ vs stationary $\\pi$")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.set_xticks([1, 3, 5, 7, 10, 15, 20])
    save(fig, "fig_mixing_time")


def fig_state_distribution(rows_train):
    states = [r["state"] for r in rows_train if r["state"] is not None]
    counts = np.bincount(states, minlength=9)
    pcts = 100.0 * counts / len(states)

    # Color by temp tier
    colors = ["#3a7ca5"] * 3 + ["#d4a017"] * 3 + ["#c1432a"] * 3
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(9), pcts, color=colors, edgecolor="black", linewidth=0.5)
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(9))
    ax.set_xticklabels(STATE_LABELS, rotation=45, ha="right")
    ax.set_ylabel("Frequency in training (%)")
    ax.set_title("KCOS regime climatology, 1948-2020 ($n$ = 6,758 days)")
    ax.set_ylim(0, 35)
    ax.grid(axis="y", alpha=0.3)
    legend_patches = [
        patches.Patch(color="#3a7ca5", label="cold tier"),
        patches.Patch(color="#d4a017", label="normal tier"),
        patches.Patch(color="#c1432a", label="warm tier"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8)
    save(fig, "fig_state_distribution")


def fig_performance_comparison():
    # Headline test-set metrics from the various model variants
    horizons = [1, 3, 7]
    models = [
        ("Persistence", [39.7, 25.4, 26.4], "#999999"),
        ("Climatology", [38.8, 39.0, 39.2], "#666666"),
        ("Markov chain", [44.5, 35.7, 39.9], "#4f8a4a"),
        ("ML KCOS-only", [48.7, 40.1, 39.8], "#3a7ca5"),
        ("ML 3-neighbor", [50.4, 39.4, 39.0], "#1f4f8a"),
        ("ML+NWS blend",  [66.1, 62.5, np.nan], "#c1432a"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(horizons))
    width = 0.13
    for i, (name, vals, c) in enumerate(models):
        offset = (i - len(models) / 2 + 0.5) * width
        # Mask NaNs for plotting
        v = np.array(vals, dtype=float)
        ax.bar(x + offset, np.where(np.isnan(v), 0, v), width,
               label=name, color=c, edgecolor="black", linewidth=0.4)
        for j, val in enumerate(vals):
            if np.isnan(val):
                ax.text(x[j] + offset, 1, "n/a", ha="center", va="bottom",
                        fontsize=6, rotation=90, color="#777")
            else:
                ax.text(x[j] + offset, val + 0.5, f"{val:.0f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h = {h} day{'s' if h > 1 else ''}" for h in horizons])
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Test-set top-1 accuracy by model and horizon")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_ylim(0, 75)
    ax.grid(axis="y", alpha=0.3)
    # Note about NWS blend
    ax.text(0.02, 0.97,
            "NWS blend: n=112 winter/spring 2026 days;\n"
            "all others: n=1,096 days from 2023-2025",
            transform=ax.transAxes, fontsize=7, va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"))
    save(fig, "fig_performance_top1")


def fig_brier_comparison():
    horizons = [1, 3, 7]
    models = [
        ("Persistence",   [1.195, 1.479, 1.459], "#999999"),
        ("Climatology",   [0.774, 0.773, 0.773], "#666666"),
        ("Markov chain",  [0.684, 0.773, 0.778], "#4f8a4a"),
        ("ML KCOS-only",  [0.673, 0.761, 0.760], "#3a7ca5"),
        ("ML 3-neighbor", [0.647, 0.766, 0.766], "#1f4f8a"),
        ("ML+NWS blend",  [0.467, 0.523, np.nan], "#c1432a"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(horizons))
    width = 0.13
    for i, (name, vals, c) in enumerate(models):
        offset = (i - len(models) / 2 + 0.5) * width
        v = np.array(vals, dtype=float)
        ax.bar(x + offset, np.where(np.isnan(v), 0, v), width,
               label=name, color=c, edgecolor="black", linewidth=0.4)
        for j, val in enumerate(vals):
            if np.isnan(val):
                ax.text(x[j] + offset, 0.02, "n/a", ha="center", va="bottom",
                        fontsize=6, rotation=90, color="#777")
            else:
                ax.text(x[j] + offset, val + 0.02, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h = {h} day{'s' if h > 1 else ''}" for h in horizons])
    ax.set_ylabel("Multi-class Brier score (lower = better)")
    ax.set_title("Test-set Brier score by model and horizon")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_ylim(0, 1.7)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_performance_brier")


def fig_blend_curve():
    """Brier vs blend weight w from the inference-time blend experiment."""
    w = np.linspace(0, 1, 11)
    h1 = np.array([0.5406, 0.5150, 0.4948, 0.4801, 0.4708, 0.4668,
                   0.4683, 0.4752, 0.4876, 0.5053, 0.5284])
    h3 = np.array([0.5399, 0.5294, 0.5236, 0.5226, 0.5262, 0.5346,
                   0.5477, 0.5655, 0.5880, 0.6153, 0.6472])

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(w, h1, "o-", color="#1f4f8a", label="h = 1 day", linewidth=1.5)
    ax.plot(w, h3, "s-", color="#c1432a", label="h = 3 days", linewidth=1.5)

    # Mark optima
    bw1 = w[np.argmin(h1)]; bv1 = h1.min()
    bw3 = w[np.argmin(h3)]; bv3 = h3.min()
    ax.axvline(bw1, color="#1f4f8a", linestyle=":", alpha=0.5)
    ax.axvline(bw3, color="#c1432a", linestyle=":", alpha=0.5)
    ax.scatter([bw1], [bv1], s=80, color="#1f4f8a", zorder=5,
               edgecolor="black", linewidth=1)
    ax.scatter([bw3], [bv3], s=80, color="#c1432a", zorder=5,
               edgecolor="black", linewidth=1)
    ax.annotate(f"  optimum w*={bw1}", (bw1, bv1), fontsize=9, color="#1f4f8a")
    ax.annotate(f"  optimum w*={bw3}", (bw3, bv3), fontsize=9, color="#c1432a")

    # Annotations at extremes
    ax.text(0.02, h1[0] + 0.02, "pure NWS", fontsize=8, color="#1f4f8a")
    ax.text(0.78, h1[-1] + 0.02, "pure ML", fontsize=8, color="#1f4f8a")

    ax.set_xlabel("Blend weight $w$ on ML prior  (1$-w$ on NWS)")
    ax.set_ylabel("Mean Brier score")
    ax.set_title("Inference-time blend: Brier vs ML weight\n(2026 backtest, $n$ = 112 days)")
    ax.legend(loc="upper center", fontsize=9)
    ax.grid(alpha=0.3)
    save(fig, "fig_blend_curve")


def fig_pipeline_diagram():
    """A box-and-arrow data flow diagram."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f0f8", ec="#1f4f8a", fontsize=9):
        rect = patches.FancyBboxPatch((x, y), w, h,
                                      boxstyle="round,pad=0.04",
                                      facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))

    # Left column: data sources
    box(0.1, 3.7, 1.7, 0.9, "ACIS\nKCOS+KPUB+\nKDEN+KAPA\n1948-present", fc="#e0e8f0")
    box(0.1, 2.4, 1.7, 0.9, "weather.db\nforecast_snapshots\n2026-")
    box(0.1, 1.1, 1.7, 0.9, "DOY climatology\nterciles", fc="#e0e8f0")

    # Middle: feature build + classification
    box(2.2, 3.0, 2.0, 1.5,
        "9-state regime\nclassification\n3 temp x 3 precip\n(per station)",
        fc="#fff4e0", ec="#d4a017")
    box(2.2, 1.2, 2.0, 1.4,
        "Feature builder\n25 features\n(KCOS hist + 3 neighbors\n+ DOY + month)",
        fc="#fff4e0", ec="#d4a017")

    # Right: models
    box(4.7, 3.4, 2.0, 1.1,
        "HistGradient-\nBoosting per h\n3 classifiers", fc="#f0e8f8", ec="#7a3a8a")
    box(4.7, 2.0, 2.0, 1.1,
        "Isotonic\ncalibration\n(2024-2026)", fc="#f0e8f8", ec="#7a3a8a")
    box(4.7, 0.6, 2.0, 1.1,
        "NWS PoP/Tmax\nsoft conversion", fc="#f0e8f8", ec="#7a3a8a")

    # Far right: blend + output
    box(7.2, 2.6, 2.4, 1.2,
        "Inference-time\nblend\nP = w P_ML + (1-w) P_NWS",
        fc="#e8f8e8", ec="#4f8a4a")
    box(7.2, 0.9, 2.4, 1.2,
        "Calibrated 9-state\nprobability\np[c] for c in 0..8",
        fc="#fff0e0", ec="#c1432a")

    # Arrows
    arrow(1.8, 4.1, 2.2, 3.7)             # ACIS -> classification
    arrow(1.8, 1.5, 2.2, 1.7)             # terciles -> features
    arrow(4.2, 3.7, 4.7, 3.9)             # classification -> GBM
    arrow(4.2, 1.9, 4.7, 2.2)             # features -> GBM via base
    arrow(4.2, 1.9, 4.7, 0.9)             # features -> NWS soft (uses terciles)
    arrow(1.8, 2.8, 4.7, 1.0)             # weather.db -> NWS soft
    arrow(6.7, 3.9, 7.2, 3.5)             # GBM -> blend
    arrow(6.7, 2.5, 7.2, 3.0)             # cal -> blend
    arrow(6.7, 1.0, 7.2, 2.8)             # NWS soft -> blend
    arrow(8.4, 2.6, 8.4, 2.1)             # blend -> output

    ax.set_title("End-to-end forecasting pipeline", fontsize=11, pad=10)
    save(fig, "fig_pipeline")


def main():
    rows = fetch_acis("KCOS")
    train_rows = [r for r in rows if r["date"] <= "2020-12-31"]
    terciles = build_doy_terciles(train_rows)
    classify(rows, terciles)

    M, _ = fit_transitions(train_rows)

    print("Generating figures ...")
    fig_transition_matrix(M)
    fig_mixing_time(M)
    fig_state_distribution(train_rows)
    fig_performance_comparison()
    fig_brier_comparison()
    fig_blend_curve()
    fig_pipeline_diagram()

    # Copy reliability diagram into the paper figures folder
    src = Path(r"D:\Scripts\weather_data\regime_reliability.png")
    if src.exists():
        import shutil
        shutil.copy(src, OUT / "fig_reliability.png")
        print(f"  -> fig_reliability.png  (copied from {src})")


if __name__ == "__main__":
    main()
