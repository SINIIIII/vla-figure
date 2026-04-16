#!/usr/bin/env python3
"""
plot_section5.py
================
Generate paper-ready PDF figures for Section 5 (§5.1–§5.5).

Figures/Tables:
  §5.1  Tab A — Control period table
  §5.2  Tab B — Hold-step ratio (stall) table
  §5.3  Fig   — Multipage 3×4 grid: SR + Time (dual-axis) + Energy bar
  §5.4  Fig   — Grouped bar chart: scaling metrics 10%→50% (2×2)
  §5.4  Fig   — Throughput-energy operating curves (2×3 scatter grid)
  §5.5  Fig   — 2×2 SLO-constrained operating points
        Tab D — Representative operating points per SLO (both suites)

Data source: docs/tables/closed_loop_data.csv
Output dir:  docs/figures_section5/

Usage:
    python scripts/plot_section5.py
    python scripts/plot_section5.py --only control
    python scripts/plot_section5.py --only stall
    python scripts/plot_section5.py --only tradeoff
    python scripts/plot_section5.py --only scaling
    python scripts/plot_section5.py --only throughput-energy
    python scripts/plot_section5.py --only slo
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import matplotlib.transforms as mtransforms
import matplotlib.patheffects as pe




# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

MODEL_ORDER = ["groot", "openpi", "openvla", "cosmos_policy"]
MODEL_LABELS = {
    "groot": "GR00T",
    "openpi": r"π$_{\mathbf{\mathregular{0.5}}}$",
    "openvla": "OpenVLA-OFT",
    "cosmos_policy": "Cosmos-Policy",
}
# Medium-saturation palette — distinct but not neon
MODEL_COLORS = {
    "cosmos_policy": "#c44e52",  # warm red
    "groot": "#e8983e",          # steel blue
    "openpi": "#4c78a8",         # amber #4c78a8
    "openvla": "#54a24b",        # forest green
}

PLATFORM_ORDER = ["RTX4090", "Thor", "Orin"]
PLATFORM_COLORS = {
    "RTX4090": "#4c78a8",   # steel blue
    "Thor": "#54a24b",      # forest green
    "Orin": "#c44e52",      # warm red
}
PLATFORM_MARKERS = {
    "RTX4090": "o",
    "Thor": "s",
    "Orin": "^",
}

SUITE_LABELS = {
    "libero_10": "LIBERO-10",
    "libero_spatial": "LIBERO-Spatial",
}
SUITE_SHORT = {
    "libero_10": "L-10",
    "libero_spatial": "L-Sp",
}
SUITE_ORDER = ["libero_10", "libero_spatial"]

OVERLAP_ASYNC = [10, 25, 50]
OVERLAP_ALL = [0, 10, 25, 50]
OVERLAP_MARKERS = {
    0: "o",
    10: "s",
    25: "^",
    50: "D",
}

# Metric colors — soft, paper-friendly
COLOR_SR = "#4878a8"       # muted blue
COLOR_TIME = "#5a9a5a"     # muted green
COLOR_ENERGY = "#d4945a"   # muted orange


# ─────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────

def _apply_style():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        #"font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "grid.linewidth": 0.4,
        "axes.edgecolor": "#555555",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "text.color": "#222222",
        "axes.labelcolor": "#333333",
    })


def _clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _style_table_header(table, n_cols):
    for j in range(n_cols):
        table[0, j].set_facecolor("#dce4f0")
        table[0, j].set_text_props(fontweight="bold", fontsize=7.5)


# ─────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────

def load_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, na_values=["N/A"])
    df["overlap"] = df["overlap"].astype(int)
    return df


def _get(df, model, device, suite, overlap, col):
    """Get a single scalar value from the dataframe."""
    mask = (
        (df["model"] == model)
        & (df["device"] == device)
        & (df["suite"] == suite)
        & (df["overlap"] == overlap)
    )
    rows = df.loc[mask, col]
    if rows.empty or rows.isna().all():
        return None
    return rows.iloc[0]


# ─────────────────────────────────────────────────────────────
# §5.1 — Control Period Table
# ─────────────────────────────────────────────────────────────

def plot_control_table(df: pd.DataFrame, out_dir: Path):
    """Tab A: control_cycle_ms — model × platform × overlap."""
    row_labels = []
    cell_data = []

    suite = "libero_10"
    for model in MODEL_ORDER:
        for device in PLATFORM_ORDER:
            vals = []
            has_any = False
            for ov in OVERLAP_ASYNC:
                v = _get(df, model, device, suite, ov, "control_cycle_ms")
                if v is not None:
                    vals.append(f"{v:.1f}")
                    has_any = True
                else:
                    vals.append("—")
            if has_any:
                row_labels.append(f"{MODEL_LABELS[model]}  |  {device}")
                cell_data.append(vals)

    if not cell_data:
        print("  §5.1: No control period data, skipping.")
        return

    col_labels = ["10% (ms)", "25% (ms)", "50% (ms)"]
    n_rows = len(cell_data)

    fig_height = max(3.0, 0.32 * n_rows + 1.5)
    fig, ax = plt.subplots(figsize=(5.5, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=cell_data, rowLabels=row_labels, colLabels=col_labels,
        cellLoc="center", rowLoc="right", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.3)
    _style_table_header(table, len(col_labels))
    for i in range(n_rows):
        table[i + 1, -1].set_text_props(fontsize=6.5)

    ax.set_title("Control Period per Overlap Level",
                  fontsize=10, fontweight="bold", pad=18)

    out_path = out_dir / "fig_control_table.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ─────────────────────────────────────────────────────────────
# §5.2 — Stall Analysis Table
# ─────────────────────────────────────────────────────────────

def plot_stall_table(df: pd.DataFrame, out_dir: Path):
    """Tab B: hold_step_ratio — model × platform × overlap. LIBERO-10 only."""
    row_labels = []
    cell_data = []

    suite = "libero_10"
    for model in MODEL_ORDER:
        for device in PLATFORM_ORDER:
            vals = []
            has_any = False
            for ov in OVERLAP_ALL:
                v = _get(df, model, device, suite, ov, "avg_hold_step_ratio")
                if v is not None:
                    vals.append(f"{v * 100:.1f}%")
                    has_any = True
                else:
                    vals.append("—")
            if has_any:
                row_labels.append(f"{MODEL_LABELS[model]}  |  {device}")
                cell_data.append(vals)

    if not cell_data:
        print("  §5.2: No stall data, skipping.")
        return

    col_labels = ["Sync (0%)", "10%", "25%", "50%"]
    n_rows = len(cell_data)

    fig_height = max(3.0, 0.32 * n_rows + 1.5)
    fig, ax = plt.subplots(figsize=(7.0, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=cell_data, rowLabels=row_labels, colLabels=col_labels,
        cellLoc="center", rowLoc="right", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.3)
    _style_table_header(table, len(col_labels))
    for i in range(n_rows):
        table[i + 1, -1].set_text_props(fontsize=6.5)

    # Highlight: sync >5% soft red, overlap <1% soft green
    for i in range(n_rows):
        val_str = cell_data[i][0]
        if val_str != "—":
            if float(val_str.replace("%", "")) > 5.0:
                table[i + 1, 0].set_facecolor("#f5dede")
        for j in range(1, len(col_labels)):
            val_str = cell_data[i][j]
            if val_str != "—":
                if float(val_str.replace("%", "")) < 1.0:
                    table[i + 1, j].set_facecolor("#def5de")

    ax.set_title("Hold-Step Ratio (Stall Analysis)",
                  fontsize=10, fontweight="bold", pad=18)

    out_path = out_dir / "fig_stall_table.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ─────────────────────────────────────────────────────────────
# §5.3 — The Fundamental Tradeoff (3×4 grid)
# ─────────────────────────────────────────────────────────────

def _build_tradeoff_grid_figure(df: pd.DataFrame, suite: str):
    """Build one 3×4 tradeoff grid figure for a single suite."""
    n_rows = len(PLATFORM_ORDER)
    n_cols = len(MODEL_ORDER)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.6, n_rows * 2.3),
        squeeze=False,
    )

    x_pos = np.arange(len(OVERLAP_ASYNC))
    bar_width = 0.42

    for row_idx, device in enumerate(PLATFORM_ORDER):
        for col_idx, model in enumerate(MODEL_ORDER):
            ax_sr = axes[row_idx, col_idx]

            sr_vals = []
            time_vals = []
            energy_vals = []
            for ov in OVERLAP_ASYNC:
                sr_vals.append(_get(df, model, device, suite, ov, "success_rate"))
                time_vals.append(_get(df, model, device, suite, ov, "avg_time_s"))
                energy_vals.append(_get(df, model, device, suite, ov, "avg_energy_j"))

            has_data = any(v is not None for v in sr_vals + time_vals + energy_vals)

            if not has_data:
                ax_sr.text(0.5, 0.5, "No data", ha="center", va="center",
                           transform=ax_sr.transAxes, fontsize=8, color="#aaa",
                           fontstyle="italic")
                ax_sr.set_xticks([])
                ax_sr.set_yticks([])
                for spine in ax_sr.spines.values():
                    spine.set_visible(False)
                if row_idx == 0:
                    ax_sr.set_title(MODEL_LABELS[model], fontsize=9, fontweight="bold")
                if col_idx == 0:
                    ax_sr.set_ylabel(device, fontsize=8, fontweight="bold")
                continue

            ax_sr.set_zorder(3)
            ax_sr.patch.set_visible(False)

            ax_time = ax_sr.twinx()
            ax_time.set_zorder(2)
            ax_time.patch.set_visible(False)

            ax_energy = ax_sr.twinx()
            ax_energy.set_zorder(1)

            # ── Energy bars ──
            valid_e = [(x, v) for x, v in zip(x_pos, energy_vals) if v is not None]
            if valid_e:
                xs_e, vs_e = zip(*valid_e)
                ax_energy.bar(xs_e, vs_e, width=bar_width, color=COLOR_ENERGY,
                              alpha=0.25, edgecolor=COLOR_ENERGY, linewidth=0.4,
                              zorder=1)
                for x, v in zip(xs_e, vs_e):
                    ax_energy.text(x, v + max(vs_e) * 0.03, f"{v:.0f}",
                                   ha="center", va="bottom", fontsize=4.5,
                                   color="#b07840")
                ax_energy.set_ylim(0, max(vs_e) * 2.2)
            ax_energy.set_yticks([])
            for spine in ax_energy.spines.values():
                spine.set_visible(False)

            # ── SR line ──
            valid_sr = [(x, v * 100) for x, v in zip(x_pos, sr_vals) if v is not None]
            if valid_sr:
                xs_s, vs_s = zip(*valid_sr)
                ax_sr.plot(xs_s, vs_s, color=COLOR_SR, marker="o", markersize=4,
                           linewidth=1.2, zorder=5)
                for x, v in zip(xs_s, vs_s):
                    ax_sr.annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                                   xytext=(-2, 5), fontsize=5, color=COLOR_SR,
                                   fontweight="bold")

            ax_sr.set_ylim(0, 105)
            ax_sr.tick_params(axis="y", labelcolor=COLOR_SR, labelsize=6)
            ax_sr.spines["top"].set_visible(False)

            # ── Time line ──
            valid_t = [(x, v) for x, v in zip(x_pos, time_vals) if v is not None]
            if valid_t:
                xs_t, vs_t = zip(*valid_t)
                ax_time.plot(xs_t, vs_t, color=COLOR_TIME, marker="s", markersize=3,
                             linewidth=0.9, zorder=4)
                for x, v in zip(xs_t, vs_t):
                    ax_time.annotate(f"{v:.0f}s", (x, v), textcoords="offset points",
                                     xytext=(4, -6), fontsize=4.5, color=COLOR_TIME)

            if valid_t:
                ax_time.set_ylim(0, max(v for _, v in valid_t) * 1.5)
            ax_time.tick_params(axis="y", labelcolor=COLOR_TIME, labelsize=6)
            ax_time.spines["top"].set_visible(False)

            # x-axis
            ax_sr.set_xticks(x_pos)
            ax_sr.set_xticklabels(["10%", "25%", "50%"], fontsize=6)

            if row_idx == 0:
                ax_sr.set_title(MODEL_LABELS[model], fontsize=9, fontweight="bold")
            if col_idx == 0:
                ax_sr.set_ylabel(f"{device}\nSR (%)", color=COLOR_SR, fontsize=7)
            if col_idx == n_cols - 1:
                ax_time.set_ylabel("Time (s)", color=COLOR_TIME, fontsize=7)
            if row_idx == n_rows - 1:
                ax_sr.set_xlabel("Overlap", fontsize=7)

    # Shared legend
    legend_handles = [
        Line2D([], [], color=COLOR_SR, marker="o", markersize=4,
               linewidth=1.2, label="Success Rate (%)"),
        Line2D([], [], color=COLOR_TIME, marker="s", markersize=3,
               linewidth=0.9, label="Avg. Time (s)"),
        mpatches.Patch(facecolor=COLOR_ENERGY, alpha=0.3, edgecolor=COLOR_ENERGY,
                       linewidth=0.5, label="Avg. Energy (J)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center",
        ncol=3, bbox_to_anchor=(0.5, -0.03),
        frameon=False, fontsize=7,
    )

    fig.suptitle(
        f"The Fundamental Tradeoff: Accuracy, Speed, and Energy ({SUITE_LABELS[suite]})",
        fontsize=10, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])

    return fig


def plot_tradeoff_grid(df: pd.DataFrame, out_dir: Path):
    """3-row(platform) × 4-col(model) grid for LIBERO-10 and LIBERO-Spatial.
    Each subplot: x=overlap, left-y=SR, right-y=Time, bars=Energy."""
    suites_to_plot = []
    for suite in SUITE_ORDER:
        suite_df = df[
            (df["suite"] == suite)
            & (df["overlap"].isin(OVERLAP_ASYNC))
        ]
        has_data = suite_df[["success_rate", "avg_time_s", "avg_energy_j"]].notna().any().any()
        if has_data:
            suites_to_plot.append(suite)

    if not suites_to_plot:
        print("  §5.3: No tradeoff data, skipping.")
        return

    out_path = out_dir / "fig_tradeoff_grid.pdf"
    with PdfPages(out_path) as pdf:
        for suite in suites_to_plot:
            fig = _build_tradeoff_grid_figure(df, suite)
            pdf.savefig(fig, bbox_inches="tight", dpi=300)
            plt.close(fig)
    print(f"  Saved {out_path}")


# ─────────────────────────────────────────────────────────────
# §5.4 — Scaling Dynamics (Grouped Bar Chart, 2×2)
# ─────────────────────────────────────────────────────────────

def _compute_scaling(df, model, device, suite):
    """Compute 10%→50% scaling metrics. Returns dict or None."""
    sr_10 = _get(df, model, device, suite, 10, "success_rate")
    sr_50 = _get(df, model, device, suite, 50, "success_rate")
    t_10 = _get(df, model, device, suite, 10, "avg_time_s")
    t_50 = _get(df, model, device, suite, 50, "avg_time_s")
    e_10 = _get(df, model, device, suite, 10, "avg_energy_j")
    e_50 = _get(df, model, device, suite, 50, "avg_energy_j")
    gtj_10 = _get(df, model, device, suite, 10, "avg_generated_tokens_per_joule")
    gtj_50 = _get(df, model, device, suite, 50, "avg_generated_tokens_per_joule")

    if sr_10 is None or sr_50 is None:
        return None

    return {
        "sr_drop": (sr_50 - sr_10) * 100,
        "time_red": t_10 / t_50 if (t_10 and t_50 and t_50 > 0) else None,
        "energy_inc": e_50 / e_10 if (e_10 and e_50 and e_10 > 0) else None,
        "token_eff": gtj_50 / gtj_10 if (gtj_10 and gtj_50 and gtj_10 > 0) else None,
    }


def plot_scaling_bars(df: pd.DataFrame, out_dir: Path):
    """2×2 grouped bar chart: scaling metrics 10%→50%.
    Each subplot: left half = LIBERO-Spatial, right half = LIBERO-10,
    separated by a vertical divider. Bars grouped by model, colored by platform."""
    metrics = [
        ("sr_drop", "SR Drop (pp)"),
        ("time_red", "Time Reduction (×)"),
        ("energy_inc", "Energy Increase (×)"),
        ("token_eff", "Generated Tokens/J (×)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))

    n_models = len(MODEL_ORDER)
    n_platforms = len(PLATFORM_ORDER)
    group_width = 0.65
    bar_w = group_width / n_platforms
    gap = 1.2  # gap between the two suite halves

    # x positions: L-Sp models at 0..3, then L-10 models at 0+offset..3+offset
    offset = n_models + gap
    x_sp = np.arange(n_models)
    x_10 = np.arange(n_models) + offset

    for panel_idx, (metric_key, metric_label) in enumerate(metrics):
        ax = axes[panel_idx]
        ax.set_title(metric_label, fontsize=9, fontweight="bold", pad=8)

        for suite, x_base in [("libero_spatial", x_sp), ("libero_10", x_10)]:
            for m_idx, model in enumerate(MODEL_ORDER):
                for p_idx, device in enumerate(PLATFORM_ORDER):
                    scaling = _compute_scaling(df, model, device, suite)
                    if scaling is None or scaling[metric_key] is None:
                        continue

                    val = scaling[metric_key]
                    x = x_base[m_idx] - group_width / 2 + bar_w * (p_idx + 0.5)

                    ax.bar(
                        x, val, width=bar_w * 0.82,
                        color=PLATFORM_COLORS[device],
                        alpha=0.75,
                        edgecolor=PLATFORM_COLORS[device],
                        linewidth=0.5,
                        zorder=3,
                    )

        # Vertical divider between suites
        div_x = n_models - 0.5 + gap / 2
        ax.axvline(x=div_x, color="#bbbbbb", linewidth=0.6, linestyle="-",
                   alpha=0.5, zorder=1)

        # Suite labels at top
        sp_center = (n_models - 1) / 2
        l10_center = offset + (n_models - 1) / 2
        ylim = ax.get_ylim()
        ax.text(sp_center, ylim[1] if ylim[1] != 0 else 1, "LIBERO-Spatial",
                ha="center", va="bottom", fontsize=6.5, color="#777",
                fontstyle="italic")
        ax.text(l10_center, ylim[1] if ylim[1] != 0 else 1, "LIBERO-10",
                ha="center", va="bottom", fontsize=6.5, color="#777",
                fontstyle="italic")

        # x-ticks: model names for both halves
        all_ticks = list(x_sp) + list(x_10)
        all_labels = [MODEL_LABELS[m] for m in MODEL_ORDER] * 2
        ax.set_xticks(all_ticks)
        ax.set_xticklabels(all_labels, fontsize=5.5, rotation=20, ha="right")
        ax.set_ylabel(metric_label, fontsize=7.5)
        _clean_spines(ax)
        ax.grid(axis="y", linewidth=0.3, alpha=0.4, color="#cccccc")
        ax.set_axisbelow(True)

        # Reference line at 1.0 for ratio metrics
        if metric_key != "sr_drop":
            ax.axhline(y=1.0, color="#999", linewidth=0.5, linestyle=":",
                       alpha=0.5, zorder=1)

    # Shared legend
    legend_handles = []
    for device in PLATFORM_ORDER:
        legend_handles.append(
            mpatches.Patch(facecolor=PLATFORM_COLORS[device], alpha=0.75,
                           edgecolor=PLATFORM_COLORS[device], linewidth=0.5,
                           label=device)
        )

    fig.legend(
        handles=legend_handles, loc="lower center",
        ncol=len(legend_handles), bbox_to_anchor=(0.5, -0.04),
        frameon=False, fontsize=7,
    )

    # fig.suptitle(
    #     "Scaling Dynamics: 10% → 50% Overlap (Architecture × Platform)",
    #     fontsize=10, fontweight="bold", y=1.01,
    # )
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])

    out_path = out_dir / "fig_scaling_bars.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ─────────────────────────────────────────────────────────────
# §5.4 — Generated Token Rate vs. Successful-Episode Energy
# ─────────────────────────────────────────────────────────────

def _collect_throughput_energy_points(df, model, device, suite, overlaps=OVERLAP_ALL):
    """Collect valid throughput-energy operating points sorted by overlap."""
    points = []
    for ov in overlaps:
        token_rate = _get(df, model, device, suite, ov, "avg_generated_token_rate")
        energy = _get(df, model, device, suite, ov, "avg_energy_j")
        if token_rate is None or energy is None:
            continue
        if not np.isfinite(token_rate) or not np.isfinite(energy):
            continue
        points.append({
            "overlap": ov,
            "token_rate": float(token_rate),
            "energy_j": float(energy),
        })
    return points


def _set_padded_limits(ax, xs, ys, pad_ratio=0.08):
    """Apply per-subplot axis limits with light padding."""

    def _bounds(values):
        v_min = min(values)
        v_max = max(values)
        span = v_max - v_min
        if span > 0:
            pad = span * pad_ratio
        else:
            pad = max(abs(v_max) * pad_ratio, 0.5)
        lower = v_min - pad
        if v_min >= 0:
            lower = max(0.0, lower)
        return lower, v_max + pad

    ax.set_xlim(*_bounds(xs))
    ax.set_ylim(*_bounds(ys))


def plot_throughput_energy_scaling(df: pd.DataFrame, out_dir: Path):
    """2×3 subplot grid: throughput vs. successful-episode energy."""
    sub = df[
        (df["suite"].isin(SUITE_ORDER))
        & (df["device"].isin(PLATFORM_ORDER))
        & (df["overlap"].isin(OVERLAP_ASYNC))
    ]
    #sub = sub.dropna(subset=["avg_generated_token_rate", "avg_energy_j"])
    sub = sub.dropna(subset=["avg_energy_j"])

    if sub.empty:
        print("  §5.4 throughput-energy: No data, skipping.")
        return

    fig, axes = plt.subplots(
        len(SUITE_ORDER), len(PLATFORM_ORDER),
        figsize=(len(PLATFORM_ORDER) * 4.1, len(SUITE_ORDER) * 3.5),
        squeeze=False,
    )

    for row_idx, suite in enumerate(SUITE_ORDER):
        for col_idx, device in enumerate(PLATFORM_ORDER):
            ax = axes[row_idx, col_idx]
            subplot_points = []

            for model in MODEL_ORDER:
                points = _collect_throughput_energy_points(
                    df, model, device, suite, overlaps=OVERLAP_ASYNC
                )
                if not points:
                    continue

                xs = [p["token_rate"] for p in points]
                ys = [p["energy_j"] for p in points]
                subplot_points.extend(points)

                if len(points) >= 2:
                    ax.plot(
                        xs, ys,
                        color=MODEL_COLORS[model],
                        linewidth=1.2,
                        alpha=0.9,
                        zorder=2,
                    )

                for point in points:
                    ax.scatter(
                        point["token_rate"],
                        point["energy_j"],
                        s=34,
                        marker=OVERLAP_MARKERS[point["overlap"]],
                        color=MODEL_COLORS[model],
                        edgecolors="white",
                        linewidths=0.5,
                        zorder=3,
                    )

            if not subplot_points:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="#aaa",
                        fontstyle="italic")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            else:
                xs_all = [p["token_rate"] for p in subplot_points]
                ys_all = [p["energy_j"] for p in subplot_points]
                _set_padded_limits(ax, xs_all, ys_all)
                ax.grid(True, linewidth=0.3, alpha=0.4, color="#cccccc")
                ax.set_axisbelow(True)
                _clean_spines(ax)

            ax.set_title(
                f"{SUITE_LABELS[suite]} | {device}",
                fontsize=9,
                fontweight="bold",
            )
            if col_idx == 0:
                ax.set_ylabel("Avg Energy (J)\nper Successful Episode", fontsize=7)
            if row_idx == len(SUITE_ORDER) - 1:
                ax.set_xlabel(
                    "Avg Generated Action Tokens/s\nper Successful Episode",
                    fontsize=7,
                )

    model_handles = [
        Line2D(
            [], [], color=MODEL_COLORS[model], marker="o", markersize=5,
            linewidth=1.2, label=MODEL_LABELS[model],
        )
        for model in MODEL_ORDER
    ]
    overlap_handles = [
        Line2D(
            [], [], color="#666666", marker=OVERLAP_MARKERS[ov], markersize=5,
            linestyle="None", label=f"{ov}%",
        )
        for ov in OVERLAP_ASYNC
    ]

    model_legend = fig.legend(
        handles=model_handles,
        loc="upper center",
        ncol=len(model_handles),
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
        fontsize=7,
        title="Model",
        title_fontsize=8,
    )
    fig.add_artist(model_legend)
    fig.legend(
        handles=overlap_handles,
        loc="lower center",
        ncol=len(overlap_handles),
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
        fontsize=7,
        title="Overlap",
        title_fontsize=8,
    )
    fig.suptitle(
        "Generated Action Throughput vs. Successful-Episode Energy",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5, 0.965, "Lower-left is better",
        ha="center", va="center",
        fontsize=8, color="#666666", fontstyle="italic",
    )
    fig.tight_layout(rect=[0.03, 0.08, 1, 0.88])

    out_path = out_dir / "fig_throughput_energy_scaling.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ─────────────────────────────────────────────────────────────
# §5.5 — SLO-Constrained Operating Points (2×2 scatter)
# ─────────────────────────────────────────────────────────────

def _find_best_in_feasible(data, x_col, threshold, direction="lt"):
    """Find the point with highest SR in the feasible region.
    direction: 'lt' = x < threshold, 'gt' = x > threshold."""
    if direction == "lt":
        feasible = data[data[x_col] < threshold]
    else:
        feasible = data[data[x_col] > threshold]
    if feasible.empty:
        return None
    return feasible.loc[feasible["sr_pct"].idxmax()]


def plot_slo_operating_points(df: pd.DataFrame, out_dir: Path):
    """2×2 scatter: (a) Time, (b) Power (edge), (c) Energy, (d) Cycle.
    Filled=LIBERO-10, open=LIBERO-Spatial.
    2 SLO lines per panel + shading. Optimal points highlighted."""

    # Prepare data for both suites — async only (exclude sync 0%)
    sub = df[df["overlap"].isin(OVERLAP_ASYNC)].dropna(subset=["success_rate"]).copy()
    sub["sr_pct"] = sub["success_rate"] * 100
    sub["avg_power_w"] = sub["avg_energy_j"] / sub["avg_time_s"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))

    panels = [
        {
            "ax_idx": 0,
            "title": "(a) Spend Time SLO",
            "x_col": "avg_time_s",
            "x_label": "Avg. Spend Time (s)",
            "unit": "s",
            "filter": None,
        },
        {
            "ax_idx": 1,
            "title": "(b) Avg. Power SLO (Edge)",
            "x_col": "avg_power_w",
            "x_label": "Avg. Power (W)",
            "unit": "W",
            "filter": lambda d: d[d["device"].isin(["Thor", "Orin"])],
        },
        {
            "ax_idx": 2,
            "title": "(c) Energy SLO",
            "x_col": "avg_energy_j",
            "x_label": "Avg. GPU Energy (J)",
            "unit": "J",
            "filter": None,
        },
        {
            "ax_idx": 3,
            "title": "(d) Control Cycle SLO",
            "x_col": "control_cycle_ms",
            "x_label": "Control Cycle (ms)",
            "unit": "ms",
            "filter": None,
        },
    ]

    for panel in panels:
        ax = axes[panel["ax_idx"]]
        # Title 폰트 크기 유지
        ax.set_title(panel["title"], fontsize=16, fontweight="bold", pad=6)

        x_col = panel["x_col"]
        data = sub.copy()
        if panel["filter"] is not None:
            data = panel["filter"](data)
        data = data.dropna(subset=[x_col])

        if data.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="#aaa")
            _clean_spines(ax)
            continue

        # ── SLO thresholds ──
        slo_t = float(data[x_col].quantile(0.50))
        slo_r = float(data[x_col].quantile(0.75))
        unit = panel["unit"]

        # 0부터 p50(slo_t) 이하 영역 색칠
        ax.axvspan(0, slo_t, alpha=0.06, color="#4878a8", zorder=0)
        ax.axvline(x=slo_t, color="#6a6a6a", linestyle="--", linewidth=0.7, alpha=0.6, zorder=1)

        # SLO labels: p50 텍스트 상자만 선 중앙(slo_t)에 오도록
        ax.annotate(f"p50\n{slo_t:.0f}{unit}", 
                    xy=(slo_t, 3), 
                    fontsize=9, color="#555", fontweight="bold",
                    va="bottom", ha="center", 
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="none", edgecolor="none", alpha=0.8))

        # ── Scatter: all points ──
        for suite in SUITE_ORDER:
            is_primary = suite == "libero_10"
            suite_data = data[data["suite"] == suite]

            for _, row in suite_data.iterrows():
                model = row["model"]
                device = row["device"]
                color = MODEL_COLORS.get(model, "#999")
                marker = PLATFORM_MARKERS.get(device, "o")
                fc = color if is_primary else "none"

                ax.scatter(
                    row[x_col], row["sr_pct"],
                    c=fc, edgecolors=color,
                    marker=marker, s=25,
                    linewidths=0.7, alpha=1 if is_primary else 0.5,
                    zorder=2,
                )

        # ── Highlight optimal points (L-10 and L-Sp under p50) ──
        best_10 = _find_best_in_feasible(data[data["suite"] == "libero_10"], x_col, slo_t, "lt")
        best_sp = _find_best_in_feasible(data[data["suite"] == "libero_spatial"], x_col, slo_t, "lt")

        # [수정] 텍스트 상자가 서로 겹치거나 멀어지는 현상 방지 로직
        # 이전처럼 누적해서 밀어내는(Nudge) 방식을 버리고, 두 점의 y좌표(SR)를 비교하여 
        # 더 높은 점은 왼쪽 위로, 더 낮은 점은 오른쪽 아래로 고정 배치합니다.
        offset_dict = {}
        pts = []
        if best_10 is not None: pts.append(('l10', best_10[x_col], best_10["sr_pct"]))
        if best_sp is not None: pts.append(('lsp', best_sp[x_col], best_sp["sr_pct"]))
        
        if len(pts) == 2:
            if pts[0][2] >= pts[1][2]: # y값이 높은 것을 위로, 낮은 것을 아래로
                offset_dict[pts[0][0]] = (30, -50)  # 상단 배치 (약간 왼쪽)
                offset_dict[pts[1][0]] = (20, -30)  # 하단 배치 (약간 오른쪽)
            else:
                offset_dict[pts[0][0]] = (60, -70)
                offset_dict[pts[1][0]] = (20, -20)
        elif len(pts) == 1:
            offset_dict[pts[0][0]] = (15, -20) # 1개만 있을 경우 기본 오프셋

        # L-10과 L-Sp 순회
        for best_pt, suite_key, is_l10 in [(best_10, 'l10', True), (best_sp, 'lsp', False)]:
            if best_pt is not None:
                model = best_pt["model"]
                device = best_pt["device"]
                color = MODEL_COLORS.get(model, "#999")
                marker = PLATFORM_MARKERS.get(device, "o")

                transform = ax.transData
                if marker == '^':
                    # s=25 와 s=90 사이즈 간의 내심 차이(1.71 pt)를 계산하여 위로 끌어올림
                    offset = mtransforms.ScaledTranslation(0, 1.71/72., fig.dpi_scale_trans)
                    transform = transform + offset

                # 하이라이트 마커 그리기
                if is_l10:
                    ax.scatter(best_pt[x_col], best_pt["sr_pct"], c="none", edgecolors=color, marker=marker, s=80, linewidths=1.2, alpha=1, zorder=5, transform=transform)
                else:
                    ax.scatter(best_pt[x_col], best_pt["sr_pct"], c="none", edgecolors=color, marker=marker, s=80, linewidths=1.2, alpha=1, zorder=5, transform=transform)
                
                label_text = f"{MODEL_LABELS[model]}\n{device} {int(best_pt['overlap'])}%"
                bx, by = best_pt[x_col], best_pt["sr_pct"]

                
                
                # [수정] 위에서 계산한 고정된 오프셋 적용 (점과 너무 멀어지지 않음)
                xytext = offset_dict[suite_key]

                # [수정 1] 메인 텍스트 상자의 앵커를 좌측 상단(ha="left", va="top")으로 명확히 고정합니다.
                # 이렇게 하면 xytext 좌표가 박스의 정확히 좌측 상단 모서리가 됩니다.
                ax.annotate(
                    label_text,
                    (bx, by), 
                    textcoords="offset points",
                    xytext=xytext, 
                    ha="left", va="top",
                    fontsize=9, color=color, fontweight="bold",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.85, linewidth=0.4),
                    arrowprops=dict(
                        arrowstyle="-",         
                        color=color,          
                        linewidth=1.0,          
                        alpha=0.7,              
                        shrinkA=3,              
                        shrinkB=3,              
                        connectionstyle="arc3,rad=0" 
                    ),
                )

                if ("time" in x_col.lower()) or ("control" in x_col.lower()):
                    x_add = 52
                else:
                    x_add = 30

                # [수정 2] 박스 우측 상단 선 바로 위에 L-10 / L-Sp 표시
                suite_label = "L-10" if is_l10 else "L-Sp"
                ax.annotate(
                    suite_label,
                    (bx, by),
                    textcoords="offset points",
                    # 기준점(xytext)이 박스 좌측 상단이므로, X축 이동 없이 Y축으로만 살짝 올림
                    xytext=(xytext[0]+ x_add, xytext[1] + 3),
                    ha="left", va="bottom", # 좌측 하단 앵커를 써서 박스 왼쪽 선 위에 딱 맞게 얹음
                    fontsize=7, color="black", fontweight="bold", fontstyle="italic",
                    zorder=7,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="white")]
                )

                # 화살표와 텍스트 상자 그리기
                # ax.annotate(
                #     label_text,
                #     (bx, by), # 목표 지점
                #     textcoords="offset points",
                #     xytext=xytext, # 텍스트 시작 지점
                #     fontsize=9, color=color, fontweight="bold",
                #     zorder=6,
                #     bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.85, linewidth=0.4),
                #     arrowprops=dict(
                #         arrowstyle="-",         # [수정] 화살표 머리 제거 (직선만 표시)
                #         color=color,          # [수정] 선 색상 검정색으로 변경
                #         linewidth=1.0,          # 굵기는 깔끔하게 1.0 유지
                #         alpha=0.7,              # 살짝 투명도를 주어 데이터 가림 최소화
                #         shrinkA=3,              # 텍스트 상자와 선 사이 여백
                #         shrinkB=3,              # 마커와 선 사이 여백
                #         connectionstyle="arc3,rad=0" # 곧은 직선
                #     ),
                # )

        ax.set_xlabel(panel["x_label"], fontsize=17)
        #if panel["ax_idx"] == 0:
        ax.set_ylabel("Success Rate (%)", labelpad=-3, fontsize=17)
            
        ax.set_xlim(left=0) 
        ax.set_ylim(0, 108)
        ax.tick_params(axis='both', labelsize=13)
        _clean_spines(ax)

    # Shared legend
    legend_handles = []
    for model in MODEL_ORDER:
        legend_handles.append(
            Line2D([], [], color=MODEL_COLORS[model], marker="o", markersize=8,
                   linestyle="None", markerfacecolor=MODEL_COLORS[model],
                   label=MODEL_LABELS[model])
        )
    legend_handles.append(Line2D([], [], color="#555", marker="o", markersize=8, linestyle="None", markerfacecolor="#555", label="L-10 (filled)"))
    legend_handles.append(Line2D([], [], color="#555", marker="o", markersize=8, linestyle="None", markerfacecolor="none", markeredgewidth=0.8, label="L-Sp (open)"))
    
    for device in PLATFORM_ORDER:
        legend_handles.append(
            Line2D([], [], color="#555", marker=PLATFORM_MARKERS[device],
                   markersize=8, linestyle="None", markerfacecolor="#555",
                   label=device)
        )

    fig.legend(
        handles=legend_handles, loc="lower center",
        ncol=len(legend_handles), bbox_to_anchor=(0.5, -0.15),
        frameon=True, fontsize=16, columnspacing=1.0, handletextpad=0.4
    )

    fig.tight_layout(rect=[0, 0.02, 1, 0.96])

    out_path = out_dir / "fig_slo_operating_points.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / "fig_slo_operating_points.png", format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")

    # ── Tab D ──
    _plot_slo_table(sub, out_dir)


# ─────────────────────────────────────────────────────────────
# §5.5 SLO Table — Both suites, constraint-grouped
# ─────────────────────────────────────────────────────────────

def _plot_slo_table(full_df: pd.DataFrame, out_dir: Path):
    """Tab D: Best operating point per SLO × suite."""
    full_df = full_df.dropna(subset=["avg_time_s", "avg_energy_j"]).copy()
    full_df["avg_power_w"] = full_df["avg_energy_j"] / full_df["avg_time_s"]

    if full_df.empty:
        print("  §5.5 table: No data, skipping.")
        return

    def _fmt(row):
        return f"{MODEL_LABELS[row['model']]} {row['device']} {int(row['overlap'])}%"

    def _row(constraint_label, suite, best):
        if best is None:
            return [constraint_label, SUITE_SHORT[suite], "—", "—", "—", "—"]
        return [
            constraint_label, SUITE_SHORT[suite], _fmt(best),
            f"{best['sr_pct']:.1f}%",
            f"{best['avg_time_s']:.0f} s",
            f"{best['avg_energy_j']:.0f} J",
        ]

    # Build constraints from data percentiles (p50 = tight, p75 = relaxed)
    constraint_defs = [
        ("avg_time_s", "s", None),
        ("avg_energy_j", "J", None),
        ("avg_power_w", "W", lambda d: d[d["device"].isin(["Thor", "Orin"])]),
        ("control_cycle_ms", "ms", None),
    ]

    constraints = []
    for x_col, unit, filt in constraint_defs:
        cdata = full_df.copy()
        if filt is not None:
            cdata = filt(cdata)
        cdata = cdata.dropna(subset=[x_col])
        if cdata.empty:
            continue
        p50 = float(cdata[x_col].quantile(0.50))
        p75 = float(cdata[x_col].quantile(0.75))
        edge_note = " (edge)" if filt is not None else ""
        for pct_label, threshold in [("p50", p50), ("p75", p75)]:
            label = f"{x_col.replace('avg_', '').replace('_', ' ').title()}{edge_note} < {threshold:.0f} {unit} ({pct_label})"
            constraints.append((label, x_col, threshold, filt))

    # Add SR-based constraint (no percentile)
    constraints.append(("SR > 85%, min energy", None, None, None))

    rows = []
    for label, x_col, threshold, filt in constraints:
        for suite in SUITE_ORDER:
            data = full_df[full_df["suite"] == suite].copy()
            if filt is not None:
                data = filt(data)

            if label.startswith("SR > 85%"):
                high = data[data["sr_pct"] > 85]
                if high.empty:
                    best = None
                else:
                    best = high.loc[high["avg_energy_j"].idxmin()]
            else:
                data = data.dropna(subset=[x_col])
                best = _find_best_in_feasible(data, x_col, threshold, "lt")

            row_label = label if suite == "libero_10" else ""
            rows.append(_row(row_label, suite, best))

    col_labels = ["Constraint", "Suite", "Best Config", "SR", "Time", "Energy"]
    n_rows = len(rows)

    fig_height = max(3.0, 0.35 * n_rows + 1.8)
    fig, ax = plt.subplots(figsize=(8.5, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=rows, colLabels=col_labels,
        cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.auto_set_column_width(col=list(range(len(col_labels))))
    table.scale(1.2, 1.35)
    _style_table_header(table, len(col_labels))

    # Alternate row shading per constraint group
    for i in range(n_rows):
        group_idx = i // 2
        if group_idx % 2 == 1:
            for j in range(len(col_labels)):
                table[i + 1, j].set_facecolor("#f5f5f5")

    ax.set_title(
        "Representative Operating Points per SLO (LIBERO-10 / LIBERO-Spatial)",
        fontsize=9, fontweight="bold", pad=18,
    )

    out_path = out_dir / "fig_slo_table.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

FIGURE_MAP = {
    "control": plot_control_table,
    "stall": plot_stall_table,
    "tradeoff": plot_tradeoff_grid,
    "scaling": plot_scaling_bars,
    "throughput-energy": plot_throughput_energy_scaling,
    "slo": plot_slo_operating_points,
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate Section 5 figures (PDF) for the paper.",
    )
    parser.add_argument(
        "--csv", type=Path,
        default=Path("closed_loop_data.csv"),
        help="Path to aggregated CSV",
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path("docs"),
        help="Output directory for PDFs",
    )
    parser.add_argument(
        "--only", type=str, default=None,
        choices=list(FIGURE_MAP.keys()),
        help="Generate only a specific figure",
    )
    args = parser.parse_args()

    _apply_style()

    if not args.csv.exists():
        print(f"CSV not found: {args.csv}", file=sys.stderr)
        print("Run 'make closed-loop-aggregate' first.", file=sys.stderr)
        sys.exit(1)

    df = load_csv(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only:
        FIGURE_MAP[args.only](df, args.out_dir)
    else:
        for name, func in FIGURE_MAP.items():
            print(f"Generating {name}...")
            func(df, args.out_dir)

    print("Done.")


if __name__ == "__main__":
    main()