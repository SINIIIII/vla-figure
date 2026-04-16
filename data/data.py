#!/usr/bin/env python3
"""
generate_paper_figures.py
=========================
Generate roofline analysis figures for the paper from per-kernel CSV data.
Visual style matches scripts/plot_latency_final.py.

Input (roofline/ folder):
  {model}_RTX4090_default_eager_roofline.csv
  {model}_RTX4090_default_eager_roofline_statistics.json

Input (roofline_action_head_tensorrt/ folder):
  {model}_RTX4090_default_tensorrt_roofline.csv
  {model}_RTX4090_default_tensorrt_roofline_statistics.json

Output (docs/ folder):
  roofline_fig1_bound_type_by_stage.png
  roofline_fig2_op_breakdown.png
  roofline_fig3_gemm_scatter.png
  roofline_fig4_gemm_ai_distribution.png
  roofline_figA_tensorrt_action_head.png
  roofline_gemm_summary_table.csv

Usage:
    python scripts/generate_paper_figures.py
    python scripts/generate_paper_figures.py --roofline-dir results/roofline --out-dir docs
    python scripts/generate_paper_figures.py --models groot openpi openvla-oft cosmos-policy
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Visual Style (matching plot_latency_final.py)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _apply_style():
    """Apply the shared visual style from plot_latency_final.py."""
    matplotlib.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 14,
        'axes.titlesize': 15,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.dpi': 300,
        'font.family': "DejaVu Sans",
    })


def _clean_spines(ax):
    """Hide top/right spines, matching plot_latency_final.py style."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_fig(fig, out_dir, name):
    """Save figure as both PNG (dpi=150) and PDF."""
    png_path = out_dir / f"{name}.png"
    pdf_path = out_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"  Saved {png_path}")
    print(f"  Saved {pdf_path}")
    plt.close(fig)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Hardware Constants: RTX 4090
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RTX4090_BW = 1008e9  # bytes/s

RTX4090_RIDGES = {
    "FP32 CUDA":       82.6e12 / RTX4090_BW,
    "BF16->FP32 dense": 165.2e12 / RTX4090_BW,
    "FP16->FP16 dense": 330.3e12 / RTX4090_BW,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Model & Stage Configuration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MODEL_DISPLAY = {
    "groot":          "GR00T N1.6",
    "openpi":         "\u03C00.5",
    "openvla-oft":    "Openvla-oft",
    "cosmos-policy":  "Cosmos-policy",
}

# Canonical model order
MODEL_ORDER = ["groot", "openpi", "openvla-oft", "cosmos-policy"]

STAGE_REGISTRY = {
    "vit":         {"display": "ViT",         "color": "#e63946", "order": 0},
    "llm_prefill": {"display": "LLM Prefill", "color": "#457b9d", "order": 1},
    "action_head": {"display": "Action Head", "color": "#2a9d8f", "order": 2},
    "vae":         {"display": "VAE",         "color": "#e76f51", "order": 0},
    "dit":         {"display": "DiT",         "color": "#264653", "order": 1},
}

MODEL_STAGES = {
    "groot":         ["vit", "llm_prefill", "action_head"],
    "openpi":        ["vit", "llm_prefill", "action_head"],
    "openvla-oft":   ["vit", "llm_prefill", "action_head"],
    "cosmos-policy": ["vae", "dit"],
}

# Op category palette
OP_CATEGORY_ORDER = [
    "GEMM", "Conv", "Attention/Flash", "Normalization",
    "Elementwise/Activation", "Reduction/Softmax", "Other",
]

OP_CATEGORY_COLORS = {
    "GEMM":                   "#2166ac",
    "Conv":                   "#d6604d",
    "Attention/Flash":        "#7b3294",
    "Normalization":          "#1b7837",
    "Elementwise/Activation": "#e08214",
    "Reduction/Softmax":      "#35978f",
    "Other":                  "#bababa",
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def discover_csvs(roofline_dir: Path, models: list[str] | None = None) -> dict[str, Path]:
    """Map model name -> CSV path. Auto-detect if models=None."""
    found = {}
    for p in sorted(roofline_dir.glob("*_roofline.csv")):
        stem = p.stem
        name = stem
        for suffix in ["_RTX4090_default_eager_roofline", "_RTX4090_roofline",
                        "_roofline"]:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        if models and name not in models:
            continue
        found[name] = p
    return found


def load_all(csv_map: dict[str, Path]) -> pd.DataFrame:
    """Concatenate all model CSVs with a 'model' column."""
    dfs = []
    for model, path in csv_map.items():
        df = pd.read_csv(path)
        df["model"] = model
        dfs.append(df)
        print(f"  Loaded {model}: {len(df)} kernels from {path}")
    return pd.concat(dfs, ignore_index=True)


def get_model_stages(model: str, df: pd.DataFrame) -> list[str]:
    """Return stage list for a model, using MODEL_STAGES or auto-detect."""
    if model in MODEL_STAGES:
        mdf = df[df["model"] == model]
        actual_stages = set(mdf["stage"].dropna().unique())
        return [s for s in MODEL_STAGES[model] if s in actual_stages]

    mdf = df[df["model"] == model]
    raw_stages = set(mdf["stage"].dropna().unique()) - {""}
    known = [s for s in raw_stages if s in STAGE_REGISTRY]
    unknown = sorted(raw_stages - set(known))
    known_sorted = sorted(known, key=lambda s: STAGE_REGISTRY[s]["order"])
    return known_sorted + unknown


def get_all_model_stages(models: list[str], df: pd.DataFrame) -> dict[str, list[str]]:
    """Return stage lists for all models."""
    result = {}
    for model in models:
        stages = get_model_stages(model, df)
        result[model] = stages
        print(f"  {model_display(model)}: stages = {[stage_display(s) for s in stages]}")
    return result


def model_display(model: str) -> str:
    return MODEL_DISPLAY.get(model, model)


def stage_display(stage_key: str) -> str:
    if stage_key == "_other":
        return "Other"
    return STAGE_REGISTRY.get(stage_key, {}).get("display", stage_key)


def stage_color(stage_key: str) -> str:
    return STAGE_REGISTRY.get(stage_key, {}).get("color", "#adb5bd")


def order_models(models: list[str]) -> list[str]:
    """Sort models by canonical order."""
    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    return sorted(models, key=lambda m: order_map.get(m, 99))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fig 1: Stacked Horizontal Bar — Bound Type by Stage
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fig1_bound_type_by_stage(all_df: pd.DataFrame, models: list[str],
                              model_stages: dict[str, list[str]], out_dir: Path):
    """Stacked horizontal bar: one bar per model, segments = stage x bound_type."""
    _apply_style()

    records = []
    for model in models:
        stages = model_stages[model]
        mdf = all_df[all_df["model"] == model]
        model_total_time = mdf["duration_sec"].sum()
        if model_total_time <= 0:
            continue
        for stage_key in stages:
            sdf = mdf[mdf["stage"] == stage_key]
            for btype in ["memory_bound", "compute_bound"]:
                bt_time = sdf[sdf["bound_type"] == btype]["duration_sec"].sum()
                pct_of_total = bt_time / model_total_time * 100
                records.append({
                    "model": model, "stage": stage_key,
                    "bound_type": btype, "pct_of_total": pct_of_total,
                    "gpu_time_sec": bt_time,
                })

    rdf = pd.DataFrame(records)
    if rdf.empty:
        print("  [WARN] Figure 1: No records. Skipping.")
        return

    n_models = len(models)
    fig, ax = plt.subplots(figsize=(12, max(3.5, n_models * 1.1 + 1.0)))

    y_positions = np.arange(n_models)
    bar_height = 0.55

    stage_legend_entries = {}

    for mi, model in enumerate(models):
        stages = model_stages[model]
        left = 0.0
        for stage_key in stages:
            s_display = stage_display(stage_key)
            s_color = stage_color(stage_key)

            for btype in ["compute_bound", "memory_bound"]:
                row = rdf[(rdf["model"] == model) &
                          (rdf["stage"] == stage_key) &
                          (rdf["bound_type"] == btype)]
                if len(row) == 0:
                    continue
                val = row["pct_of_total"].values[0]
                if val < 0.05:
                    continue

                is_mem = (btype == "memory_bound")
                alpha = 0.40 if is_mem else 0.90

                bar = ax.barh(y_positions[mi], val, bar_height,
                              left=left, color=s_color, alpha=alpha,
                              edgecolor="white", linewidth=0.5)

                if s_display not in stage_legend_entries and not is_mem:
                    stage_legend_entries[s_display] = bar[0]

                if val >= 4.0:
                    ax.text(left + val / 2, y_positions[mi],
                            f"{val:.1f}%",
                            ha="center", va="center",
                            fontsize=10, fontweight="bold",
                            color="black",
                            path_effects=[pe.withStroke(linewidth=3, foreground="white")])

                left += val

    ax.set_yticks(y_positions)
    ax.set_yticklabels([model_display(m) for m in models], fontweight="bold", fontsize=13)
    ax.invert_yaxis()
    ax.set_xlabel("Fraction of Total GPU Time (%)", fontsize=12)
    ax.set_xlim(0, 102)
    ax.set_title("Memory-Bound vs Compute-Bound Breakdown by Stage (RTX 4090)",
                 fontweight="bold", fontsize=14)
    ax.grid(axis="x", alpha=0.3)
    _clean_spines(ax)

    seen_stages = []
    for model in models:
        for s in model_stages[model]:
            if s not in seen_stages:
                seen_stages.append(s)

    ordered_handles = []
    ordered_labels = []
    for stage_key in seen_stages:
        s_display = stage_display(stage_key)
        if s_display in stage_legend_entries:
            ordered_handles.append(stage_legend_entries[s_display])
            ordered_labels.append(s_display)

    ordered_handles.append(Patch(facecolor="#888888", alpha=0.90, edgecolor="white"))
    ordered_labels.append("Compute-Bound")
    ordered_handles.append(Patch(facecolor="#888888", alpha=0.40, edgecolor="white"))
    ordered_labels.append("Memory-Bound")

    ax.legend(ordered_handles, ordered_labels,
              loc="upper left", bbox_to_anchor=(1.02, 1.0),
              ncol=1, frameon=True, framealpha=0.9, fontsize=10)

    _save_fig(fig, out_dir, "roofline_fig1_bound_type_by_stage")

    # ── CSV table ──
    table_records = []
    for model in models:
        stages = model_stages[model]
        mdf = all_df[all_df["model"] == model]
        model_total = mdf["duration_sec"].sum()
        for stage_key in stages:
            sdf = mdf[mdf["stage"] == stage_key]
            stage_time = sdf["duration_sec"].sum()
            mb_time = sdf[sdf["bound_type"] == "memory_bound"]["duration_sec"].sum()
            cb_time = sdf[sdf["bound_type"] == "compute_bound"]["duration_sec"].sum()
            table_records.append({
                "model": model_display(model),
                "stage": stage_display(stage_key),
                "stage_pct_of_total": round(stage_time / model_total * 100, 2) if model_total > 0 else 0,
                "memory_bound_pct_within_stage": round(mb_time / stage_time * 100, 2) if stage_time > 0 else 0,
                "compute_bound_pct_within_stage": round(cb_time / stage_time * 100, 2) if stage_time > 0 else 0,
                "stage_gpu_time_ms": round(stage_time * 1e3, 3),
                "total_gpu_time_ms": round(model_total * 1e3, 3),
            })
    tdf = pd.DataFrame(table_records)
    csv_path = out_dir / "roofline_fig1_bound_type_table.csv"
    tdf.to_csv(csv_path, index=False)
    print(f"  Saved {csv_path}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fig 2: Op Category Breakdown (2x2 matrix)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fig2_op_breakdown(all_df: pd.DataFrame, models: list[str],
                      model_stages: dict[str, list[str]], out_dir: Path):
    """2x2 subplot matrix: per-model op category breakdown by stage."""
    _apply_style()

    n_models = len(models)
    n_cols = 2
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(14, 4.5 * n_rows),
                             squeeze=False)

    bar_height = 0.5

    for mi, model in enumerate(models):
        row, col = divmod(mi, n_cols)
        ax = axes[row, col]

        stages = model_stages[model]
        mdf = all_df[all_df["model"] == model]

        bar_labels = ["Total"] + [stage_display(s) for s in stages]
        n_bars = len(bar_labels)
        y_positions = np.arange(n_bars)

        bar_data = []

        total_time = mdf["duration_sec"].sum()
        total_cats = {}
        for cat in OP_CATEGORY_ORDER:
            cat_time = mdf[mdf["op_category"] == cat]["duration_sec"].sum()
            total_cats[cat] = cat_time / total_time * 100 if total_time > 0 else 0
        bar_data.append(total_cats)

        for stage_key in stages:
            sdf = mdf[mdf["stage"] == stage_key]
            stage_time = sdf["duration_sec"].sum()
            stage_cats = {}
            for cat in OP_CATEGORY_ORDER:
                cat_time = sdf[sdf["op_category"] == cat]["duration_sec"].sum()
                stage_cats[cat] = cat_time / stage_time * 100 if stage_time > 0 else 0
            bar_data.append(stage_cats)

        cumulative_left = np.zeros(n_bars)
        for cat in OP_CATEGORY_ORDER:
            vals = np.array([bd.get(cat, 0) for bd in bar_data])
            if vals.sum() == 0:
                continue
            color = OP_CATEGORY_COLORS[cat]
            ax.barh(y_positions, vals, bar_height, left=cumulative_left,
                    color=color, edgecolor="white", linewidth=0.3,
                    label=cat if mi == 0 else None)

            # Percentage labels inside segments >= 5% — always white text
            for j, (v, l) in enumerate(zip(vals, cumulative_left)):
                if v >= 5:
                    ax.text(l + v / 2, y_positions[j], f"{v:.0f}%",
                            ha="center", va="center",
                            fontsize=10, fontweight="bold",
                            color="white")
            cumulative_left += vals

        ax.set_yticks(y_positions)
        ax.set_yticklabels(bar_labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 102)
        ax.set_xlabel("GPU Time (%)")
        ax.set_title(model_display(model), fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        _clean_spines(ax)

        ax.axhline(y=0.5, color="#cccccc", linewidth=0.5, linestyle="-")

    for mi in range(n_models, n_rows * n_cols):
        row, col = divmod(mi, n_cols)
        axes[row, col].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels,
                   loc="upper right",
                   bbox_to_anchor=(0.99, 0.99),
                   ncol=2, fontsize=11,
                   frameon=True, framealpha=0.9)

    fig.suptitle("Op Category Breakdown by Stage (RTX 4090)",
                 fontsize=16, fontweight="bold", x=0.42, y=1.01)
    fig.tight_layout(rect=[0, 0, 0.80, 0.98])
    _save_fig(fig, out_dir, "roofline_fig2_op_breakdown")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fig 3: GEMM Scatter (1x4 subplot)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fig3_gemm_scatter(all_df: pd.DataFrame, models: list[str],
                      model_stages: dict[str, list[str]], out_dir: Path):
    """GEMM scatter: X=total_flops (log), Y=AI (log), color=stage, size=duration."""
    _apply_style()

    gemm_df = all_df[
        (all_df["op_category"] == "GEMM") &
        (all_df["total_flops"] > 0) &
        (all_df["arithmetic_intensity"] > 0)
    ].copy()

    if gemm_df.empty:
        print("  [WARN] Figure 3: No GEMM kernels found. Skipping.")
        return

    S_MIN, S_MAX = 18, 220
    global_dur_min = gemm_df["duration_sec"].min()
    global_dur_max = gemm_df["duration_sec"].max()
    dur_range = global_dur_max - global_dur_min

    def _duration_to_size(dur_series: pd.Series) -> np.ndarray:
        if dur_range <= 0:
            return np.full(len(dur_series), S_MIN)
        normed = (dur_series.values - global_dur_min) / dur_range
        return S_MIN + normed * (S_MAX - S_MIN)

    n_models = len(models)
    fig, axes = plt.subplots(1, n_models,
                             figsize=(4.5 * n_models, 5),
                             squeeze=False, sharey=True)

    for mi, model in enumerate(models):
        ax = axes[0, mi]
        mdf = gemm_df[gemm_df["model"] == model]
        stages = model_stages[model]

        for stage_key in stages:
            sdf = mdf[mdf["stage"] == stage_key]
            if sdf.empty:
                continue
            sizes = _duration_to_size(sdf["duration_sec"])
            ax.scatter(sdf["total_flops"], sdf["arithmetic_intensity"],
                       s=sizes, c=stage_color(stage_key), alpha=0.55,
                       edgecolors="white", linewidths=0.2,
                       label=f"{stage_display(stage_key)} ({len(sdf)})",
                       zorder=5, rasterized=True)

        udf = mdf[~mdf["stage"].isin(stages)]
        if not udf.empty:
            sizes_u = _duration_to_size(udf["duration_sec"])
            ax.scatter(udf["total_flops"], udf["arithmetic_intensity"],
                       s=sizes_u, c="#cccccc", alpha=0.25, edgecolors="none",
                       label=f"Other ({len(udf)})", zorder=3, rasterized=True)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("FLOP / kernel")
        if mi == 0:
            ax.set_ylabel("Arithmetic Intensity (FLOP/Byte)")
        ax.set_title(model_display(model), fontweight="bold")
        ax.grid(True, which="major", alpha=0.3)
        ax.grid(True, which="minor", alpha=0.15)
        _clean_spines(ax)

        stage_handles = []
        for stage_key in stages:
            sdf = mdf[mdf["stage"] == stage_key]
            if sdf.empty:
                continue
            stage_handles.append(Line2D(
                [], [], marker="o", linestyle="None",
                markersize=np.sqrt(S_MIN),
                markerfacecolor=stage_color(stage_key), alpha=0.55,
                markeredgecolor="white", markeredgewidth=0.2,
                label=f"{stage_display(stage_key)} ({len(sdf)})"))
        ax.legend(handles=stage_handles, fontsize=10, loc="lower right",
                  frameon=True, framealpha=0.9)

    # Ridge lines for hardware peaks — drawn ON TOP of scatter points (zorder=10)
    unique_ridges = {}
    for rname, rval in RTX4090_RIDGES.items():
        rval_round = round(rval, 1)
        if rval_round not in unique_ridges:
            unique_ridges[rval_round] = rname
        else:
            unique_ridges[rval_round] = f"{unique_ridges[rval_round]} / {rname}"

    for mi, model in enumerate(models):
        ax = axes[0, mi]
        xlim = ax.get_xlim()
        for ridge_val, rname in unique_ridges.items():
            ax.axhline(y=ridge_val, color="#cc0000", linestyle="--",
                       linewidth=0.8, alpha=0.5, zorder=10)
            # Ridge text labels only on the first (leftmost) subplot, aligned left
            if mi == 0:
                ax.text(xlim[0] * 1.8, ridge_val * 1.15,
                        rname, fontsize=9, color="#cc0000", alpha=0.7,
                        ha="left", style="italic",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                  ec="none", alpha=0.85),
                        zorder=11)

    # Size legend
    dur_median = gemm_df["duration_sec"].median()
    size_legend_vals = [global_dur_min, dur_median, global_dur_max]
    size_legend_handles = []
    for dur_val in size_legend_vals:
        if dur_range <= 0:
            sz = S_MIN
        else:
            normed = (dur_val - global_dur_min) / dur_range
            sz = S_MIN + normed * (S_MAX - S_MIN)
        if dur_val < 1e-3:
            lbl = f"{dur_val * 1e6:.0f} us"
        else:
            lbl = f"{dur_val * 1e3:.2f} ms"
        size_legend_handles.append(Line2D(
            [], [], marker="o", linestyle="None",
            markersize=np.sqrt(sz),
            markerfacecolor="#888888", alpha=0.6,
            markeredgecolor="white", markeredgewidth=0.3,
            label=lbl))

    fig.legend(handles=size_legend_handles, title="GPU Duration",
               fontsize=10, title_fontsize=11,
               loc="upper right", bbox_to_anchor=(0.99, 1.07),
               ncol=len(size_legend_handles),
               frameon=True, framealpha=0.9,
               handletextpad=0.8, columnspacing=1.5, borderpad=0.8)

    #fig.suptitle("GEMM Kernels: Matrix Size (FLOP) vs Arithmetic Intensity (RTX 4090)",
    #             fontsize=16, fontweight="bold", x=0.5, y=1.07)
    fig.tight_layout()
    _save_fig(fig, out_dir, "roofline_fig3_gemm_scatter")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fig 4: GEMM AI Distribution (box + strip)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fig4_gemm_ai_distribution(all_df: pd.DataFrame, models: list[str],
                               model_stages: dict[str, list[str]], out_dir: Path):
    """Box + strip plot: GEMM AI distribution by stage, 1x4 subplot."""
    _apply_style()

    gemm_df = all_df[
        (all_df["op_category"] == "GEMM") &
        (all_df["arithmetic_intensity"] > 0)
    ].copy()

    if gemm_df.empty:
        print("  [WARN] Figure 4: No GEMM kernels found. Skipping.")
        return

    # Deduplicate ridges
    unique_ridges = {}
    for rname, rval in RTX4090_RIDGES.items():
        rval_round = round(rval, 1)
        if rval_round not in unique_ridges:
            unique_ridges[rval_round] = rname
        else:
            unique_ridges[rval_round] = f"{unique_ridges[rval_round]} / {rname}"

    n_models = len(models)
    fig, axes = plt.subplots(1, n_models,
                             figsize=(4.5 * n_models, 5.5),
                             squeeze=False, sharey=True)

    # Find the index of openvla-oft to only show ridge labels there
    openvla_idx = None
    for mi, model in enumerate(models):
        if model == "openvla-oft":
            openvla_idx = mi
            break

    for mi, model in enumerate(models):
        ax = axes[0, mi]
        stages = model_stages[model]
        mdf = gemm_df[(gemm_df["model"] == model) &
                       (gemm_df["stage"].isin(stages))]

        if mdf.empty:
            ax.set_title(f"{model_display(model)}\n(no GEMM data)")
            continue

        stages_with_data = [s for s in stages if s in mdf["stage"].unique()]
        data_groups = []
        positions = []
        colors = []
        labels = []

        for si, stage_key in enumerate(stages_with_data):
            sdf = mdf[mdf["stage"] == stage_key]
            ai_vals = sdf["arithmetic_intensity"].values
            data_groups.append(ai_vals)
            positions.append(si)
            colors.append(stage_color(stage_key))
            n_mb = (sdf["bound_type"] == "memory_bound").sum()
            mb_pct = n_mb / len(sdf) * 100 if len(sdf) > 0 else 0
            labels.append(f"{stage_display(stage_key)}\nn={len(sdf)}, MB={mb_pct:.0f}%")

        if not data_groups:
            ax.set_title(f"{model_display(model)}\n(no GEMM data)")
            continue

        # Box plot
        bp = ax.boxplot(data_groups, positions=positions, widths=0.45,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", linewidth=1.5),
                        whiskerprops=dict(color="#888888", linewidth=0.7),
                        capprops=dict(color="#888888", linewidth=0.7))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.4)
            patch.set_edgecolor(color)
            patch.set_linewidth(0.8)

        # Strip plot (jittered points)
        rng = np.random.default_rng(42)
        for si, (stage_key, ai_data) in enumerate(
                zip(stages_with_data, data_groups)):
            jitter = rng.uniform(-0.12, 0.12, size=len(ai_data))
            ax.scatter(si + jitter, ai_data,
                       s=10, c=stage_color(stage_key), alpha=0.45,
                       edgecolors="white", linewidths=0.15, zorder=5,
                       rasterized=True)

        # Ridge lines — drawn ON TOP of data points (zorder=10)
        # Text labels only on the openvla-oft subplot (right-aligned)
        for ridge_val, rname in unique_ridges.items():
            ax.axhline(y=ridge_val, color="#cc0000", linestyle="--",
                       linewidth=0.8, alpha=0.45, zorder=10)
            if mi == openvla_idx:
                ax.text(len(stages_with_data) - 0.5, ridge_val * 1.12,
                        rname, fontsize=9, color="#cc0000", alpha=0.65,
                        ha="right", style="italic", zorder=11)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yscale("log")
        if mi == 0:
            ax.set_ylabel("Arithmetic Intensity (FLOP/Byte)")
        ax.set_title(model_display(model), fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        _clean_spines(ax)

    fig.suptitle("GEMM Arithmetic Intensity Distribution by Stage (RTX 4090)",
                 fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "roofline_fig4_gemm_ai_distribution")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# GEMM Summary Table (CSV)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def gemm_summary_table(all_df: pd.DataFrame, models: list[str],
                       model_stages: dict[str, list[str]], out_dir: Path):
    """Stage-level GEMM summary statistics table."""
    gemm_df = all_df[
        (all_df["op_category"] == "GEMM") &
        (all_df["arithmetic_intensity"] > 0)
    ].copy()

    records = []
    for model in models:
        stages = model_stages[model]
        mdf = gemm_df[gemm_df["model"] == model]
        for stage_key in stages:
            sdf = mdf[mdf["stage"] == stage_key]
            if sdf.empty:
                continue
            n = len(sdf)
            n_mb = (sdf["bound_type"] == "memory_bound").sum()
            records.append({
                "model": model_display(model),
                "stage": stage_display(stage_key),
                "n_gemm_kernels": n,
                "median_flop_per_kernel": float(np.median(sdf["total_flops"])),
                "mean_flop_per_kernel": float(np.mean(sdf["total_flops"])),
                "median_ai": float(np.median(sdf["arithmetic_intensity"])),
                "mean_ai": float(np.mean(sdf["arithmetic_intensity"])),
                "p25_ai": float(np.percentile(sdf["arithmetic_intensity"], 25)),
                "p75_ai": float(np.percentile(sdf["arithmetic_intensity"], 75)),
                "memory_bound_n": int(n_mb),
                "compute_bound_n": int(n - n_mb),
                "memory_bound_pct": round(n_mb / n * 100, 1),
                "compute_bound_pct": round((n - n_mb) / n * 100, 1),
                "memory_bound_gpu_time_pct": round(
                    sdf[sdf["bound_type"] == "memory_bound"]["duration_sec"].sum()
                    / sdf["duration_sec"].sum() * 100, 1
                ) if sdf["duration_sec"].sum() > 0 else 0,
                "total_gpu_time_ms": round(sdf["duration_sec"].sum() * 1e3, 3),
            })

    tdf = pd.DataFrame(records)
    csv_path = out_dir / "roofline_gemm_summary_table.csv"
    tdf.to_csv(csv_path, index=False)
    print(f"  Saved {csv_path}")

    # Pretty print
    print("\n  GEMM Summary Table:")
    print(f"  {'Model':<10} {'Stage':<15} {'#GEMM':>6} {'Med AI':>8} "
          f"{'Med FLOP':>12} {'MB%':>6} {'MB Time%':>9}")
    print("  " + "-" * 70)
    for _, r in tdf.iterrows():
        print(f"  {r['model']:<10} {r['stage']:<15} {r['n_gemm_kernels']:>6} "
              f"{r['median_ai']:>8.1f} {r['median_flop_per_kernel']:>12.0f} "
              f"{r['memory_bound_pct']:>5.1f}% {r['memory_bound_gpu_time_pct']:>8.1f}%")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fig A (Appendix): TensorRT Action Head Comparison
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def figA_tensorrt_action_head(roofline_dir: Path, trt_dir: Path, out_dir: Path):
    """Eager vs TensorRT action head comparison for GR00T and OpenPI.
    Shows only Kernel Count metric."""
    _apply_style()

    trt_models = ["groot", "openpi"]
    eager_stats = {}
    trt_stats = {}

    # Load eager statistics
    for model in trt_models:
        eager_path = roofline_dir / f"{model}_RTX4090_default_eager_roofline_statistics.json"
        if not eager_path.exists():
            print(f"  [WARN] Eager stats not found: {eager_path}")
            return
        with open(eager_path) as f:
            eager_stats[model] = json.load(f)

    # Load TRT statistics
    for model in trt_models:
        trt_path = trt_dir / f"{model}_RTX4090_default_tensorrt_roofline_statistics.json"
        if not trt_path.exists():
            print(f"  [WARN] TRT stats not found: {trt_path}")
            return
        with open(trt_path) as f:
            trt_stats[model] = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=False)

    bar_color_eager = "#4C72B0"
    bar_color_trt = "#C44E52"

    for idx, (model, ax) in enumerate(zip(trt_models, axes)):
        eager_ah = eager_stats[model]["stages"]["action_head"]
        trt_ah = trt_stats[model]["stages"]["action_head"]

        # Only Kernel Count
        eager_val = eager_ah["num_kernels"]
        trt_val = trt_ah["num_kernels"]

        x_pos = np.array([0])
        w = 0.30

        bars1 = ax.bar(x_pos - w / 2, [eager_val], w,
                        label="Eager", color=bar_color_eager,
                        alpha=0.9, edgecolor="black", linewidth=0.5)
        bars2 = ax.bar(x_pos + w / 2, [trt_val], w,
                        label="TensorRT", color=bar_color_trt,
                        alpha=0.9, edgecolor="black", linewidth=0.5)

        # Value labels on top
        y_max = max(eager_val, trt_val)
        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                label = f"{h:.0f}" if h >= 10 else f"{h:.1f}"
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + y_max * 0.015,
                        label,
                        ha="center", va="bottom",
                        fontsize=11, fontweight="bold")

        ax.set_title(model_display(model), fontweight="bold", fontsize=15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Kernel Count"], fontsize=12)
        ax.set_ylabel("Count" if idx == 0 else "")
        ax.legend(loc="upper right", framealpha=0.9, fontsize=12)
        ax.set_ylim(0, y_max * 1.20)
        ax.grid(axis="y", alpha=0.3)
        _clean_spines(ax)

    fig.suptitle("Action Head Roofline -- Eager vs TensorRT (RTX 4090)",
                 fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "roofline_figA_tensorrt_action_head")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Generate roofline analysis figures for the paper")
    parser.add_argument("--roofline-dir", type=str, default=".",
                        help="Directory containing *_roofline.csv files")
    parser.add_argument("--trt-dir", type=str, default="results/roofline_action_head_tensorrt",
                        help="Directory containing TensorRT roofline data")
    parser.add_argument("--out-dir", type=str, default="docs",
                        help="Output directory for figures")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model names to include (auto-detect if omitted)")
    args = parser.parse_args()

    roofline_dir = Path(args.roofline_dir)
    trt_dir = Path(args.trt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not roofline_dir.exists():
        sys.exit(f"[ERROR] Roofline directory not found: {roofline_dir}")

    # Discover CSVs
    csv_map = discover_csvs(roofline_dir, args.models)
    if not csv_map:
        sys.exit(f"[ERROR] No *_roofline.csv files found in {roofline_dir}")

    models = order_models(list(csv_map.keys()))
    print(f"Models found: {[model_display(m) for m in models]}")

    # Load all data
    all_df = load_all(csv_map)
    print(f"Total kernels: {len(all_df)}")

    # Validate required columns
    required_cols = ["bound_type", "op_category", "stage", "kernel_name",
                     "total_flops", "arithmetic_intensity", "duration_sec",
                     "compute_path"]
    missing = [c for c in required_cols if c not in all_df.columns]
    if missing:
        sys.exit(f"[ERROR] Missing columns in CSV: {missing}")

    # Resolve per-model stages
    print("\n=== Stage Resolution ===")
    model_stages = get_all_model_stages(models, all_df)

    # Generate Figures
    print("\n=== Figure 1: Bound Type Breakdown by Stage ===")
    fig1_bound_type_by_stage(all_df, models, model_stages, out_dir)

    print("\n=== Figure 2: Op Category Breakdown ===")
    fig2_op_breakdown(all_df, models, model_stages, out_dir)

    print("\n=== Figure 3: GEMM Scatter ===")
    fig3_gemm_scatter(all_df, models, model_stages, out_dir)

    print("\n=== Figure 4: GEMM AI Distribution ===")
    fig4_gemm_ai_distribution(all_df, models, model_stages, out_dir)

    print("\n=== GEMM Summary Table ===")
    gemm_summary_table(all_df, models, model_stages, out_dir)

    # Appendix: TensorRT comparison
    if trt_dir.exists():
        print("\n=== Figure A: TensorRT Action Head Comparison ===")
        figA_tensorrt_action_head(roofline_dir, trt_dir, out_dir)
    else:
        print(f"\n[SKIP] TensorRT directory not found: {trt_dir}")

    print(f"\n[DONE] All outputs in {out_dir}/")


if __name__ == "__main__":
    main()