#!/usr/bin/env python3
"""
generate_paper_figures.py
=========================
Generate roofline analysis figures for the paper from per-kernel CSV data.
Visual style matches scripts/plot_latency_final.py.

Input (roofline/ folder):
  {model}_RTX4090_default_eager_roofline.csv
  {model}_RTX4090_default_eager_roofline_statistics.json

Output (docs/ folder):
  roofline_fig3_gemm_scatter.png

Usage:
    python scripts/generate_paper_figures.py
    python scripts/generate_paper_figures.py --roofline-dir results/roofline --out-dir docs
    python scripts/generate_paper_figures.py --models groot openpi openvla-oft cosmos-policy
"""

import argparse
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
    # 전체적인 기본 폰트 사이즈를 키웠습니다.
    matplotlib.rcParams.update({
        'font.size': 15,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 16,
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
    "openpi":         r"π$_{\mathbf{0.5}}$",
    "openvla-oft":    "Openvla-OFT",
    "cosmos-policy":  "Cosmos-Policy",
}

# Canonical model order
MODEL_ORDER = ["groot", "openpi", "openvla-oft", "cosmos-policy"]

STAGE_REGISTRY = {
    "vit":         {"display": "ViT",         "color": "#e63946", "order": 0},#2a9d8f
    "llm_prefill": {"display": "LLM Prefill", "color": "#8338EC", "order": 1},#8338EC
    "action_head": {"display": "Action Head", "color": "#3A86FF", "order": 2},#e63946
    "vae":         {"display": "VAE",         "color": "#e76f51", "order": 0},
    "dit":         {"display": "DiT",         "color": "#264653", "order": 1},
}

MODEL_STAGES = {
    "groot":         ["vit", "llm_prefill", "action_head"],
    "openpi":        ["vit", "llm_prefill", "action_head"],
    "openvla-oft":   ["vit", "llm_prefill", "action_head"],
    "cosmos-policy": ["vae", "dit"],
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

    S_MIN, S_MAX = 40, 330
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
                             figsize=(4.5 * n_models, 4.0), # 세로 크기를 약간 키워 위쪽 공간 확보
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
                       s=sizes, c=stage_color(stage_key), alpha=1.0, 
                       edgecolors="white", linewidths=0.2,
                       label=f"{stage_display(stage_key)} ({len(sdf)})",
                       zorder=5, rasterized=True)

        udf = mdf[~mdf["stage"].isin(stages)]
        if not udf.empty:
            sizes_u = _duration_to_size(udf["duration_sec"])
            ax.scatter(udf["total_flops"], udf["arithmetic_intensity"],
                       s=sizes_u, c="#cccccc", alpha=0.5, edgecolors="none",
                       label=f"Other ({len(udf)})", zorder=3, rasterized=True)

        ax.set_xscale("log")
        ax.set_yscale("log")
        if mi == 0:
            ax.set_ylabel("Arithmetic Intensity\n(FLOP/Byte)", fontsize=18) # Y축 폰트 크기 증가
        ax.set_title(model_display(model), fontweight="bold", fontsize=18, pad=5) # 제목 폰트 크기 증가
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
                markersize=7,
                markerfacecolor=stage_color(stage_key), alpha=1.0, 
                markeredgecolor="white", markeredgewidth=0.2,
                label=f"{stage_display(stage_key)} ({len(sdf)})"))
        # 하단 개별 stage legend 폰트 크기 증가
        ax.legend(handles=stage_handles, fontsize=14, loc="lower right",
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
            
            # 하드웨어 peak 라벨 폰트 크기 증가
            if mi == 0:
                # 💡 [수정됨] 텍스트 겹침을 방지하기 위해 y축 위치와 정렬 기준(va)을 분산시킵니다.
                sorted_ridges = sorted(unique_ridges.keys())
                if ridge_val == sorted_ridges[-1]:      # 가장 위 텍스트 (예: FP16)
                    y_pos = ridge_val * 1.25            # 기준선보다 살짝 띄움
                    va_align = "bottom"                 # 텍스트 박스의 하단을 좌표에 맞춤 (더 위로 올라감)
                elif ridge_val == sorted_ridges[0]:     # 가장 아래 텍스트 (예: FP32)
                    y_pos = ridge_val * 0.85            # 기준선보다 살짝 내림
                    va_align = "top"                    # 텍스트 박스의 상단을 좌표에 맞춤 (더 아래로 내려감)
                else:                                   # 중앙 텍스트 (예: BF16)
                    y_pos = ridge_val                   # 선과 일치시킴
                    va_align = "center"                 # 텍스트 박스의 중앙을 좌표에 맞춤

                ax.text(xlim[0] * 1.8, y_pos,
                        rname, fontsize=12, color="#cc0000", alpha=0.7,
                        ha="left", va=va_align, style="italic",  # 계산된 정렬(va_align) 적용
                        bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                  ec="none", alpha=0.85),
                        zorder=11)

    # Size legend (GPU Duration)
    dur_median = gemm_df["duration_sec"].median()
    size_legend_vals = [global_dur_min, dur_median, global_dur_max]
    size_legend_handles = []
    for dur_val in size_legend_vals:
        if dur_range <= 0:
            sz = S_MIN
        else:
            normed = (dur_val - global_dur_min) / dur_range
            sz = S_MIN + normed * (S_MAX - S_MIN)
            
        # 동그라미 마커와 글씨가 겹치지 않게 문자열 앞에 공백 3칸을 띄웁니다.
        if dur_val < 1e-3:
            lbl = f"   {dur_val * 1e6:.0f} us"
        else:
            lbl = f"   {dur_val * 1e3:.2f} ms"
            
        size_legend_handles.append(Line2D(
            [], [], marker="o", linestyle="None",
            markersize=np.sqrt(sz),
            markerfacecolor="#888888", alpha=0.6,
            markeredgecolor="white", markeredgewidth=0.3,
            label=lbl))
            
    fig.supxlabel("FLOP / kernel", fontsize=18, y=0.09)

    # 범례를 완벽하게 한 줄로 만들기 위해 텍스트 전용 proxy 핸들을 리스트 앞에 추가합니다.
    title_proxy = Line2D([], [], linestyle="none", marker="none", label="GPU Duration:")
    legend_handles_single_line = [title_proxy] + size_legend_handles

    # handlelength와 handletextpad를 0으로 줘서 proxy 왼쪽의 빈 마커 공간을 완전히 없앱니다.
    fig.legend(handles=legend_handles_single_line, 
               fontsize=16,
               loc="upper right", bbox_to_anchor=(0.99, 1.02),
               ncol=len(legend_handles_single_line),
               frameon=True, framealpha=0.9,
               handlelength=0, handletextpad=0, 
               columnspacing=1.0, borderpad=0.5) 

    # 범례가 그래프 상단 밖으로 나가서 잘리는 현상을 막기 위해 위쪽에 여백(rect)을 줍니다
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, out_dir, "roofline_fig3_gemm_scatter")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Generate roofline analysis figures for the paper")
    parser.add_argument("--roofline-dir", type=str, default=".",
                        help="Directory containing *_roofline.csv files")
    parser.add_argument("--out-dir", type=str, default="docs",
                        help="Output directory for figures")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model names to include (auto-detect if omitted)")
    args = parser.parse_args()

    roofline_dir = Path(args.roofline_dir)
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

    # Generate Figure 3
    print("\n=== Figure 3: GEMM Scatter ===")
    fig3_gemm_scatter(all_df, models, model_stages, out_dir)

    print(f"\n[DONE] All outputs in {out_dir}/")


if __name__ == "__main__":
    main()