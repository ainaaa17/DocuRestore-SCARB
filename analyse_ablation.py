from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. Project settings
# ==========================================

PROJECT = Path(__file__).resolve().parent

RESULTS = PROJECT / "ablation_results"
OUTPUT = PROJECT / "ablation_analysis"

OUTPUT.mkdir(exist_ok=True)

full = pd.read_csv(
    RESULTS / "ablation_full_summary.csv"
)

roi = pd.read_csv(
    RESULTS / "ablation_roi_content_summary.csv"
)

METHODS = [
    "A - Rolling-ball",
    "B - Without selective filters",
    "C - Without thickness filtering",
    "D - Without shape filtering",
    "E - Without mask smoothing",
    "F - Full SCARB"
]

LABELS = [
    "A\nRolling-ball",
    "B\nNo selective\nfilters",
    "C\nNo thickness\nfiltering",
    "D\nNo shape\nfiltering",
    "E\nNo mask\nsmoothing",
    "F\nFull SCARB"
]

full = (
    full.set_index("method")
    .loc[METHODS]
    .reset_index()
)

roi = (
    roi.set_index("method")
    .loc[METHODS]
    .reset_index()
)

COLORS = [
    "#94A3B8",
    "#94A3B8",
    "#94A3B8",
    "#94A3B8",
    "#94A3B8",
    "#2563EB"
]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "figure.facecolor": "white"
})


# ==========================================
# 2. Reusable graph function
# ==========================================

def create_graph(
        values,
        title,
        ylabel,
        filename,
        decimals=4,
        higher_better=False,
        suffix=""
):

    values = np.asarray(values)

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    bars = ax.bar(
        LABELS,
        values,
        color=COLORS,
        edgecolor="#334155",
        linewidth=0.7
    )

    ax.set_title(
        title,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        max(values) * 1.16
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):

        ax.annotate(
            f"{value:.{decimals}f}{suffix}",
            (
                bar.get_x()
                + bar.get_width() / 2,
                bar.get_height()
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontweight="bold"
        )

    if higher_better:

        best = np.max(values)

    else:

        best = np.min(values)

    for bar, value in zip(bars, values):

        if np.isclose(
            value,
            best,
            rtol=0,
            atol=0.00000001
        ):

            bar.set_edgecolor("#15803D")
            bar.set_linewidth(2.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {path.name}")


# ==========================================
# 3. Full-document RMSE
# ==========================================

create_graph(
    full["mean_rmse"],
    "Ablation Study: Full-Document RMSE",
    "Mean RMSE (Lower is Better)",
    "ablation_full_rmse.png"
)


# ==========================================
# 4. Full-document SSIM
# ==========================================

create_graph(
    full["mean_ssim"],
    "Ablation Study: Full-Document SSIM",
    "Mean SSIM (Higher is Better)",
    "ablation_full_ssim.png",
    higher_better=True
)


# ==========================================
# 5. Graphical ROI RMSE
# ==========================================

create_graph(
    roi["mean_rmse"],
    "Ablation Study: Graphical ROI RMSE",
    "Mean RMSE (Lower is Better)",
    "ablation_roi_rmse.png"
)


# ==========================================
# 6. Graphical ROI SSIM
# ==========================================

create_graph(
    roi["mean_ssim"],
    "Ablation Study: Graphical ROI SSIM",
    "Mean SSIM (Higher is Better)",
    "ablation_roi_ssim.png",
    higher_better=True
)


# ==========================================
# 7. Processing time
# ==========================================

create_graph(
    full["mean_time"],
    "Ablation Study: Processing Time",
    "Mean Processing Time (Seconds)",
    "ablation_processing_time.png"
)


# ==========================================
# 8. Mask coverage
# ==========================================

create_graph(
    full["mean_coverage"],
    "Ablation Study: Mean Mask Coverage",
    "Mean Mask Coverage (%)",
    "ablation_mask_coverage.png",
    decimals=2,
    suffix="%"
)


# ==========================================
# 9. Component contribution analysis
# ==========================================

scarb_full = full.iloc[-1]["mean_rmse"]
scarb_roi = roi.iloc[-1]["mean_rmse"]

contributions = []

for i in range(5):

    full_baseline = full.iloc[i]["mean_rmse"]
    roi_baseline = roi.iloc[i]["mean_rmse"]

    full_gain = (
        (full_baseline - scarb_full)
        / full_baseline
        * 100
    )

    roi_gain = (
        (roi_baseline - scarb_roi)
        / roi_baseline
        * 100
    )

    contributions.append({
        "configuration": METHODS[i],
        "full_rmse_improvement": full_gain,
        "roi_rmse_improvement": roi_gain
    })

contribution_df = pd.DataFrame(
    contributions
)

contribution_df.to_csv(
    OUTPUT / "component_contributions.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

x = np.arange(5)
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    contribution_df["full_rmse_improvement"],
    width,
    label="Full Document",
    color="#2563EB"
)

bars2 = ax.bar(
    x + width / 2,
    contribution_df["roi_rmse_improvement"],
    width,
    label="Graphical ROI",
    color="#16A34A"
)

ax.axhline(
    0,
    color="black",
    linewidth=0.9
)

ax.set_xticks(x)

ax.set_xticklabels([
    "A\nRolling-ball",
    "B\nNo selective\nfilters",
    "C\nNo thickness\nfiltering",
    "D\nNo shape\nfiltering",
    "E\nNo mask\nsmoothing"
])

ax.set_title(
    "RMSE Improvement of Full SCARB "
    "Against Ablated Configurations",
    fontweight="bold",
    pad=20
)

ax.set_ylabel(
    "Relative RMSE Improvement (%)"
)

ax.legend()

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

ax.set_axisbelow(True)

for bars in [bars1, bars2]:

    for bar in bars:

        value = bar.get_height()

        ax.annotate(
            f"{value:+.2f}%",
            (
                bar.get_x()
                + bar.get_width() / 2,
                value
            ),
            xytext=(
                0,
                5 if value >= 0 else -15
            ),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

ax.set_ylim(-5, 40)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    OUTPUT / "ablation_component_contributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved: ablation_component_contributions.png"
)


# ==========================================
# 10. Completion message
# ==========================================

print("\nCOMPONENT CONTRIBUTION SUMMARY")

print(
    contribution_df.round(4)
    .to_string(index=False)
)

print(f"\nOutput folder: {OUTPUT}")

print(
    "\nAblation analysis completed successfully."
)