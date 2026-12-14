# -*- coding: utf-8 -*-
"""
Comprehensive MM/GBSA sampling-uncertainty analysis
===================================================

Input directory layout:
ROOT_DIR/
    S1669/
        gbsa/result1/energy.csv
        gbsa1/result1/energy.csv
    S1688/
        gbsa/result1/energy.csv
        gbsa1/result1/energy.csv
    ...

The script reads ONLY the DELTA TOTAL column under
"DELTA Energy Terms". It does not substitute Complex TOTAL.

For each trajectory it generates:
1. Frame-level DELTA TOTAL time series.
2. Cumulative mean DELTA TOTAL.
3. Non-overlapping block-averaging statistics.
4. Approximate integrated autocorrelation time (IAT).

Figures (PNG 600 dpi + SVG):
A. 15-panel time-series plot (two replicates per compound).
B. 15-panel cumulative-mean plot (two replicates per compound).
C. One combined Block SEM plot containing all compounds/replicates.

Important:
- The 300 extracted snapshots span 30 ns at 0.1 ns spacing.
- The plotted time axis is elapsed time within the analyzed 30 ns interval.
- Block SEM is a diagnostic estimate; it is not automatically a
  statistically reliable uncertainty if blocks remain correlated.
- IAT and effective sample size are approximate diagnostics.
"""

from pathlib import Path
import csv
import math
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# 1. USER CONFIGURATION
# ============================================================

# Set this to the directory containing the compound folders.
# Example A:
ROOT_DIR = Path(
    r"C:\Users\10576\Desktop\FINAL_SDF\md_gbsa\md\gbsa"
)

# Example B (if your compound folders are directly under E:\OGT_MD_results):
# ROOT_DIR = Path(r"E:\OGT_MD_results")

OUTPUT_DIR = ROOT_DIR / "MMGBSA_block_averaging1"
FIG_DIR = OUTPUT_DIR / "figures"

REPLICATES = ("gbsa", "gbsa1")

# One selected energy snapshot every 0.1 ns; 300 snapshots = 30 ns.
FRAME_INTERVAL_NS = 0.1
EXPECTED_FRAMES = 300

# Non-overlapping block sizes used for the main block analysis.
# 5, 10, 20, 30, 50, 60 frames correspond to
# 0.5, 1, 2, 3, 5, 6 ns.
BLOCK_SIZES_FRAMES = (5, 10, 20, 30, 50, 60)

# Use 1 ns blocks for the block-mean overlay in the time-series figure.
TIME_SERIES_BLOCK_NS = 1.0

# Plot settings.
DPI = 600
N_COLUMNS = 5

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "svg.fonttype": "none",
    "axes.linewidth": 0.9,
    "figure.dpi": 150,
})


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def normalize_header(value):
    """Normalize a column name for robust matching."""
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value).lower()
    ).strip()


def detect_delimiter(line):
    """Detect the delimiter used in a CSV-like row."""
    candidates = [",", "\t", ";"]
    return max(candidates, key=lambda sep: line.count(sep))


def safe_float(value):
    """Convert a field to float; return None if conversion fails."""
    try:
        value = str(value).strip().replace('"', "")
        if value == "":
            return None
        result = float(value)
        return result if np.isfinite(result) else None
    except (ValueError, TypeError):
        return None


# ============================================================
# 3. READ DELTA TOTAL FROM THE FOUR-SECTION ENERGY FILE
# ============================================================

def read_delta_total(file_path):
    """
    Read Frame and DELTA TOTAL from the DELTA Energy Terms section.

    Expected sections in the file:
      - Complex Energy Terms
      - Receptor Energy Terms
      - Ligand Energy Terms
      - DELTA Energy Terms

    Only the fourth section is used for binding-energy analysis.
    """

    text = file_path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )
    lines = text.splitlines()

    # Find the DELTA Energy Terms section.
    marker_positions = [
        i for i, line in enumerate(lines)
        if "delta energy terms" in line.lower()
    ]

    if not marker_positions:
        raise ValueError(
            "The 'DELTA Energy Terms' section was not found."
        )

    # Use the last matching marker in case the phrase occurs elsewhere.
    search_start = marker_positions[-1] + 1

    header_idx = None
    delimiter = ","
    frame_idx = None
    delta_idx = None

    # Locate the header row containing Frame and DELTA TOTAL.
    for i in range(search_start, len(lines)):
        line = lines[i].strip()
        if not line:
            continue

        sep = detect_delimiter(line)

        try:
            row = next(csv.reader([line], delimiter=sep))
        except Exception:
            continue

        normalized = [normalize_header(x) for x in row]

        frame_candidates = [
            j for j, name in enumerate(normalized)
            if name == "frame" or name.startswith("frame ")
        ]

        delta_candidates = [
            j for j, name in enumerate(normalized)
            if name == "delta total"
        ]

        if frame_candidates and delta_candidates:
            header_idx = i
            delimiter = sep
            frame_idx = frame_candidates[0]
            delta_idx = delta_candidates[0]
            break

    if header_idx is None:
        raise ValueError(
            "Could not locate a header containing both "
            "'Frame' and 'DELTA TOTAL' within DELTA Energy Terms."
        )

    frames = []
    values = []

    # Read numerical rows after the header.
    for line in lines[header_idx + 1:]:
        if not line.strip():
            if values:
                continue
            continue

        try:
            row = next(csv.reader([line], delimiter=delimiter))
        except Exception:
            if values:
                break
            continue

        required_idx = max(frame_idx, delta_idx)

        if len(row) <= required_idx:
            if values:
                break
            continue

        frame_value = safe_float(row[frame_idx])
        delta_value = safe_float(row[delta_idx])

        if frame_value is None or delta_value is None:
            if values:
                break
            continue

        frames.append(int(frame_value))
        values.append(float(delta_value))

    if len(values) < 2:
        raise ValueError(
            "Fewer than two valid DELTA TOTAL observations were read."
        )

    frames = np.asarray(frames, dtype=int)
    values = np.asarray(values, dtype=float)

    if len(np.unique(frames)) != len(frames):
        raise ValueError("Duplicate frame numbers detected.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite DELTA TOTAL values detected.")

    return frames, values


# ============================================================
# 4. AUTOCORRELATION DIAGNOSTIC
# ============================================================

def estimate_iat_frames(values):
    """
    Approximate integrated autocorrelation time in units of frames.

    Uses an initial-positive paired autocorrelation sum.
    This is a diagnostic approximation, not a proof of convergence.
    """

    x = np.asarray(values, dtype=float)
    n = len(x)

    if n < 3:
        return float("nan")

    x = x - np.mean(x)
    denominator = float(np.dot(x, x))

    if denominator <= 0:
        return float("nan")

    max_lag = min(n // 2, 100)
    acf = [1.0]

    for lag in range(1, max_lag + 1):
        acf_lag = float(
            np.dot(x[:-lag], x[lag:]) / denominator
        )
        acf.append(acf_lag)

    paired_sum = 0.0

    # Sum adjacent positive ACF pairs: (rho1+rho2), (rho3+rho4), ...
    for lag in range(1, len(acf) - 1, 2):
        pair = acf[lag] + acf[lag + 1]
        if pair <= 0:
            break
        paired_sum += pair

    tau = 1.0 + 2.0 * paired_sum
    return max(float(tau), 1.0)


# ============================================================
# 5. ANALYZE ONE TRAJECTORY
# ============================================================

def analyze_trajectory(compound, replicate, file_path):
    frames, values = read_delta_total(file_path)
    n = len(values)

    if n != EXPECTED_FRAMES:
        warnings.warn(
            f"{compound}/{replicate}: expected {EXPECTED_FRAMES} "
            f"frames, but found {n}."
        )

    # Relative elapsed time within the analyzed interval:
    # 0.1, 0.2, ..., 30.0 ns for 300 snapshots.
    elapsed_time = (
        np.arange(1, n + 1, dtype=float) * FRAME_INTERVAL_NS
    )

    mean_value = float(np.mean(values))
    sd_value = float(np.std(values, ddof=1))
    snapshot_sem = float(sd_value / math.sqrt(n))

    iat_frames = estimate_iat_frames(values)
    iat_ns = (
        iat_frames * FRAME_INTERVAL_NS
        if np.isfinite(iat_frames)
        else float("nan")
    )
    n_effective = (
        n / iat_frames
        if np.isfinite(iat_frames) and iat_frames > 0
        else float("nan")
    )

    overview = {
        "Compound": compound,
        "Replicate": replicate,
        "Source_file": str(file_path),
        "N_frames": n,
        "Frame_start": int(frames[0]),
        "Frame_end": int(frames[-1]),
        "Analyzed_interval_ns": n * FRAME_INTERVAL_NS,
        "Mean_DELTA_TOTAL": mean_value,
        "Snapshot_SD": sd_value,
        "Snapshot_SEM": snapshot_sem,
        "IAT_frames_estimate": iat_frames,
        "IAT_ns_estimate": iat_ns,
        "N_effective_approx": n_effective,
    }

    # Full frame-level records.
    timeseries_rows = []
    for frame, time_ns, energy in zip(frames, elapsed_time, values):
        timeseries_rows.append({
            "Compound": compound,
            "Replicate": replicate,
            "Frame": int(frame),
            "Elapsed_time_ns": float(time_ns),
            "DELTA_TOTAL": float(energy),
        })

    # Cumulative mean at every sampled time point.
    cumulative_values = np.cumsum(values) / np.arange(1, n + 1)

    cumulative_rows = []
    for frame, time_ns, cumulative_mean in zip(
        frames, elapsed_time, cumulative_values
    ):
        cumulative_rows.append({
            "Compound": compound,
            "Replicate": replicate,
            "Frame": int(frame),
            "Elapsed_time_ns": float(time_ns),
            "Cumulative_mean_DELTA_TOTAL": float(cumulative_mean),
            "Final_trajectory_mean": mean_value,
        })

    # Block averaging.
    block_rows = []
    block_means_rows = []

    for block_size in BLOCK_SIZES_FRAMES:
        n_blocks = n // block_size
        used_frames = n_blocks * block_size

        if n_blocks < 2:
            continue

        block_array = values[:used_frames].reshape(
            n_blocks, block_size
        )
        block_means = block_array.mean(axis=1)

        block_sd = float(np.std(block_means, ddof=1))
        block_sem = float(block_sd / math.sqrt(n_blocks))
        block_duration = block_size * FRAME_INTERVAL_NS

        block_rows.append({
            **overview,
            "Block_size_frames": block_size,
            "Block_duration_ns": block_duration,
            "N_blocks": n_blocks,
            "Block_mean": float(np.mean(block_means)),
            "Block_mean_SD": block_sd,
            "Block_SEM": block_sem,
            "Discarded_remainder_frames": n - used_frames,
        })

        for block_idx, block_mean in enumerate(block_means, start=1):
            start_idx = (block_idx - 1) * block_size
            end_idx = block_idx * block_size - 1

            block_means_rows.append({
                "Compound": compound,
                "Replicate": replicate,
                "Block_size_frames": block_size,
                "Block_duration_ns": block_duration,
                "Block_number": block_idx,
                "Frame_start": int(frames[start_idx]),
                "Frame_end": int(frames[end_idx]),
                "Elapsed_time_start_ns": float(
                    elapsed_time[start_idx]
                ),
                "Elapsed_time_end_ns": float(
                    elapsed_time[end_idx]
                ),
                "Block_mean_DELTA_TOTAL": float(block_mean),
            })

    # 5 ns window summaries to help inspect time-dependent changes.
    window_rows = []
    window_size = max(
        1, int(round(5.0 / FRAME_INTERVAL_NS))
    )

    for start in range(0, n, window_size):
        end = min(start + window_size, n)
        window_values = values[start:end]

        if len(window_values) == 0:
            continue

        window_rows.append({
            "Compound": compound,
            "Replicate": replicate,
            "Window_start_ns": float(elapsed_time[start]),
            "Window_end_ns": float(elapsed_time[end - 1]),
            "N_frames": len(window_values),
            "Window_mean_DELTA_TOTAL": float(
                np.mean(window_values)
            ),
            "Window_SD": float(
                np.std(window_values, ddof=1)
                if len(window_values) > 1 else 0.0
            ),
        })

    return (
        overview,
        timeseries_rows,
        cumulative_rows,
        block_rows,
        block_means_rows,
        window_rows,
    )


# ============================================================
# 6. COMMON FIGURE UTILITIES
# ============================================================

def save_png_svg(fig, stem):
    """Save a figure in 600-dpi PNG and vector SVG formats."""
    fig.savefig(
        FIG_DIR / f"{stem}.png",
        dpi=DPI,
        bbox_inches="tight"
    )
    fig.savefig(
        FIG_DIR / f"{stem}.svg",
        format="svg",
        bbox_inches="tight"
    )
    plt.close(fig)


def get_compound_order(dataframe):
    """Return a stable sorted list of compound names."""
    return sorted(dataframe["Compound"].dropna().unique())


# ============================================================
# 7. FIGURE A: FULL 30 ns ENERGY TIME SERIES
# ============================================================

def plot_energy_time_series(timeseries_df, block_means_df):
    """
    15-panel figure:
      - Thin lines: frame-level DELTA TOTAL.
      - Markers/lines: 1 ns block means.
      - Blue: gbsa.
      - Orange: gbsa1.
    """

    if timeseries_df.empty:
        print("[Skip] No time-series data.")
        return

    compounds = get_compound_order(timeseries_df)
    n_compounds = len(compounds)

    ncols = N_COLUMNS
    nrows = math.ceil(n_compounds / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(19, 3.25 * nrows),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    axes = axes.flatten()

    replicate_colors = {
        "gbsa": "#2878B5",
        "gbsa1": "#E67E22",
    }

    for panel_idx, compound in enumerate(compounds):
        ax = axes[panel_idx]

        for replicate in REPLICATES:
            sub = timeseries_df[
                (timeseries_df["Compound"] == compound)
                & (timeseries_df["Replicate"] == replicate)
            ].sort_values("Elapsed_time_ns")

            if sub.empty:
                continue

            color = replicate_colors[replicate]

            # Raw frame-level energy trace.
            ax.plot(
                sub["Elapsed_time_ns"],
                sub["DELTA_TOTAL"],
                color=color,
                linewidth=0.65,
                alpha=0.35,
            )

            # Overlay non-overlapping 1 ns block means.
            block_sub = block_means_df[
                (block_means_df["Compound"] == compound)
                & (block_means_df["Replicate"] == replicate)
                & (
                    np.isclose(
                        block_means_df["Block_duration_ns"],
                        TIME_SERIES_BLOCK_NS
                    )
                )
            ].sort_values("Block_number")

            if not block_sub.empty:
                x_mid = (
                    block_sub["Elapsed_time_start_ns"].to_numpy()
                    + block_sub["Elapsed_time_end_ns"].to_numpy()
                ) / 2.0

                ax.plot(
                    x_mid,
                    block_sub["Block_mean_DELTA_TOTAL"],
                    color=color,
                    linewidth=1.6,
                    marker="o",
                    markersize=2.8,
                    alpha=0.95,
                )

        ax.set_title(compound, fontweight="bold", pad=5)
        ax.set_xlim(0, 30)
        ax.grid(
            True,
            linestyle="--",
            linewidth=0.45,
            alpha=0.28
        )
        ax.tick_params(labelsize=7)

    for idx in range(n_compounds, len(axes)):
        axes[idx].set_visible(False)

    fig.supxlabel(
        "Elapsed time within the analyzed 30 ns interval (ns)",
        fontsize=12,
        y=0.025
    )
    fig.supylabel(
        "MM/GBSA binding energy, ΔG (kcal/mol)",
        fontsize=12,
        x=0.012
    )

    legend_handles = [
        Line2D(
            [0], [0],
            color=replicate_colors["gbsa"],
            linewidth=1.6,
            label="gbsa"
        ),
        Line2D(
            [0], [0],
            color=replicate_colors["gbsa1"],
            linewidth=1.6,
            label="gbsa1"
        ),
        Line2D(
            [0], [0],
            color="black",
            linewidth=0.7,
            alpha=0.45,
            label="Frame-level energy"
        ),
        Line2D(
            [0], [0],
            color="black",
            linewidth=1.5,
            marker="o",
            markersize=3,
            label="1 ns block mean"
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        frameon=False,
        fontsize=9,
    )

    fig.suptitle(
        "MM/GBSA energy time series over the analyzed 30 ns interval",
        fontsize=14,
        y=1.035
    )

    fig.tight_layout(
        rect=[0.035, 0.055, 1.0, 0.965]
    )

    save_png_svg(fig, "Figure_A_DELTA_TOTAL_time_series")

    print("[Figure] Figure_A_DELTA_TOTAL_time_series")


# ============================================================
# 8. FIGURE B: CUMULATIVE MEAN CONVERGENCE
# ============================================================

def plot_cumulative_mean(cumulative_df):
    """
    15-panel cumulative mean plot:
      x = elapsed time (0-30 ns)
      y = cumulative mean DELTA TOTAL
      Each panel contains both independent replicates.
      Horizontal dashed line = final mean of that trajectory.
    """

    if cumulative_df.empty:
        print("[Skip] No cumulative-mean data.")
        return

    compounds = get_compound_order(cumulative_df)
    n_compounds = len(compounds)

    ncols = N_COLUMNS
    nrows = math.ceil(n_compounds / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(19, 3.25 * nrows),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    axes = axes.flatten()

    replicate_colors = {
        "gbsa": "#2878B5",
        "gbsa1": "#E67E22",
    }

    for panel_idx, compound in enumerate(compounds):
        ax = axes[panel_idx]

        for replicate in REPLICATES:
            sub = cumulative_df[
                (cumulative_df["Compound"] == compound)
                & (cumulative_df["Replicate"] == replicate)
            ].sort_values("Elapsed_time_ns")

            if sub.empty:
                continue

            color = replicate_colors[replicate]

            ax.plot(
                sub["Elapsed_time_ns"],
                sub["Cumulative_mean_DELTA_TOTAL"],
                color=color,
                linewidth=1.5,
                label=replicate,
            )

            final_mean = float(
                sub["Final_trajectory_mean"].iloc[-1]
            )

            ax.axhline(
                final_mean,
                color=color,
                linestyle=":",
                linewidth=0.8,
                alpha=0.75,
            )

        ax.set_title(compound, fontweight="bold", pad=5)
        ax.set_xlim(0, 30)
        ax.grid(
            True,
            linestyle="--",
            linewidth=0.45,
            alpha=0.28
        )
        ax.tick_params(labelsize=7)

    for idx in range(n_compounds, len(axes)):
        axes[idx].set_visible(False)

    fig.supxlabel(
        "Elapsed time within the analyzed 30 ns interval (ns)",
        fontsize=12,
        y=0.025
    )
    fig.supylabel(
        "Cumulative mean ΔG (kcal/mol)",
        fontsize=12,
        x=0.012
    )

    legend_handles = [
        Line2D(
            [0], [0],
            color=replicate_colors["gbsa"],
            linewidth=1.6,
            label="gbsa"
        ),
        Line2D(
            [0], [0],
            color=replicate_colors["gbsa1"],
            linewidth=1.6,
            label="gbsa1"
        ),
        Line2D(
            [0], [0],
            color="black",
            linestyle=":",
            linewidth=0.9,
            label="Final trajectory mean"
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    fig.suptitle(
        "Cumulative mean convergence of MM/GBSA energies",
        fontsize=14,
        y=1.035
    )

    fig.tight_layout(
        rect=[0.035, 0.055, 1.0, 0.965]
    )

    save_png_svg(fig, "Figure_B_cumulative_mean_convergence")

    print("[Figure] Figure_B_cumulative_mean_convergence")


# ============================================================
# 9. FIGURE C: ALL COMPOUNDS IN ONE BLOCK SEM FIGURE
# ============================================================

def plot_all_compounds_block_sem(block_df):
    """
    One coordinate system:
      - 15 colors = 15 compounds.
      - Solid = gbsa.
      - Dashed = gbsa1.
      - x = block duration.
      - y = block SEM.
    """

    if block_df.empty:
        print("[Skip] No block-averaging data.")
        return

    compounds = get_compound_order(block_df)

    fig, ax = plt.subplots(figsize=(16, 9))

    cmap = plt.get_cmap("tab20", max(len(compounds), 1))
    compound_colors = {
        compound: cmap(i)
        for i, compound in enumerate(compounds)
    }

    replicate_styles = {
        "gbsa": "-",
        "gbsa1": "--",
    }

    for compound in compounds:
        color = compound_colors[compound]

        for replicate in REPLICATES:
            sub = block_df[
                (block_df["Compound"] == compound)
                & (block_df["Replicate"] == replicate)
            ].sort_values("Block_duration_ns")

            if sub.empty:
                continue

            ax.plot(
                sub["Block_duration_ns"],
                sub["Block_SEM"],
                color=color,
                linestyle=replicate_styles[replicate],
                linewidth=1.65,
                marker="o",
                markersize=4,
                alpha=0.9,
            )

    replicate_handles = [
        Line2D(
            [0], [0],
            color="black",
            linestyle="-",
            linewidth=2,
            label="gbsa"
        ),
        Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            linewidth=2,
            label="gbsa1"
        ),
    ]

    replicate_legend = ax.legend(
        handles=replicate_handles,
        title="Independent replicate",
        loc="upper left",
        frameon=False,
        fontsize=9,
        title_fontsize=9,
    )
    ax.add_artist(replicate_legend)

    compound_handles = [
        Line2D(
            [0], [0],
            color=compound_colors[c],
            linewidth=2,
            label=c
        )
        for c in compounds
    ]

    ax.legend(
        handles=compound_handles,
        title="Compound",
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        frameon=False,
        fontsize=8,
        title_fontsize=9,
        ncol=1,
    )

    durations = sorted(
        block_df["Block_duration_ns"].unique()
    )

    ax.set_xticks(durations)
    ax.set_xticklabels([f"{x:g}" for x in durations])
    ax.set_xlim(min(durations) - 0.2, max(durations) + 0.2)
    ax.set_ylim(bottom=0)

    ax.set_xlabel("Block duration (ns)", fontsize=12, labelpad=9)
    ax.set_ylabel("Block SEM (kcal/mol)", fontsize=12, labelpad=9)
    ax.set_title(
        "Block-averaging analysis of MM/GBSA energies",
        fontsize=14,
        pad=15
    )

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.3
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.81,
        bottom=0.12,
        top=0.90
    )

    save_png_svg(fig, "Figure_C_all_compounds_Block_SEM")

    print("[Figure] Figure_C_all_compounds_Block_SEM")


# ============================================================
# 10. OPTIONAL: 15-PANEL BLOCK SEM FIGURE
# ============================================================

def plot_block_sem_facets(block_df):
    """Generate one small panel per compound."""

    if block_df.empty:
        return

    compounds = get_compound_order(block_df)
    n_compounds = len(compounds)

    ncols = N_COLUMNS
    nrows = math.ceil(n_compounds / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(18, 3.1 * nrows),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    axes = axes.flatten()

    styles = {
        "gbsa": "-",
        "gbsa1": "--",
    }

    colors = {
        "gbsa": "#2878B5",
        "gbsa1": "#E67E22",
    }

    for i, compound in enumerate(compounds):
        ax = axes[i]

        for replicate in REPLICATES:
            sub = block_df[
                (block_df["Compound"] == compound)
                & (block_df["Replicate"] == replicate)
            ].sort_values("Block_duration_ns")

            if sub.empty:
                continue

            ax.plot(
                sub["Block_duration_ns"],
                sub["Block_SEM"],
                color=colors[replicate],
                linestyle=styles[replicate],
                marker="o",
                markersize=3,
                linewidth=1.35,
                label=replicate,
            )

        ax.set_title(compound, fontweight="bold")
        ax.set_xticks(
            sorted(block_df["Block_duration_ns"].unique())
        )
        ax.set_xticklabels([
            f"{x:g}"
            for x in sorted(block_df["Block_duration_ns"].unique())
        ])
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)

    for i in range(n_compounds, len(axes)):
        axes[i].set_visible(False)

    fig.supxlabel("Block duration (ns)", fontsize=12)
    fig.supylabel("Block SEM (kcal/mol)", fontsize=12)

    handles = [
        Line2D(
            [0], [0],
            color=colors["gbsa"],
            linestyle="-",
            marker="o",
            label="gbsa"
        ),
        Line2D(
            [0], [0],
            color=colors["gbsa1"],
            linestyle="--",
            marker="o",
            label="gbsa1"
        ),
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False
    )

    fig.suptitle(
        "Block SEM by OGT–ligand complex",
        fontsize=14,
        y=1.04
    )

    fig.tight_layout(rect=[0.035, 0.035, 1, 0.97])

    save_png_svg(fig, "Figure_D_block_SEM_15_compounds_facets")

    print("[Figure] Figure_D_block_SEM_15_compounds_facets")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    if not ROOT_DIR.exists():
        raise FileNotFoundError(
            f"ROOT_DIR does not exist:\n{ROOT_DIR}\n"
            "Please edit ROOT_DIR at the top of this script."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    overview_all = []
    timeseries_all = []
    cumulative_all = []
    block_all = []
    block_means_all = []
    window_all = []
    errors = []

    # Only inspect immediate subdirectories of ROOT_DIR.
    compound_dirs = sorted(
        p for p in ROOT_DIR.iterdir()
        if p.is_dir()
        and any((p / rep).is_dir() for rep in REPLICATES)
    )

    print("=" * 72)
    print("COMPREHENSIVE MM/GBSA SAMPLING-UNCERTAINTY ANALYSIS")
    print("=" * 72)
    print(f"Root directory: {ROOT_DIR}")
    print(f"Compound folders found: {len(compound_dirs)}")
    print(f"Replicates: {REPLICATES}")
    print(f"Expected frames per trajectory: {EXPECTED_FRAMES}")
    print(f"Frame interval: {FRAME_INTERVAL_NS} ns")
    print(f"Expected analyzed interval: "
          f"{EXPECTED_FRAMES * FRAME_INTERVAL_NS:.1f} ns")

    for compound_dir in compound_dirs:
        compound = compound_dir.name

        for replicate in REPLICATES:

            # Exact required layout:
            # compound/gbsa/result1/energy.csv
            # compound/gbsa1/result1/energy.csv
            energy_file = (
                compound_dir
                / replicate
                / "result1"
                / "energy.csv"
            )

            if not energy_file.is_file():
                errors.append({
                    "Compound": compound,
                    "Replicate": replicate,
                    "Issue": f"Missing file: {energy_file}",
                })
                print(f"[Missing] {compound}/{replicate}/result1/energy.csv")
                continue

            print(f"[Processing] {compound} / {replicate}")

            try:
                (
                    overview,
                    timeseries_rows,
                    cumulative_rows,
                    block_rows,
                    block_means_rows,
                    window_rows,
                ) = analyze_trajectory(
                    compound,
                    replicate,
                    energy_file
                )

                overview_all.append(overview)
                timeseries_all.extend(timeseries_rows)
                cumulative_all.extend(cumulative_rows)
                block_all.extend(block_rows)
                block_means_all.extend(block_means_rows)
                window_all.extend(window_rows)

                print(
                    f"    N={overview['N_frames']}; "
                    f"Mean={overview['Mean_DELTA_TOTAL']:.4f}; "
                    f"SD={overview['Snapshot_SD']:.4f}; "
                    f"IAT~{overview['IAT_ns_estimate']:.3f} ns"
                )

            except Exception as exc:
                errors.append({
                    "Compound": compound,
                    "Replicate": replicate,
                    "Issue": str(exc),
                })
                print(f"[ERROR] {compound}/{replicate}: {exc}")

    # Convert results to DataFrames.
    overview_df = pd.DataFrame(overview_all)
    timeseries_df = pd.DataFrame(timeseries_all)
    cumulative_df = pd.DataFrame(cumulative_all)
    block_df = pd.DataFrame(block_all)
    block_means_df = pd.DataFrame(block_means_all)
    window_df = pd.DataFrame(window_all)
    errors_df = pd.DataFrame(errors)

    # Export all numerical results.
    outputs = {
        "trajectory_overview.csv": overview_df,
        "delta_total_timeseries.csv": timeseries_df,
        "cumulative_mean_timeseries.csv": cumulative_df,
        "block_averaging_summary.csv": block_df,
        "block_means_long.csv": block_means_df,
        "time_window_summary_5ns.csv": window_df,
        "processing_issues.csv": errors_df,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            float_format="%.8f"
        )

    print("\nCSV files exported.")

    # Generate figures if data are available.
    if not timeseries_df.empty:
        print("\nGenerating Figure A: energy time series...")
        plot_energy_time_series(
            timeseries_df,
            block_means_df
        )

    if not cumulative_df.empty:
        print("\nGenerating Figure B: cumulative mean...")
        plot_cumulative_mean(cumulative_df)

    if not block_df.empty:
        print("\nGenerating Figure C: combined Block SEM...")
        plot_all_compounds_block_sem(block_df)

        print("\nGenerating Figure D: 15-panel Block SEM...")
        plot_block_sem_facets(block_df)

    # Final summary.
    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETED")
    print("=" * 72)

    print(f"Compounds found: {len(compound_dirs)}")
    print(f"Processed trajectories: {len(overview_df)}")
    print(f"Frame-level energy records: {len(timeseries_df)}")
    print(f"Cumulative-mean records: {len(cumulative_df)}")
    print(f"Block-averaging rows: {len(block_df)}")
    print(f"Individual block means: {len(block_means_df)}")
    print(f"5 ns window records: {len(window_df)}")
    print(f"Issues: {len(errors_df)}")

    if not overview_df.empty:
        print("\nReplicate counts:")
        print(overview_df.groupby("Replicate").size())

        print("\nAnalyzed frame counts:")
        print(
            overview_df[
                ["Compound", "Replicate", "N_frames",
                 "Analyzed_interval_ns"]
            ].to_string(index=False)
        )

    if not block_df.empty:
        print("\nBlock SEM summary by block duration:")
        print(
            block_df.groupby("Block_duration_ns")["Block_SEM"]
            .agg(["count", "mean", "std"])
            .round(4)
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nFigure directory:")
    print(FIG_DIR)

    print("=" * 72)


if __name__ == "__main__":
    main()
