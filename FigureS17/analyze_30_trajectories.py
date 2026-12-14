# -*- coding: utf-8 -*-
"""
Complete MM/GBSA analysis for 30 trajectories (15 compounds x 2 replicates).

Expected input structure (recommended):
    MD_GBSA/
      S1014/
        gbsa/result1/energy.csv
        gbsa1/result1/energy.csv
      S1015/
        gbsa/result1/energy.csv
        gbsa1/result1/energy.csv
      ...

The script extracts the "DELTA Energy Terms" section and analyzes DELTA TOTAL,
not the absolute Complex TOTAL energy.

Requirements:
    pip install numpy pandas matplotlib openpyxl

Before running:
    1) Set ROOT_DIR below to the folder containing the 15 compound folders.
    2) Confirm FRAME_INTERVAL_NS. For 300 frames sampled every 0.1 ns over
       the final 30 ns, leave it at 0.1.
    3) Run: python analyze_30_trajectories.py
"""

from pathlib import Path
from io import StringIO
import csv
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================ USER SETTINGS ============================

ROOT_DIR = Path(r"C:\Users\10576\Desktop\FINAL_SDF\md_gbsa\md\gbsa")   # <<< CHANGE THIS to your input folder
OUTPUT_DIR = ROOT_DIR / "MMGBSA_30traj_statistics"

FRAME_INTERVAL_NS = 0.1          # 300 frames x 0.1 ns = 30 ns sampling window
EXPECTED_TRAJECTORIES = 30       # 15 compounds x 2 independent replicates

BLOCK_DURATIONS_NS = [
    0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 6.0, 10.0, 15.0
]

# If folder names are gbsa and gbsa1, these are labeled Rep1 and Rep2.
# The script also recognizes rep1/rep2, replicate1/replicate2, run1/run2.
MAKE_PLOTS = True
SAVE_EXCEL = True

# ======================================================================


DELTA_COLUMNS = [
    "VDWAALS", "EEL", "EGB", "ESURF",
    "DELTA G gas", "DELTA G solv", "DELTA TOTAL"
]
ENERGY_COLUMNS = [
    "VDWAALS", "EEL", "EGB", "ESURF",
    "DELTA G gas", "DELTA G solv", "DELTA TOTAL"
]


def log_issue(issue_list, file_path, issue, detail=""):
    issue_list.append({
        "File": str(file_path),
        "Issue": issue,
        "Detail": detail
    })


def normalize_column_name(name):
    return re.sub(r"\s+", " ", str(name).strip()).lower()


def parse_delta_energy_terms(file_path):
    """
    Read only the DELTA Energy Terms table from an Amber MMPBSA energy.csv.
    This avoids accidentally analyzing Complex TOTAL instead of DELTA TOTAL.
    """
    text = Path(file_path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    section_idx = None
    for i, line in enumerate(lines):
        if "DELTA Energy Terms" in line:
            section_idx = i
            break

    if section_idx is None:
        raise ValueError('Cannot find "DELTA Energy Terms" section.')

    header_idx = None
    for i in range(section_idx + 1, min(section_idx + 8, len(lines))):
        if "Frame #" in lines[i]:
            header_idx = i
            break

    if header_idx is None:
        raise ValueError('Cannot find the "Frame #" header after DELTA section.')

    # DELTA is normally the final table in the MMPBSA output.
    table_text = "\n".join(lines[header_idx:])
    df = pd.read_csv(StringIO(table_text), skipinitialspace=True)

    # Remove empty columns/rows and normalize headers.
    df = df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed", case=False)]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")

    # Match column names without depending on capitalization or repeated spaces.
    lookup = {normalize_column_name(c): c for c in df.columns}
    required = {
        "frame #": "Frame",
        "vdwaals": "VDWAALS",
        "eel": "EEL",
        "egb": "EGB",
        "esurf": "ESURF",
        "delta g gas": "DELTA G gas",
        "delta g solv": "DELTA G solv",
        "delta total": "DELTA TOTAL",
    }

    missing = [k for k in required if k not in lookup]
    if missing:
        raise ValueError(f"Missing required DELTA columns: {missing}; found {list(df.columns)}")

    rename_map = {lookup[k]: v for k, v in required.items()}
    df = df.rename(columns=rename_map)

    keep = list(required.values())
    df = df[keep].copy()

    for col in keep:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Frame", "DELTA TOTAL"]).copy()
    df["Frame"] = df["Frame"].astype(int)
    df = df.sort_values("Frame").drop_duplicates("Frame", keep="first").reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No valid numeric rows found in DELTA Energy Terms.")

    return df


def infer_compound_and_replicate(file_path, root_dir):
    """
    Infer compound and replicate from directory/file names.
    Preferred convention:
        compound/gbsa/.../energy.csv  -> Rep1
        compound/gbsa1/.../energy.csv -> Rep2
    """
    p = Path(file_path)
    root = Path(root_dir)

    try:
        rel = p.relative_to(root)
        parts = list(rel.parts[:-1])  # directories only
    except ValueError:
        parts = list(p.parts[:-1])

    # Compound is normally the first folder below ROOT_DIR.
    if parts:
        compound = parts[0]
    else:
        # Fallback for flat filenames such as S1014_gbsa_energy.csv
        m = re.search(r"(S\d+|[A-Za-z]+\d+)", p.stem, flags=re.I)
        compound = m.group(1) if m else p.parent.name or "UnknownCompound"

    tokens = [x.lower().replace("-", "").replace("_", "") for x in parts]
    stem = p.stem.lower().replace("-", "").replace("_", "")
    tokens.append(stem)

    replicate = None
    for token in tokens:
        if token in {"gbsa1", "rep2", "replicate2", "run2", "traj2", "md2"}:
            replicate = "Rep2"
            break
        if token in {"gbsa", "rep1", "replicate1", "run1", "traj1", "md1"}:
            replicate = "Rep1"
            break

    return str(compound), replicate


def autocorrelation_statistics(values, frame_interval_ns):
    """
    Estimate statistical inefficiency g using Geyer's initial-positive-pair
    truncation of the autocorrelation sequence.

    Definitions:
        tau_int = g / 2
        ESS = N / g
        adjusted_SEM = sample_SD / sqrt(ESS)

    tau_int is reported in frames and ns. This convention is stated explicitly
    so it is not confused with the statistical inefficiency g.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 4:
        return {
            "IAT_tau_frames": np.nan,
            "IAT_tau_ns": np.nan,
            "Statistical_inefficiency_g": np.nan,
            "ESS": np.nan,
            "Adjusted_SEM": np.nan,
        }

    x = x - np.mean(x)
    if np.allclose(x, 0):
        g = 1.0
    else:
        # FFT autocorrelation (biased estimator, normalized at lag 0).
        nfft = 1 << (2 * n - 1).bit_length()
        fx = np.fft.rfft(x, n=nfft)
        acov = np.fft.irfft(fx * np.conjugate(fx), n=nfft)[:n]
        if acov[0] <= 0:
            g = 1.0
        else:
            acf = acov / acov[0]

            # Initial-positive-pair sequence: (rho1+rho2), (rho3+rho4), ...
            positive_pair_sum = 0.0
            lag = 1
            while lag + 1 < n:
                pair_sum = acf[lag] + acf[lag + 1]
                if not np.isfinite(pair_sum) or pair_sum <= 0:
                    break
                positive_pair_sum += pair_sum
                lag += 2

            g = 1.0 + 2.0 * positive_pair_sum
            g = float(np.clip(g, 1.0, n))

    ess = float(n / g)
    sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
    adjusted_sem = float(sd / np.sqrt(ess)) if ess > 0 else np.nan
    tau_frames = g / 2.0

    return {
        "IAT_tau_frames": tau_frames,
        "IAT_tau_ns": tau_frames * frame_interval_ns,
        "Statistical_inefficiency_g": g,
        "ESS": ess,
        "Adjusted_SEM": adjusted_sem,
    }


def basic_statistics(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n == 0:
        return {
            "N": 0, "Mean": np.nan, "Snapshot_SD": np.nan,
            "Snapshot_SEM": np.nan, "Min": np.nan, "Median": np.nan,
            "Max": np.nan
        }

    sd = float(np.std(x, ddof=1)) if n > 1 else np.nan
    return {
        "N": n,
        "Mean": float(np.mean(x)),
        "Snapshot_SD": sd,
        "Snapshot_SEM": float(sd / np.sqrt(n)) if n > 1 else np.nan,
        "Min": float(np.min(x)),
        "Median": float(np.median(x)),
        "Max": float(np.max(x)),
    }


def analyze_blocks(values, compound, replicate, trajectory_id, frame_interval_ns):
    x = np.asarray(values, dtype=float)
    n = len(x)
    summary_rows = []
    long_rows = []

    for duration_ns in BLOCK_DURATIONS_NS:
        block_frames = max(1, int(round(duration_ns / frame_interval_ns)))
        n_blocks = n // block_frames
        used_frames = n_blocks * block_frames
        discarded = n - used_frames

        if n_blocks == 0:
            summary_rows.append({
                "Compound": compound, "Replicate": replicate,
                "Trajectory_ID": trajectory_id,
                "Block_duration_ns": duration_ns,
                "Block_size_frames": block_frames,
                "Number_of_blocks": 0,
                "Block_mean_of_means": np.nan,
                "Block_mean_SD": np.nan,
                "Block_SEM": np.nan,
                "Discarded_remainder_frames": n,
                "Reliability_note": "Insufficient frames"
            })
            continue

        used = x[:used_frames].reshape(n_blocks, block_frames)
        block_means = np.mean(used, axis=1)

        block_sd = float(np.std(block_means, ddof=1)) if n_blocks > 1 else np.nan
        block_sem = float(block_sd / np.sqrt(n_blocks)) if n_blocks > 1 else np.nan

        if n_blocks < 5:
            note = "Very few blocks; SEM is unstable"
        elif n_blocks < 10:
            note = "Limited block count; interpret cautiously"
        else:
            note = "Descriptive block estimate"

        summary_rows.append({
            "Compound": compound,
            "Replicate": replicate,
            "Trajectory_ID": trajectory_id,
            "Block_duration_ns": duration_ns,
            "Block_size_frames": block_frames,
            "Number_of_blocks": n_blocks,
            "Block_mean_of_means": float(np.mean(block_means)),
            "Block_mean_SD": block_sd,
            "Block_SEM": block_sem,
            "Discarded_remainder_frames": discarded,
            "Reliability_note": note
        })

        for block_idx, block_mean in enumerate(block_means, start=1):
            long_rows.append({
                "Compound": compound,
                "Replicate": replicate,
                "Trajectory_ID": trajectory_id,
                "Block_duration_ns": duration_ns,
                "Block_size_frames": block_frames,
                "Block_index": block_idx,
                "Start_frame_index": (block_idx - 1) * block_frames,
                "End_frame_index": block_idx * block_frames - 1,
                "Block_mean_DELTA_TOTAL": float(block_mean)
            })

    return summary_rows, long_rows


def make_output_plots(frame_data, block_summary, replicate_summary, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 30 trajectory time series, one panel per trajectory.
    ids = frame_data["Trajectory_ID"].drop_duplicates().tolist()
    ncols = 5
    nrows = int(np.ceil(len(ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.0 * nrows), squeeze=False)
    for ax, tid in zip(axes.flat, ids):
        d = frame_data[frame_data["Trajectory_ID"] == tid]
        ax.plot(d["Time_ns"], d["DELTA TOTAL"], linewidth=0.8)
        ax.set_title(tid, fontsize=9)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("ΔGbind (kcal/mol)")
        ax.grid(alpha=0.2, linestyle="--")
    for ax in axes.flat[len(ids):]:
        ax.axis("off")
    fig.suptitle("DELTA TOTAL time series for all analyzed trajectories", y=1.002)
    fig.tight_layout()
    fig.savefig(output_dir / "All_30_Trajectories_DELTA_TOTAL.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "All_30_Trajectories_DELTA_TOTAL.svg", bbox_inches="tight")
    plt.close(fig)

    # Block SEM curves for all trajectories.
    fig, ax = plt.subplots(figsize=(10, 6))
    for tid in block_summary["Trajectory_ID"].drop_duplicates():
        d = block_summary[
            (block_summary["Trajectory_ID"] == tid) &
            (block_summary["Number_of_blocks"] >= 2)
        ].sort_values("Block_duration_ns")
        if len(d):
            ax.plot(d["Block_duration_ns"], d["Block_SEM"], marker="o",
                    linewidth=1.0, markersize=3, alpha=0.75, label=tid)
    ax.set_xlabel("Block duration (ns)")
    ax.set_ylabel("Block SEM (kcal/mol)")
    ax.set_title("Block-averaging analysis across trajectories")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=6, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "Block_SEM_All_Trajectories.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "Block_SEM_All_Trajectories.svg", bbox_inches="tight")
    plt.close(fig)

    # Paired replicate mean comparison.
    if len(replicate_summary):
        d = replicate_summary.dropna(subset=["Rep1_mean_DELTA_TOTAL", "Rep2_mean_DELTA_TOTAL"]).copy()
        if len(d):
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(d))
            ax.scatter(x, d["Rep1_mean_DELTA_TOTAL"], label="Rep1", marker="o")
            ax.scatter(x, d["Rep2_mean_DELTA_TOTAL"], label="Rep2", marker="s")
            for i, row in enumerate(d.itertuples()):
                ax.plot([i, i], [row.Rep1_mean_DELTA_TOTAL, row.Rep2_mean_DELTA_TOTAL],
                        color="grey", linewidth=0.8, alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(d["Compound"], rotation=45, ha="right")
            ax.set_ylabel("Mean ΔGbind (kcal/mol)")
            ax.set_title("Independent replicate comparison")
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=0.2, linestyle="--")
            fig.tight_layout()
            fig.savefig(output_dir / "Replicate_Mean_Comparison.png", dpi=300, bbox_inches="tight")
            fig.savefig(output_dir / "Replicate_Mean_Comparison.svg", bbox_inches="tight")
            plt.close(fig)


def main():
    if not ROOT_DIR.exists():
        raise FileNotFoundError(
            f"ROOT_DIR does not exist: {ROOT_DIR}\n"
            "Please edit ROOT_DIR near the top of this script."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    issues = []

    # Search for energy CSVs and retain files containing a DELTA section.
    candidate_files = sorted(ROOT_DIR.rglob("energy*.csv"))
    if not candidate_files:
        candidate_files = sorted(ROOT_DIR.rglob("*.csv"))

    
    # ============================================================
    # Search ONLY the updated result1/energy.csv files.
    # Ignore all old result/energy.csv files.
    # ============================================================

    parsed = []

    compound_dirs = sorted(
        p for p in ROOT_DIR.iterdir()
        if p.is_dir() and p.name != OUTPUT_DIR.name
    )

    for compound_dir in compound_dirs:

        compound = compound_dir.name

        for folder_name, replicate in [
            ("gbsa", "Rep1"),
            ("gbsa1", "Rep2")
        ]:

            file_path = (
                compound_dir
                / folder_name
                / "result1"
                / "energy.csv"
            )

            if not file_path.is_file():
                log_issue(
                    issues,
                    file_path,
                    "Missing updated energy file",
                    "Expected result1/energy.csv"
                )
                print(f"[Missing] {file_path}")
                continue

            try:
                df = parse_delta_energy_terms(file_path)

                # Strictly require 300 frames.
                if len(df) != 300:
                    raise ValueError(
                        f"Expected 300 frames, found {len(df)}"
                    )

                parsed.append({
                    "path": file_path,
                    "compound": compound,
                    "replicate": replicate,
                    "data": df
                })

                print(
                    f"[Verified] {compound} | {replicate} | "
                    f"Frames={len(df)} | {file_path}"
                )

            except Exception as exc:
                log_issue(
                    issues,
                    file_path,
                    "Parsing or frame validation failed",
                    str(exc)
                )
                print(f"[Error] {file_path}: {exc}")

    if len(parsed) != EXPECTED_TRAJECTORIES:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAJECTORIES} trajectories, "
            f"but found {len(parsed)} valid trajectories. "
            "Check the printed paths and Processing_Issues.csv."
        )


    # If replicate labels cannot be read from folder names, assign Rep1/Rep2
    # by sorted file path within each compound.
    by_compound = {}
    for item in parsed:
        by_compound.setdefault(item["compound"], []).append(item)

    for compound, items in by_compound.items():
        items.sort(key=lambda z: str(z["path"]).lower())
        used_labels = [x["replicate"] for x in items]
        if any(x is None for x in used_labels):
            for idx, item in enumerate(items):
                if item["replicate"] is None:
                    item["replicate"] = f"Rep{idx + 1}"

    # Prevent duplicate compound/replicate labels from silently overwriting.
    seen = set()
    clean_items = []
    for item in parsed:
        key = (item["compound"], item["replicate"])
        if key in seen:
            log_issue(issues, item["path"], "Duplicate compound/replicate",
                      f"{key} already exists; this file was skipped.")
            continue
        seen.add(key)
        clean_items.append(item)

    trajectory_rows = []
    term_rows = []
    block_summary_rows = []
    block_long_rows = []
    frame_tables = []

    for item in clean_items:
        compound = item["compound"]
        replicate = item["replicate"]
        df = item["data"].copy()
        trajectory_id = f"{compound}_{replicate}"

        n = len(df)
        if n != 300:
            log_issue(issues, item["path"], "Unexpected frame count",
                      f"Found {n} frames; expected 300. The available frames were analyzed.")

        frame_diff = np.diff(df["Frame"].to_numpy())
        if len(frame_diff) and not np.all(frame_diff == 1):
            log_issue(issues, item["path"], "Non-consecutive frame indices",
                      "Frame spacing may not be uniform; check the original trajectory output.")

        df.insert(0, "Trajectory_ID", trajectory_id)
        df.insert(0, "Replicate", replicate)
        df.insert(0, "Compound", compound)
        df.insert(6, "Time_ns", (df["Frame"] - df["Frame"].min()) * FRAME_INTERVAL_NS)
        frame_tables.append(df)

        # Main trajectory-level statistics for DELTA TOTAL.
        total = df["DELTA TOTAL"].to_numpy(dtype=float)
        basic = basic_statistics(total)
        iat = autocorrelation_statistics(total, FRAME_INTERVAL_NS)

        mean = basic["Mean"]
        adj_sem = iat["Adjusted_SEM"]
        trajectory_rows.append({
            "Compound": compound,
            "Replicate": replicate,
            "Trajectory_ID": trajectory_id,
            "Source_file": str(item["path"]),
            "Frames": basic["N"],
            "Frame_interval_ns": FRAME_INTERVAL_NS,
            "Sampling_window_ns_approx": basic["N"] * FRAME_INTERVAL_NS,
            "DELTA_TOTAL_Mean_kcal_mol": mean,
            "DELTA_TOTAL_Snapshot_SD_kcal_mol": basic["Snapshot_SD"],
            "DELTA_TOTAL_Snapshot_SEM_kcal_mol": basic["Snapshot_SEM"],
            "DELTA_TOTAL_Autocorr_adjusted_SEM_kcal_mol": adj_sem,
            "DELTA_TOTAL_95CI_low_autocorr": mean - 1.96 * adj_sem if np.isfinite(adj_sem) else np.nan,
            "DELTA_TOTAL_95CI_high_autocorr": mean + 1.96 * adj_sem if np.isfinite(adj_sem) else np.nan,
            "DELTA_TOTAL_Min_kcal_mol": basic["Min"],
            "DELTA_TOTAL_Median_kcal_mol": basic["Median"],
            "DELTA_TOTAL_Max_kcal_mol": basic["Max"],
            "IAT_tau_frames": iat["IAT_tau_frames"],
            "IAT_tau_ns": iat["IAT_tau_ns"],
            "Statistical_inefficiency_g": iat["Statistical_inefficiency_g"],
            "Effective_sample_size_ESS": iat["ESS"],
        })

        # Full energy-term statistics, including every DELTA term.
        for term in ENERGY_COLUMNS:
            vals = df[term].to_numpy(dtype=float)
            b = basic_statistics(vals)
            a = autocorrelation_statistics(vals, FRAME_INTERVAL_NS)
            term_rows.append({
                "Compound": compound,
                "Replicate": replicate,
                "Trajectory_ID": trajectory_id,
                "Energy_term": term,
                **b,
                "IAT_tau_frames": a["IAT_tau_frames"],
                "IAT_tau_ns": a["IAT_tau_ns"],
                "Statistical_inefficiency_g": a["Statistical_inefficiency_g"],
                "ESS": a["ESS"],
                "Autocorr_adjusted_SEM": a["Adjusted_SEM"],
            })

        # Block averaging for DELTA TOTAL.
        bsum, blong = analyze_blocks(
            total, compound, replicate, trajectory_id, FRAME_INTERVAL_NS
        )
        block_summary_rows.extend(bsum)
        block_long_rows.extend(blong)

    trajectory_overview = pd.DataFrame(trajectory_rows).sort_values(
        ["Compound", "Replicate"]
    )
    term_statistics = pd.DataFrame(term_rows).sort_values(
        ["Compound", "Replicate", "Energy_term"]
    )
    block_summary = pd.DataFrame(block_summary_rows).sort_values(
        ["Compound", "Replicate", "Block_duration_ns"]
    )
    block_means_long = pd.DataFrame(block_long_rows)
    per_frame = pd.concat(frame_tables, ignore_index=True).sort_values(
        ["Compound", "Replicate", "Frame"]
    )

    # Compare the two independent replicates within each compound.
    replicate_rows = []
    for compound, d in trajectory_overview.groupby("Compound"):
        rep_means = dict(zip(d["Replicate"], d["DELTA_TOTAL_Mean_kcal_mol"]))
        rep_sds = dict(zip(d["Replicate"], d["DELTA_TOTAL_Snapshot_SD_kcal_mol"]))
        rep1 = rep_means.get("Rep1", np.nan)
        rep2 = rep_means.get("Rep2", np.nan)
        replicate_rows.append({
            "Compound": compound,
            "Rep1_mean_DELTA_TOTAL": rep1,
            "Rep2_mean_DELTA_TOTAL": rep2,
            "Rep1_snapshot_SD": rep_sds.get("Rep1", np.nan),
            "Rep2_snapshot_SD": rep_sds.get("Rep2", np.nan),
            "Rep2_minus_Rep1_kcal_mol": rep2 - rep1 if np.isfinite(rep1) and np.isfinite(rep2) else np.nan,
            "Absolute_replicate_difference_kcal_mol": abs(rep2 - rep1) if np.isfinite(rep1) and np.isfinite(rep2) else np.nan,
            "Mean_of_two_replicate_means": np.nanmean([rep1, rep2]),
            "Replicates_available": int(np.isfinite(rep1)) + int(np.isfinite(rep2)),
        })
    replicate_comparison = pd.DataFrame(replicate_rows).sort_values("Compound")

    # Descriptive summary across the 30 trajectories (not a pooled-frame estimate).
    overall_rows = []
    for col in [
        "DELTA_TOTAL_Mean_kcal_mol",
        "DELTA_TOTAL_Snapshot_SD_kcal_mol",
        "DELTA_TOTAL_Autocorr_adjusted_SEM_kcal_mol",
        "IAT_tau_ns",
        "Effective_sample_size_ESS",
    ]:
        x = trajectory_overview[col].dropna().to_numpy(dtype=float)
        overall_rows.append({
            "Metric": col,
            "Number_of_trajectories": len(x),
            "Mean_across_trajectories": float(np.mean(x)) if len(x) else np.nan,
            "SD_across_trajectories": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
            "Median_across_trajectories": float(np.median(x)) if len(x) else np.nan,
            "Min": float(np.min(x)) if len(x) else np.nan,
            "Max": float(np.max(x)) if len(x) else np.nan,
        })
    overall_summary = pd.DataFrame(overall_rows)

    processing_issues = pd.DataFrame(
        issues, columns=["File", "Issue", "Detail"]
    )

    # Save CSV outputs.
    outputs = {
        "Trajectory_Overview.csv": trajectory_overview,
        "Energy_Term_Statistics.csv": term_statistics,
        "Block_Averaging_Summary.csv": block_summary,
        "Block_Means_Long.csv": block_means_long,
        "Replicate_Comparison.csv": replicate_comparison,
        "Per_Frame_DELTA_Energy_Terms.csv": per_frame,
        "Overall_30_Trajectory_Summary.csv": overall_summary,
        "Processing_Issues.csv": processing_issues,
    }
    for filename, table in outputs.items():
        table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")

    # Save all tables into one Excel workbook for convenient inspection.
    if SAVE_EXCEL:
        xlsx_path = OUTPUT_DIR / "MMGBSA_30_Trajectory_Complete_Statistics.xlsx"
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for filename, table in outputs.items():
                sheet = filename.replace(".csv", "")[:31]
                table.to_excel(writer, sheet_name=sheet, index=False)

    # Save plots.
    if MAKE_PLOTS:
        make_output_plots(
            per_frame, block_summary, replicate_comparison, OUTPUT_DIR
        )

    # Human-readable run report.
    report = [
        "MM/GBSA 30-trajectory analysis completed.",
        f"Input root: {ROOT_DIR}",
        f"Valid trajectories analyzed: {len(trajectory_overview)}",
        f"Unique compounds: {trajectory_overview['Compound'].nunique()}",
        f"Expected trajectories: {EXPECTED_TRAJECTORIES}",
        f"Frame interval (ns): {FRAME_INTERVAL_NS}",
        "",
        "IMPORTANT:",
        "- The analysis uses the DELTA Energy Terms table, especially DELTA TOTAL.",
        "- Snapshot SEM assumes independent frames and is reported only as a descriptive reference.",
        "- Autocorrelation-adjusted SEM uses ESS estimated by an initial-positive-pair method.",
        "- Block SEM is descriptive; long blocks with few blocks have unstable estimates.",
        "- Two replicate means are compared descriptively; no inferential p-value is calculated.",
        "- These statistics do not by themselves prove convergence or binding affinity accuracy.",
        "",
        "Output directory:",
        str(OUTPUT_DIR),
    ]
    (OUTPUT_DIR / "Analysis_README.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("=" * 72)
    print("MM/GBSA 30-trajectory analysis completed.")
    print(f"Valid trajectories analyzed : {len(trajectory_overview)}")
    print(f"Unique compounds             : {trajectory_overview['Compound'].nunique()}")
    print(f"Expected trajectories        : {EXPECTED_TRAJECTORIES}")
    print(f"Output directory             : {OUTPUT_DIR}")
    print("=" * 72)
    print("\nMain outputs:")
    for filename in outputs:
        print(" -", filename)
    if SAVE_EXCEL:
        print(" - MMGBSA_30_Trajectory_Complete_Statistics.xlsx")
    if MAKE_PLOTS:
        print(" - All_30_Trajectories_DELTA_TOTAL.png/.svg")
        print(" - Block_SEM_All_Trajectories.png/.svg")
        print(" - Replicate_Mean_Comparison.png/.svg")
    if len(trajectory_overview) != EXPECTED_TRAJECTORIES:
        print(
            "\nWARNING: The number of analyzed trajectories does not equal 30. "
            "Check Processing_Issues.csv and the input folder structure."
        )
    if len(processing_issues):
        print(f"\nProcessing issues logged: {len(processing_issues)}")
        print(f"See: {OUTPUT_DIR / 'Processing_Issues.csv'}")


if __name__ == "__main__":
    main()
