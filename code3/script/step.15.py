#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
Step 1.5 (Reference-Anchored)
GST MSA sequence variation analysis
============================================================

Purpose:
  Examine sequence variation BEFORE supervised ML.
  Uses the reference-anchored MSA (8AGQ coordinates).

Input:
  results/reference_anchored_core.fasta
  (Optional) results/alignment_position_info.csv
  (Optional) results/aa_matrix.csv

Output:
  results/step1.5_reference/
  - alignment_position_variation.csv
  - variable_position_detailed.csv
  - step1_5_report.txt
  - plots (gap, entropy, conservation, etc.)

Important:
  This step DOES NOT use binding energy.
  No supervised feature selection is performed here.
  Column positions are 8AGQ residue numbers (1-214).
============================================================
"""

import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Serif']
matplotlib.rcParams['axes.unicode_minus'] = False

from Bio import AlignIO


# ============================================================
# 1. Configuration
# ============================================================

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step1.5_reference"   # 新输出目录

# ===== 修改点 1：使用新的参考锚定 MSA =====
ALIGNED_FASTA = RESULTS_DIR / "reference_anchored_core.fasta"

POSITION_INFO = RESULTS_DIR / "alignment_position_info.csv"
AA_MATRIX = RESULTS_DIR / "aa_matrix.csv"

# Same threshold as Step 1
MIN_NON_GAP_FRACTION = 0.80

# Standard amino acids
STANDARD_AA = set(
    "ACDEFGHIKLMNPQRSTVWY"
)


# ============================================================
# 2. Utility functions (保持不变)
# ============================================================

def shannon_entropy(residues):
    residues = [aa for aa in residues if aa in STANDARD_AA]
    if len(residues) == 0:
        return np.nan
    counts = Counter(residues)
    total = len(residues)
    probabilities = np.array([count / total for count in counts.values()])
    return float(-np.sum(probabilities * np.log2(probabilities)))


def conservation_score(residues):
    residues = [aa for aa in residues if aa in STANDARD_AA]
    if len(residues) == 0:
        return np.nan
    counts = Counter(residues)
    return max(counts.values()) / len(residues)


def amino_acid_composition(residues):
    residues = [aa for aa in residues if aa in STANDARD_AA]
    counts = Counter(residues)
    ordered = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return ";".join(f"{aa}:{count}" for aa, count in ordered)


def amino_acid_frequency(residues):
    residues = [aa for aa in residues if aa in STANDARD_AA]
    if len(residues) == 0:
        return ""
    counts = Counter(residues)
    total = len(residues)
    ordered = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return ";".join(f"{aa}:{count / total:.3f}" for aa, count in ordered)


# ============================================================
# 3. Analyze alignment columns
# ============================================================

def analyze_alignment_columns():
    print("\n" + "=" * 70)
    print("Step 1.5 (Reference-Anchored) - Alignment variation analysis")
    print("=" * 70)

    if not ALIGNED_FASTA.exists():
        raise FileNotFoundError(f"Missing alignment file:\n{ALIGNED_FASTA}")

    alignment = AlignIO.read(ALIGNED_FASTA, "fasta")
    n_sequences = len(alignment)
    alignment_length = alignment.get_alignment_length()

    print(f"Sequences: {n_sequences}")
    print(f"Alignment length: {alignment_length} (8AGQ residue positions)")

    matrix = np.array([
        list(str(record.seq).upper())
        for record in alignment
    ])

    ids = [record.id for record in alignment]
    results = []

    for col_idx in range(alignment_length):
        column = matrix[:, col_idx]
        gap_count = np.sum(column == "-")
        non_gap_residues = [aa for aa in column if aa != "-"]
        n_non_gap = len(non_gap_residues)
        gap_fraction = gap_count / n_sequences
        non_gap_fraction = n_non_gap / n_sequences

        standard_residues = [aa for aa in non_gap_residues if aa in STANDARD_AA]
        counts = Counter(standard_residues)
        unique_aas = sorted(counts.keys())
        n_unique = len(unique_aas)

        entropy = shannon_entropy(standard_residues)
        conservation = conservation_score(standard_residues)

        if counts:
            major_aa, major_count = counts.most_common(1)[0]
            major_frequency = major_count / len(standard_residues)
        else:
            major_aa = ""
            major_frequency = np.nan

        # Classification
        if non_gap_fraction < MIN_NON_GAP_FRACTION:
            position_class = "gap_rich"
        elif n_unique == 1:
            position_class = "conserved"
        elif n_unique == 2:
            position_class = "biallelic"
        elif n_unique == 3:
            position_class = "triallelic"
        else:
            position_class = "highly_variable"

        # ===== 修改点 2：列号直接使用 8AGQ 编号 =====
        # 新 MSA 的列号 = 8AGQ 原始残基编号（1-based）
        results.append({
            "8AGQ_Position": col_idx + 1,          # 列号 = 8AGQ 编号
            "Alignment_Position": col_idx + 1,     # 保留别名，兼容旧脚本
            "N_Sequences": n_sequences,
            "N_NonGap": n_non_gap,
            "N_Gap": gap_count,
            "NonGap_Fraction": non_gap_fraction,
            "Gap_Fraction": gap_fraction,
            "N_Unique_AA": n_unique,
            "Unique_AA": "".join(unique_aas),
            "Major_AA": major_aa,
            "Major_Frequency": major_frequency,
            "Shannon_Entropy": entropy,
            "Conservation": conservation,
            "AA_Counts": amino_acid_composition(standard_residues),
            "AA_Frequencies": amino_acid_frequency(standard_residues),
            "Position_Class": position_class,
        })

    return pd.DataFrame(results)


# ============================================================
# 4-5. Variable table and summary (保持不变，但输出列使用 8AGQ_Position)
# ============================================================

def generate_variable_table(df):
    variable = df[
        (df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION) &
        (df["N_Unique_AA"] >= 2)
    ].copy()
    variable = variable.sort_values("Shannon_Entropy", ascending=False)
    variable = variable.reset_index(drop=True)
    variable.insert(0, "Variable_Rank", np.arange(1, len(variable) + 1))
    return variable


def generate_summary(df):
    n_total = len(df)
    gap_rich = (df["Position_Class"] == "gap_rich").sum()
    conserved = (df["Position_Class"] == "conserved").sum()
    biallelic = (df["Position_Class"] == "biallelic").sum()
    triallelic = (df["Position_Class"] == "triallelic").sum()
    highly_variable = (df["Position_Class"] == "highly_variable").sum()
    reliable = (df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION).sum()
    variable = ((df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION) & (df["N_Unique_AA"] >= 2)).sum()

    return {
        "Total_alignment_positions": n_total,
        "Reliable_positions": reliable,
        "Gap_rich_positions": gap_rich,
        "Conserved_positions": conserved,
        "Biallelic_positions": biallelic,
        "Triallelic_positions": triallelic,
        "Highly_variable_positions": highly_variable,
        "Variable_positions": variable,
        "Variable_fraction_of_reliable": variable / reliable if reliable > 0 else np.nan,
        "Mean_entropy_reliable": df.loc[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION, "Shannon_Entropy"].mean(),
        "Median_entropy_reliable": df.loc[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION, "Shannon_Entropy"].median(),
        "Mean_conservation_reliable": df.loc[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION, "Conservation"].mean(),
        "Median_conservation_reliable": df.loc[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION, "Conservation"].median(),
    }


# ============================================================
# 6-10. Plots (使用 8AGQ_Position 作为 x 轴标签)
# ============================================================

plt.rcParams.update({
    "font.family": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "figure.dpi": 300,
})
MAIN_COLOR = "#2A78B5"
ACCENT_COLOR = "#D64933"


def plot_gap_fraction(df):
    plt.figure(figsize=(14, 5.5))
    plt.plot(df["8AGQ_Position"], df["Gap_Fraction"], color=MAIN_COLOR, linewidth=1.2)
    plt.axhline(1 - MIN_NON_GAP_FRACTION, linestyle="--", color=ACCENT_COLOR, linewidth=1.1)
    plt.xlabel("8AGQ Residue Position")
    plt.ylabel("Gap fraction")
    plt.title("Gap Fraction Across Reference-Anchored MSA")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gap_fraction_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_entropy(df):
    reliable = df[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION]
    plt.figure(figsize=(8, 5.5))
    plt.hist(reliable["Shannon_Entropy"].dropna(), bins=20, color=MAIN_COLOR, edgecolor="black", alpha=0.85)
    plt.xlabel("Shannon entropy")
    plt.ylabel("Number of positions")
    plt.title("Distribution of Positional Shannon Entropy")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "entropy_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_conservation(df):
    reliable = df[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION]
    plt.figure(figsize=(8, 5.5))
    plt.hist(reliable["Conservation"].dropna(), bins=20, color=MAIN_COLOR, edgecolor="black", alpha=0.85)
    plt.xlabel("Conservation")
    plt.ylabel("Number of positions")
    plt.title("Distribution of Positional Conservation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "conservation_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_unique_aa(df):
    reliable = df[df["NonGap_Fraction"] >= MIN_NON_GAP_FRACTION]
    counts = reliable["N_Unique_AA"].value_counts().sort_index()
    plt.figure(figsize=(8, 5.5))
    plt.bar(counts.index.astype(str), counts.values, color=MAIN_COLOR, edgecolor="black", alpha=0.85)
    plt.xlabel("Number of unique amino acids")
    plt.ylabel("Number of positions")
    plt.title("Amino-Acid Diversity per Alignment Position")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "unique_aa_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_entropy_along_sequence(df):
    plt.figure(figsize=(15, 5.5))
    plt.plot(df["8AGQ_Position"], df["Shannon_Entropy"], color=MAIN_COLOR, linewidth=1.1)
    plt.xlabel("8AGQ Residue Position")
    plt.ylabel("Shannon entropy")
    plt.title("Sequence Variation Along Reference-Anchored Alignment")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "entropy_along_alignment.png", dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 11-12. Main
# ============================================================

def save_variable_matrix(variable_df):
    output_columns = [
        "Variable_Rank",
        "8AGQ_Position",
        "N_NonGap",
        "NonGap_Fraction",
        "N_Unique_AA",
        "Unique_AA",
        "Major_AA",
        "Major_Frequency",
        "Shannon_Entropy",
        "Conservation",
        "AA_Counts",
        "AA_Frequencies",
        "Position_Class"
    ]
    variable_df[output_columns].to_csv(
        OUTPUT_DIR / "variable_position_detailed.csv",
        index=False
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n")
    print("=" * 70)
    print("GST Step 1.5 (Reference-Anchored) - Sequence Variation Analysis")
    print("=" * 70)

    df = analyze_alignment_columns()

    # Save complete position table
    complete_file = OUTPUT_DIR / "alignment_position_variation.csv"
    df.to_csv(complete_file, index=False)

    # Variable positions
    variable_df = generate_variable_table(df)
    save_variable_matrix(variable_df)

    # Summary
    summary = generate_summary(df)
    summary_file = OUTPUT_DIR / "step1_5_report.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write("GST Step 1.5 (Reference-Anchored) - Sequence Variation Analysis\n")
        f.write("=" * 60 + "\n\n")
        for key, value in summary.items():
            if isinstance(value, float):
                f.write(f"{key}: {value:.4f}\n")
            else:
                f.write(f"{key}: {value}\n")

    # Plots
    print("\nGenerating plots...")
    plot_gap_fraction(df)
    plot_entropy(df)
    plot_conservation(df)
    plot_unique_aa(df)
    plot_entropy_along_sequence(df)

    # Console report
    print("\n" + "=" * 70)
    print("STEP 1.5 (Reference-Anchored) COMPLETED")
    print("=" * 70)
    print(f"Total alignment positions: {summary['Total_alignment_positions']}")
    print(f"Reliable positions: {summary['Reliable_positions']}")
    print(f"Gap-rich positions: {summary['Gap_rich_positions']}")
    print(f"Conserved positions: {summary['Conserved_positions']}")
    print(f"Biallelic positions: {summary['Biallelic_positions']}")
    print(f"Triallelic positions: {summary['Triallelic_positions']}")
    print(f"Highly variable positions: {summary['Highly_variable_positions']}")
    print(f"Variable positions: {summary['Variable_positions']}")
    print(f"Variable fraction of reliable positions: {summary['Variable_fraction_of_reliable']:.3f}")
    print(f"Mean entropy: {summary['Mean_entropy_reliable']:.3f}")
    print(f"Median entropy: {summary['Median_entropy_reliable']:.3f}")
    print(f"Mean conservation: {summary['Mean_conservation_reliable']:.3f}")
    print(f"Median conservation: {summary['Median_conservation_reliable']:.3f}")

    print("\nOutput directory:")
    print(f"  {OUTPUT_DIR}")
    print("\nImportant files:")
    print("  alignment_position_variation.csv")
    print("  variable_position_detailed.csv")
    print("  step1_5_report.txt")
    print("  gap_fraction_distribution.png")
    print("  entropy_distribution.png")
    print("  conservation_distribution.png")
    print("  unique_aa_distribution.png")
    print("  entropy_along_alignment.png")


if __name__ == "__main__":
    main()
