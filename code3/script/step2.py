#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
STEP 2 (Reference-Anchored)
GST sequence–binding energy association analysis
============================================================

Purpose
-------
Identify GST sequence positions associated with differences
in anthocyanin-binding energy, using the reference-anchored
MSA where positions correspond to 8AGQ residue numbers.

Input
-----
results/reference_anchored_core.fasta
input/binding_energy.csv

Output
------
results/step2_reference/
    step2_all_positions.csv
    step2_consensus_candidates.csv
    step2_top30_candidates.csv
    step2_top10_candidates.csv
    step2_report.txt

Note:
    Alignment_Position in output files now directly refers
    to the 8AGQ original residue number (1-214).
============================================================
"""

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, kruskal
from sklearn.feature_selection import mutual_info_regression
from statsmodels.stats.multitest import multipletests
from Bio import AlignIO


# ============================================================
# 1. Configuration
# ============================================================

RESULTS_DIR = Path("results")

# 修改点 1：使用参考锚定 MSA
ALIGNED_FASTA = RESULTS_DIR / "reference_anchored_core.fasta"

# 修改点 2：输出到新目录
OUTPUT_DIR = RESULTS_DIR / "step2_reference"

ENERGY_FILE = Path("input") / "binding_energy.csv"

MIN_NON_GAP_FRACTION = 0.80
MIN_GROUP_SIZE = 2
ALPHA = 0.05
RANDOM_STATE = 42


# ============================================================
# 2. Amino-acid physicochemical properties (保持不变)
# ============================================================

AA_PROPERTIES = {
    "hydrophobicity": {
        "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
        "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
        "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
        "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    },
    "volume": {
        "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
        "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
        "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
        "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
    },
    "polarity": {
        "A": 8.1, "C": 5.5, "D": 13.0, "E": 12.3, "F": 5.2,
        "G": 9.0, "H": 10.4, "I": 5.2, "K": 11.3, "L": 4.9,
        "M": 5.7, "N": 11.6, "P": 8.0, "Q": 10.5, "R": 10.5,
        "S": 9.2, "T": 8.6, "V": 5.9, "W": 5.4, "Y": 6.2,
    },
    "charge": {
        "A": 0, "C": 0, "D": -1, "E": -1, "F": 0,
        "G": 0, "H": 0, "I": 0, "K": 1, "L": 0,
        "M": 0, "N": 0, "P": 0, "Q": 0, "R": 1,
        "S": 0, "T": 0, "V": 0, "W": 0, "Y": 0,
    },
    "aromaticity": {
        "A": 0, "C": 0, "D": 0, "E": 0, "F": 1,
        "G": 0, "H": 1, "I": 0, "K": 0, "L": 0,
        "M": 0, "N": 0, "P": 0, "Q": 0, "R": 0,
        "S": 0, "T": 0, "V": 0, "W": 1, "Y": 1,
    },
    "hbond_donor": {
        "A": 0, "C": 1, "D": 0, "E": 0, "F": 0,
        "G": 0, "H": 1, "I": 0, "K": 1, "L": 0,
        "M": 0, "N": 1, "P": 0, "Q": 1, "R": 1,
        "S": 1, "T": 1, "V": 0, "W": 1, "Y": 1,
    },
    "hbond_acceptor": {
        "A": 0, "C": 1, "D": 2, "E": 2, "F": 0,
        "G": 0, "H": 1, "I": 0, "K": 1, "L": 0,
        "M": 1, "N": 2, "P": 0, "Q": 2, "R": 1,
        "S": 1, "T": 1, "V": 0, "W": 0, "Y": 1,
    }
}


# ============================================================
# 3-17. 所有函数与原脚本完全相同，除了：
#       - 使用新的 ALIGNED_FASTA 和 OUTPUT_DIR
#       - 在分析时，`Alignment_Position` 即为 8AGQ 编号
#       因此无需更改函数内部逻辑
# ============================================================

def load_alignment():
    if not ALIGNED_FASTA.exists():
        raise FileNotFoundError(f"\nAlignment file not found:\n{ALIGNED_FASTA}\n")
    alignment = AlignIO.read(ALIGNED_FASTA, "fasta")
    ids = [record.id for record in alignment]
    matrix = np.array([list(str(record.seq).upper()) for record in alignment])
    return alignment, ids, matrix


def load_energy(ids):
    if not ENERGY_FILE.exists():
        raise FileNotFoundError(f"\nBinding-energy file not found:\n{ENERGY_FILE}\n")
    df = pd.read_csv(ENERGY_FILE)
    required = {"GST_ID", "Binding_Energy"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing_columns)))
    df = df[["GST_ID", "Binding_Energy"]].copy()
    df["GST_ID"] = df["GST_ID"].astype(str).str.strip()
    df["Binding_Energy"] = pd.to_numeric(df["Binding_Energy"], errors="coerce")
    df = df.dropna(subset=["GST_ID", "Binding_Energy"])
    duplicated = df["GST_ID"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError("\nDuplicated GST_ID detected:\n" + df.loc[duplicated].to_string(index=False))
    missing = set(ids) - set(df["GST_ID"])
    if missing:
        raise ValueError("\nMissing binding-energy records for:\n" + "\n".join(sorted(missing)))
    df = df.set_index("GST_ID").loc[ids].reset_index()
    return df


def calculate_entropy(aa_column):
    aas = [aa for aa in aa_column if aa != "-"]
    if len(aas) == 0:
        return np.nan
    counts = Counter(aas)
    total = len(aas)
    probs = np.array([count / total for count in counts.values()])
    return -np.sum(probs * np.log2(probs))


def calculate_mutual_information(aa_column, energy):
    mask = aa_column != "-"
    aas = aa_column[mask]
    y = energy[mask]
    unique_aas = sorted(set(aas))
    if len(unique_aas) < 2:
        return np.nan
    mapping = {aa: i for i, aa in enumerate(unique_aas)}
    X = np.array([mapping[aa] for aa in aas]).reshape(-1, 1)
    try:
        mi = mutual_info_regression(X, y, discrete_features=True, random_state=RANDOM_STATE)[0]
    except Exception:
        mi = np.nan
    return mi


def calculate_kruskal(aa_column, energy):
    mask = aa_column != "-"
    aas = aa_column[mask]
    y = energy[mask]
    groups = []
    for aa in sorted(set(aas)):
        values = y[aas == aa]
        if len(values) >= MIN_GROUP_SIZE:
            groups.append(values)
    if len(groups) < 2:
        return np.nan, np.nan
    try:
        H, p = kruskal(*groups)
    except Exception:
        H, p = np.nan, np.nan
    return H, p


def calculate_property_correlations(aa_column, energy):
    mask = aa_column != "-"
    aas = aa_column[mask]
    y = energy[mask]
    output = {}
    for prop_name, table in AA_PROPERTIES.items():
        prop_vec = np.array([table[aa] for aa in aas], dtype=float)
        if np.std(prop_vec) == 0:
            rho, p = np.nan, np.nan
        else:
            try:
                rho, p = spearmanr(prop_vec, y)
            except Exception:
                rho, p = np.nan, np.nan
        output[prop_name] = (rho, p)
    return output


def calculate_group_statistics(aa_column, energy):
    mask = aa_column != "-"
    aas = aa_column[mask]
    y = energy[mask]
    stats = {}
    for aa in sorted(set(aas)):
        values = y[aas == aa]
        stats[aa] = {
            "n": int(len(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return stats


def analyze_positions(matrix, energy):
    n_sequences, n_positions = matrix.shape
    results = []
    print("\n" + "=" * 70)
    print("Analyzing sequence–binding energy associations (Reference-Anchored)")
    print("=" * 70)
    for pos in range(n_positions):
        column = matrix[:, pos]
        non_gap_mask = column != "-"
        n_non_gap = int(np.sum(non_gap_mask))
        non_gap_fraction = n_non_gap / n_sequences
        if non_gap_fraction < MIN_NON_GAP_FRACTION:
            continue
        aa_column = column[non_gap_mask]
        y = energy[non_gap_mask]
        unique_aas = sorted(set(aa_column))
        n_unique = len(unique_aas)
        if n_unique < 2:
            continue
        entropy = calculate_entropy(aa_column)
        counts = Counter(aa_column)
        major_aa, major_count = counts.most_common(1)[0]
        major_frequency = major_count / len(aa_column)
        mi = calculate_mutual_information(column, energy)
        kw_H, kw_p = calculate_kruskal(column, energy)
        prop_results = calculate_property_correlations(column, energy)
        group_stats = calculate_group_statistics(column, energy)
        means = [d["mean"] for d in group_stats.values() if not np.isnan(d["mean"])]
        max_mean_diff = max(means) - min(means) if len(means) >= 2 else np.nan

        row = {
            "Alignment_Position": pos + 1,  # 这里即为 8AGQ 残基编号
            "N_NonGap": n_non_gap,
            "NonGap_Fraction": non_gap_fraction,
            "N_Unique_AA": n_unique,
            "Unique_AA": "".join(unique_aas),
            "Major_AA": major_aa,
            "Major_Frequency": major_frequency,
            "Shannon_Entropy": entropy,
            "Mutual_Information": mi,
            "Kruskal_Wallis_H": kw_H,
            "Kruskal_Wallis_P": kw_p,
            "Max_Mean_Difference": max_mean_diff,
            "AA_Group_Statistics": str(group_stats),
        }
        for prop_name, (rho, p) in prop_results.items():
            row[f"{prop_name}_rho"] = rho
            row[f"{prop_name}_p"] = p
        results.append(row)
    return pd.DataFrame(results)


def add_fdr(df, p_column):
    if p_column.endswith("_p") or p_column.endswith("_P"):
        fdr_col = p_column.rsplit("_", 1)[0] + "_FDR"
    else:
        fdr_col = p_column + "_FDR"
    df[fdr_col] = np.nan
    valid = df[p_column].notna()
    if valid.sum() > 0:
        _, q_vals, _, _ = multipletests(df.loc[valid, p_column], alpha=ALPHA, method="fdr_bh")
        df.loc[valid, fdr_col] = q_vals
    return df


def apply_all_fdr(df):
    df = add_fdr(df, "Kruskal_Wallis_P")
    for prop in AA_PROPERTIES.keys():
        df = add_fdr(df, f"{prop}_p")
    return df


def create_rankings(df):
    df["Rank_MI"] = df["Mutual_Information"].rank(ascending=False, method="min")
    df["Rank_KW"] = df["Kruskal_Wallis_H"].rank(ascending=False, method="min")
    rho_cols = [f"{p}_rho" for p in AA_PROPERTIES.keys()]
    df["Max_Abs_Property_Rho"] = df[rho_cols].abs().max(axis=1)
    df["Rank_Property"] = df["Max_Abs_Property_Rho"].rank(ascending=False, method="min")
    df["Combined_Rank"] = df[["Rank_MI", "Rank_KW", "Rank_Property"]].mean(axis=1)
    return df.sort_values("Combined_Rank").reset_index(drop=True)


def identify_candidates(df):
    categorical_sig = (df["Kruskal_Wallis_FDR"] < ALPHA) | (df["Mutual_Information"] >= df["Mutual_Information"].quantile(0.90))
    prop_fdr_cols = [f"{p}_FDR" for p in AA_PROPERTIES.keys()]
    property_sig = df[prop_fdr_cols].lt(ALPHA).any(axis=1)
    property_strong = df["Max_Abs_Property_Rho"] >= 0.40
    df["Categorical_Association"] = categorical_sig
    df["Property_Association"] = property_sig | property_strong
    df["Consensus_Candidate"] = categorical_sig & (property_sig | property_strong)
    return df


def save_outputs(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "step2_all_positions.csv", index=False)
    candidates = df[df["Consensus_Candidate"]].copy()
    candidates.to_csv(OUTPUT_DIR / "step2_consensus_candidates.csv", index=False)
    df.head(min(30, len(df))).to_csv(OUTPUT_DIR / "step2_top30_candidates.csv", index=False)
    df.head(min(10, len(df))).to_csv(OUTPUT_DIR / "step2_top10_candidates.csv", index=False)


def write_report(df):
    report_file = OUTPUT_DIR / "step2_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("GST Step 2 (Reference-Anchored)\n")
        f.write("Sequence–Binding Energy Association Analysis\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Analyzed reliable variable positions: {len(df)}\n\n")
        f.write("Statistically significant associations\n")
        f.write("-" * 70 + "\n")
        f.write(f"Kruskal-Wallis FDR < 0.05: {np.sum(df['Kruskal_Wallis_FDR'] < ALPHA)}\n")
        for prop in AA_PROPERTIES.keys():
            col = f"{prop}_FDR"
            f.write(f"{prop} FDR < 0.05: {np.sum(df[col] < ALPHA)}\n")
        f.write(f"\nConsensus candidates: {np.sum(df['Consensus_Candidate'])}\n\n")
        f.write("Top 20 positions by combined exploratory rank\n")
        f.write("-" * 70 + "\n")
        cols = ["Alignment_Position", "N_Unique_AA", "Unique_AA", "Shannon_Entropy",
                "Mutual_Information", "Kruskal_Wallis_H", "Kruskal_Wallis_FDR",
                "Max_Abs_Property_Rho", "Combined_Rank", "Consensus_Candidate"]
        f.write(df[cols].head(20).to_string(index=False))
    return report_file


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n")
    print("=" * 70)
    print("GST Sequence–Binding Energy Association (Reference-Anchored)")
    print("=" * 70)

    alignment, ids_all, matrix_all = load_alignment()
# 过滤掉参考序列（8AGQ 或 GST-36）
    ref_ids = {"8AGQ", "GST-36"}
    keep_indices = [i for i, sid in enumerate(ids_all) if sid not in ref_ids]
    ids = [ids_all[i] for i in keep_indices]
    matrix = matrix_all[keep_indices, :]
    print(f"\nTotal sequences in MSA: {len(ids_all)}")
    print(f"Experimental sequences (excluding reference): {len(ids)}")
    print(f"Alignment length: {matrix.shape[1]} (8AGQ residue positions)")

    energy_df = load_energy(ids)
    energy = energy_df["Binding_Energy"].values.astype(float)
    print(f"Binding-energy records: {len(energy)}")
    print(f"Binding-energy range: {energy.min():.3f} – {energy.max():.3f}")

    result_df = analyze_positions(matrix, energy)
    result_df = apply_all_fdr(result_df)
    result_df = create_rankings(result_df)
    result_df = identify_candidates(result_df)

    save_outputs(result_df)
    report = write_report(result_df)

    print("\n")
    print("=" * 70)
    print("STEP 2 (Reference-Anchored) COMPLETED")
    print("=" * 70)
    print(f"Reliable variable positions analyzed: {len(result_df)}")
    print(f"\nKruskal-Wallis FDR < 0.05: {np.sum(result_df['Kruskal_Wallis_FDR'] < ALPHA)}")
    print("\nPhysicochemical properties with FDR < 0.05:")
    for prop in AA_PROPERTIES.keys():
        col = f"{prop}_FDR"
        count = np.sum(result_df[col] < ALPHA)
        print(f"  {prop}: {count}")
    print(f"\nConsensus candidates: {np.sum(result_df['Consensus_Candidate'])}")
    print("\nTop 20 candidate positions:")
    cols = ["Alignment_Position", "N_Unique_AA", "Unique_AA", "Shannon_Entropy",
            "Mutual_Information", "Kruskal_Wallis_H", "Kruskal_Wallis_FDR",
            "Max_Abs_Property_Rho", "Combined_Rank", "Consensus_Candidate"]
    print(result_df[cols].head(20).to_string(index=False))

    print("\nOutput files:")
    print(f"  {OUTPUT_DIR / 'step2_all_positions.csv'}")
    print(f"  {OUTPUT_DIR / 'step2_consensus_candidates.csv'}")
    print(f"  {OUTPUT_DIR / 'step2_top30_candidates.csv'}")
    print(f"  {OUTPUT_DIR / 'step2_top10_candidates.csv'}")
    print(f"  {report}")


if __name__ == "__main__":
    main()
