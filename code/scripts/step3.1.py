#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3.0
GST Physicochemical Feature Construction + Gap-aware QC
======================================================================

Dataset
-------
35 GST sequences
204 variable MSA positions
3 physicochemical properties

Raw feature dimension
---------------------
204 x 3 = 612

Primary ML feature construction
--------------------------------
1. Identify variable positions containing alignment gaps
2. Exclude gap-containing positions from the primary ML matrix
3. Retain these positions separately for annotation/sensitivity analysis
4. Remove constant physicochemical features
5. Keep the original residue-level amino-acid matrix

Properties
----------
- Kyte-Doolittle hydrophobicity
- Amino-acid volume
- Charge at physiological pH

IMPORTANT
---------
GST-36 / PtGSTF8 is NOT included in the ML feature matrix.

Binding energy is NOT used during feature filtering.
Therefore no response-variable leakage occurs in this step.

Outputs
-------
results/step3/

    physicochemical_matrix_raw.csv
    physicochemical_matrix_ml.csv

    variable_position_aa_matrix.csv

    feature_metadata_raw.csv
    feature_metadata_ml.csv

    position_qc.csv
    excluded_gap_positions.csv
    excluded_constant_features.csv

    feature_qc_raw.csv
    feature_qc_ml.csv

    physicochemical_long.csv
    property_statistics.csv

    step3_0_summary.txt
"""

from pathlib import Path
import numpy as np
import pandas as pd


# ======================================================================
# Paths
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"

MSA_FILE = RESULTS_DIR / "gst_aligned.fasta"
VARIABLE_FILE = RESULTS_DIR / "variable_positions.csv"

OUTPUT_DIR = RESULTS_DIR / "step3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# Amino-acid physicochemical scales
# ======================================================================

# Kyte-Doolittle hydropathy index
HYDROPHOBICITY = {
    "A":  1.8,
    "C":  2.5,
    "D": -3.5,
    "E": -3.5,
    "F":  2.8,
    "G": -0.4,
    "H": -3.2,
    "I":  4.5,
    "K": -3.9,
    "L":  3.8,
    "M":  1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V":  4.2,
    "W": -0.9,
    "Y": -1.3,
}


# Amino-acid volume scale
VOLUME = {
    "A":  88.6,
    "C": 108.5,
    "D": 111.1,
    "E": 138.4,
    "F": 189.9,
    "G":  60.1,
    "H": 153.2,
    "I": 166.7,
    "K": 168.6,
    "L": 166.7,
    "M": 162.9,
    "N": 114.1,
    "P": 112.7,
    "Q": 143.8,
    "R": 173.4,
    "S":  89.0,
    "T": 116.1,
    "V": 140.0,
    "W": 227.8,
    "Y": 193.6,
}


# Simplified charge at physiological pH
#
# D/E = -1
# K/R = +1
# H = 0 in the primary representation
# all others = 0
CHARGE = {
    "A":  0.0,
    "C":  0.0,
    "D": -1.0,
    "E": -1.0,
    "F":  0.0,
    "G":  0.0,
    "H":  0.0,
    "I":  0.0,
    "K": +1.0,
    "L":  0.0,
    "M":  0.0,
    "N":  0.0,
    "P":  0.0,
    "Q":  0.0,
    "R": +1.0,
    "S":  0.0,
    "T":  0.0,
    "V":  0.0,
    "W":  0.0,
    "Y":  0.0,
}


PROPERTY_TABLES = {
    "hydrophobicity": HYDROPHOBICITY,
    "volume": VOLUME,
    "charge": CHARGE,
}

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


# ======================================================================
# FASTA
# ======================================================================

def read_fasta(path):

    sequences = {}

    current_id = None
    chunks = []

    with open(path, "r") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_id is not None:
                    sequences[current_id] = "".join(chunks)

                current_id = line[1:].split()[0]
                chunks = []

            else:

                chunks.append(line.upper())

    if current_id is not None:
        sequences[current_id] = "".join(chunks)

    return sequences


# ======================================================================
# Load variable positions
# ======================================================================

def load_variable_positions():
    if not VARIABLE_FILE.exists():
        raise FileNotFoundError(
            f"\nVariable-position file not found:\n{VARIABLE_FILE}\n\n"
            f"Expected output from Step 1."
        )

    df = pd.read_csv(VARIABLE_FILE)

    # 提取所有列名，筛选出以 'Pos_' 开头的列
    all_cols = df.columns.tolist()
    pos_cols = [c for c in all_cols if c.startswith("Pos_")]

    if not pos_cols:
        raise ValueError(
            "\nNo columns starting with 'Pos_' found in variable_positions.csv.\n"
            f"Available columns: {all_cols}"
        )

    # 从列名中提取数字部分（例如 'Pos_5' -> 5）
    positions = []
    for col in pos_cols:
        try:
            pos = int(col.split("_")[1])
            positions.append(pos)
        except (IndexError, ValueError):
            continue

    positions = sorted(set(positions))

    if not positions:
        raise ValueError(
            "\nCould not extract valid position numbers from column names."
        )

    return df, positions


# ======================================================================
# Sequence QC
# ======================================================================

def sequence_qc(sequences):

    print("\n" + "=" * 70)
    print("Sequence QC")
    print("=" * 70)

    n = len(sequences)

    if n != 35:

        raise ValueError(
            f"Expected 35 GST sequences, found {n}."
        )

    lengths = [
        len(seq)
        for seq in sequences.values()
    ]

    if len(set(lengths)) != 1:

        raise ValueError(
            "MSA sequences have inconsistent lengths."
        )

    alignment_length = lengths[0]

    invalid = {}

    for sid, seq in sequences.items():

        bad = sorted(
            set(seq) - STANDARD_AA - {"-"}
        )

        if bad:
            invalid[sid] = bad

    if invalid:

        for sid, bad in invalid.items():
            print(f"  {sid}: {bad}")

        raise ValueError(
            "Invalid amino-acid symbols detected."
        )

    total_cells = n * alignment_length

    gap_cells = sum(
        seq.count("-")
        for seq in sequences.values()
    )

    print(f"Number of sequences: {n}")
    print(
        f"Alignment length: "
        f"{alignment_length}"
    )
    print(
        f"Gap cells: {gap_cells}"
    )
    print(
        f"Overall gap fraction: "
        f"{gap_cells / total_cells:.4f}"
    )

    return alignment_length


# ======================================================================
# Position-level QC
# ======================================================================

def calculate_position_qc(
    sequences,
    variable_positions
):

    records = []

    for pos in variable_positions:

        aas = [
            seq[pos - 1]
            for seq in sequences.values()
        ]

        series = pd.Series(aas)

        gap_count = int(
            (series == "-").sum()
        )

        non_gap = series[
            series != "-"
        ]

        unique_aa = sorted(
            set(non_gap)
        )

        counts = non_gap.value_counts()

        records.append({

            "MSA_Position": pos,

            "N_Sequences": len(aas),

            "N_Unique_AA": len(unique_aa),

            "Unique_AA":
                "".join(unique_aa),

            "N_Gap":
                gap_count,

            "Gap_Fraction":
                gap_count / len(aas),

            "Min_AA_Count":
                int(counts.min())
                if len(counts) > 0
                else 0,

            "Max_AA_Count":
                int(counts.max())
                if len(counts) > 0
                else 0,

            "Gap_Free":
                gap_count == 0,
        })

    return pd.DataFrame(records)


# ======================================================================
# Amino-acid matrix
# ======================================================================

def build_aa_matrix(
    sequences,
    variable_positions
):

    rows = []

    for sid, seq in sequences.items():

        row = {
            "GST_ID": sid
        }

        for pos in variable_positions:

            row[f"MSA_{pos}"] = seq[pos - 1]

        rows.append(row)

    return pd.DataFrame(rows)


# ======================================================================
# Raw physicochemical matrix
# ======================================================================

def build_raw_features(
    sequences,
    variable_positions
):

    data = {}

    metadata = []

    long_records = []

    for pos in variable_positions:

        for property_name, table in PROPERTY_TABLES.items():

            feature_name = (
                f"MSA_{pos}__{property_name}"
            )

            values = []

            for sid, seq in sequences.items():

                aa = seq[pos - 1]

                if aa == "-":

                    value = np.nan

                else:

                    value = table.get(
                        aa,
                        np.nan
                    )

                values.append(value)

                long_records.append({

                    "GST_ID": sid,

                    "MSA_Position": pos,

                    "AA": aa,

                    "Property":
                        property_name,

                    "Value":
                        value,
                })

            data[feature_name] = values

            metadata.append({

                "Feature":
                    feature_name,

                "MSA_Position":
                    pos,

                "Property":
                    property_name,

            })

    matrix = pd.DataFrame(data)

    matrix.insert(
        0,
        "GST_ID",
        list(sequences.keys())
    )

    metadata = pd.DataFrame(metadata)

    long_df = pd.DataFrame(
        long_records
    )

    return matrix, metadata, long_df


# ======================================================================
# Feature QC
# ======================================================================

def calculate_feature_qc(matrix):

    feature_columns = [
        c for c in matrix.columns
        if c != "GST_ID"
    ]

    records = []

    for feature in feature_columns:

        values = matrix[feature]

        valid = values.dropna()

        n_unique = valid.nunique()

        records.append({

            "Feature":
                feature,

            "N":
                len(valid),

            "Missing":
                int(values.isna().sum()),

            "Unique":
                int(n_unique),

            "Mean":
                valid.mean()
                if len(valid)
                else np.nan,

            "SD":
                valid.std(ddof=1)
                if len(valid) > 1
                else np.nan,

            "Min":
                valid.min()
                if len(valid)
                else np.nan,

            "Max":
                valid.max()
                if len(valid)
                else np.nan,

            "Constant":
                n_unique <= 1,
        })

    return pd.DataFrame(records)


# ======================================================================
# Build ML feature set
# ======================================================================

def build_ml_matrix(
    raw_matrix,
    raw_metadata,
    position_qc
):

    # --------------------------------------------------------------
    # 1. Gap-free positions
    # --------------------------------------------------------------

    gap_free_positions = (
        position_qc.loc[
            position_qc["Gap_Free"],
            "MSA_Position"
        ]
        .astype(int)
        .tolist()
    )

    gap_positions = (
        position_qc.loc[
            ~position_qc["Gap_Free"],
            "MSA_Position"
        ]
        .astype(int)
        .tolist()
    )

    # --------------------------------------------------------------
    # 2. Remove all features belonging to gap-containing positions
    # --------------------------------------------------------------

    metadata_gap_free = raw_metadata[
        raw_metadata[
            "MSA_Position"
        ].isin(
            gap_free_positions
        )
    ].copy()

    gap_excluded = raw_metadata[
        raw_metadata[
            "MSA_Position"
        ].isin(
            gap_positions
        )
    ].copy()

    # --------------------------------------------------------------
    # 3. Construct preliminary matrix
    # --------------------------------------------------------------

    feature_columns = (
        metadata_gap_free[
            "Feature"
        ].tolist()
    )

    preliminary = raw_matrix[
        ["GST_ID"] + feature_columns
    ].copy()

    # --------------------------------------------------------------
    # 4. Remove constant features
    # --------------------------------------------------------------

    preliminary_qc = calculate_feature_qc(
        preliminary
    )

    constant_features = (
        preliminary_qc.loc[
            preliminary_qc["Constant"],
            "Feature"
        ].tolist()
    )

    retained_features = [
        f for f in feature_columns
        if f not in constant_features
    ]

    ml_matrix = preliminary[
        ["GST_ID"] + retained_features
    ].copy()

    ml_metadata = metadata_gap_free[
        metadata_gap_free[
            "Feature"
        ].isin(
            retained_features
        )
    ].copy()

    constant_excluded = (
        preliminary_qc[
            preliminary_qc["Constant"]
        ].copy()
    )

    return (
        ml_matrix,
        ml_metadata,
        gap_excluded,
        constant_excluded,
        gap_positions,
    )


# ======================================================================
# Property statistics
# ======================================================================

def property_statistics(
    matrix,
    metadata
):

    records = []

    for property_name in PROPERTY_TABLES:

        features = metadata.loc[
            metadata["Property"]
            == property_name,
            "Feature"
        ].tolist()

        if not features:
            continue

        values = matrix[
            features
        ].to_numpy(
            dtype=float
        )

        records.append({

            "Property":
                property_name,

            "N_Features":
                len(features),

            "N_Missing":
                int(np.isnan(values).sum()),

            "Mean":
                np.nanmean(values),

            "SD":
                np.nanstd(
                    values,
                    ddof=1
                ),

            "Min":
                np.nanmin(values),

            "Max":
                np.nanmax(values),
        })

    return pd.DataFrame(records)


# ======================================================================
# Summary
# ======================================================================

def write_summary(
    sequences,
    variable_positions,
    position_qc,
    raw_matrix,
    ml_matrix,
    gap_excluded,
    constant_excluded,
):

    summary_file = (
        OUTPUT_DIR /
        "step3_0_summary.txt"
    )

    n_variable = len(
        variable_positions
    )

    n_gap_positions = int(
        (~position_qc["Gap_Free"]).sum()
    )

    n_gap_free = (
        n_variable -
        n_gap_positions
    )

    raw_features = (
        raw_matrix.shape[1] - 1
    )

    ml_features = (
        ml_matrix.shape[1] - 1
    )

    raw_missing = int(
        raw_matrix.iloc[:, 1:]
        .isna()
        .sum()
        .sum()
    )

    ml_missing = int(
        ml_matrix.iloc[:, 1:]
        .isna()
        .sum()
        .sum()
    )

    lines = [

        "=" * 70,

        "STEP 3.0 SUMMARY",

        "GST Physicochemical Feature Construction + QC",

        "=" * 70,

        "",

        "DATASET",

        "-" * 70,

        f"GST sequences: {len(sequences)}",

        f"Variable positions: {n_variable}",

        f"Gap-containing positions: {n_gap_positions}",

        f"Gap-free positions: {n_gap_free}",

        "",

        "RAW FEATURE MATRIX",

        "-" * 70,

        f"Raw matrix: "
        f"{raw_matrix.shape[0]} x "
        f"{raw_features}",

        f"Expected raw features: "
        f"{n_variable} x 3 = "
        f"{n_variable * 3}",

        f"Raw missing values: "
        f"{raw_missing}",

        "",

        "PRIMARY ML FEATURE MATRIX",

        "-" * 70,

        f"ML matrix: "
        f"{ml_matrix.shape[0]} x "
        f"{ml_features}",

        f"ML missing values: "
        f"{ml_missing}",

        f"Gap-containing positions excluded: "
        f"{n_gap_positions}",

        f"Features excluded because of gaps: "
        f"{len(gap_excluded)}",

        f"Constant features removed after "
        f"gap filtering: "
        f"{len(constant_excluded)}",

        "",

        "IMPORTANT",

        "-" * 70,

        "Gap-containing positions were not imputed.",

        "Gap-containing positions are retained separately "
        "for annotation/sensitivity analysis.",

        "Constant physicochemical features were removed, "
        "but the corresponding residue was not automatically removed.",

        "Binding energy was not used for feature filtering.",

        "GST-36 / PtGSTF8 was not included in the ML matrix.",

        "",

        "NEXT STEP",

        "-" * 70,

        "Review the final ML feature count and excluded "
        "positions before model training.",

    ]

    with open(
        summary_file,
        "w"
    ) as f:

        f.write(
            "\n".join(lines)
        )

    return summary_file


# ======================================================================
# Main
# ======================================================================

def main():

    print("=" * 70)
    print("STEP 3.0")
    print("GST Physicochemical Feature Construction + QC")
    print("=" * 70)

    # --------------------------------------------------------------
    # Check input
    # --------------------------------------------------------------

    if not MSA_FILE.exists():

        raise FileNotFoundError(
            f"MSA not found:\n{MSA_FILE}"
        )

    if not VARIABLE_FILE.exists():

        raise FileNotFoundError(
            f"Variable-position file not found:\n"
            f"{VARIABLE_FILE}"
        )

    # --------------------------------------------------------------
    # Load sequences
    # --------------------------------------------------------------

    print(
        "\nLoading original 35-GST MSA..."
    )

    sequences = read_fasta(
        MSA_FILE
    )

    alignment_length = sequence_qc(
        sequences
    )

    # --------------------------------------------------------------
    # Variable positions
    # --------------------------------------------------------------

    print(
        "\nLoading variable positions..."
    )

    _, variable_positions = (
        load_variable_positions()
    )

    if len(variable_positions) != 204:

        raise ValueError(
            f"Expected 204 variable positions, "
            f"found {len(variable_positions)}."
        )

    print(
        f"Variable positions: "
        f"{len(variable_positions)}"
    )

    # --------------------------------------------------------------
    # Position QC
    # --------------------------------------------------------------

    print(
        "\nCalculating position-level QC..."
    )

    position_qc = calculate_position_qc(
        sequences,
        variable_positions
    )

    # --------------------------------------------------------------
    # Raw AA matrix
    # --------------------------------------------------------------

    print(
        "\nBuilding amino-acid matrix..."
    )

    aa_matrix = build_aa_matrix(
        sequences,
        variable_positions
    )

    aa_matrix.to_csv(
        OUTPUT_DIR /
        "variable_position_aa_matrix.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Raw physicochemical features
    # --------------------------------------------------------------

    print(
        "\nBuilding raw 35 x 612 feature matrix..."
    )

    raw_matrix, raw_metadata, long_df = (
        build_raw_features(
            sequences,
            variable_positions
        )
    )

    raw_qc = calculate_feature_qc(
        raw_matrix
    )

    # --------------------------------------------------------------
    # Gap-aware filtering
    # --------------------------------------------------------------

    print(
        "\nApplying gap-aware feature filtering..."
    )

    (
        ml_matrix,
        ml_metadata,
        gap_excluded,
        constant_excluded,
        gap_positions,
    ) = build_ml_matrix(
        raw_matrix,
        raw_metadata,
        position_qc
    )

    # --------------------------------------------------------------
    # ML QC
    # --------------------------------------------------------------

    ml_qc = calculate_feature_qc(
        ml_matrix
    )

    # --------------------------------------------------------------
    # Property statistics
    # --------------------------------------------------------------

    property_stats = property_statistics(
        ml_matrix,
        ml_metadata
    )

    # --------------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------------

    raw_matrix.to_csv(
        OUTPUT_DIR /
        "physicochemical_matrix_raw.csv",
        index=False
    )

    ml_matrix.to_csv(
        OUTPUT_DIR /
        "physicochemical_matrix_ml.csv",
        index=False
    )

    raw_metadata.to_csv(
        OUTPUT_DIR /
        "feature_metadata_raw.csv",
        index=False
    )

    ml_metadata.to_csv(
        OUTPUT_DIR /
        "feature_metadata_ml.csv",
        index=False
    )

    position_qc.to_csv(
        OUTPUT_DIR /
        "position_qc.csv",
        index=False
    )

    gap_excluded.to_csv(
        OUTPUT_DIR /
        "excluded_gap_positions.csv",
        index=False
    )

    constant_excluded.to_csv(
        OUTPUT_DIR /
        "excluded_constant_features.csv",
        index=False
    )

    raw_qc.to_csv(
        OUTPUT_DIR /
        "feature_qc_raw.csv",
        index=False
    )

    ml_qc.to_csv(
        OUTPUT_DIR /
        "feature_qc_ml.csv",
        index=False
    )

    long_df.to_csv(
        OUTPUT_DIR /
        "physicochemical_long.csv",
        index=False
    )

    property_stats.to_csv(
        OUTPUT_DIR /
        "property_statistics.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Summary
    # --------------------------------------------------------------

    summary_file = write_summary(
        sequences,
        variable_positions,
        position_qc,
        raw_matrix,
        ml_matrix,
        gap_excluded,
        constant_excluded,
    )

    # --------------------------------------------------------------
    # Final report
    # --------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 3.0 COMPLETED")
    print("=" * 70)

    print(
        f"\nOriginal sequences: "
        f"{len(sequences)}"
    )

    print(
        f"Variable positions: "
        f"{len(variable_positions)}"
    )

    print(
        f"Gap-containing positions: "
        f"{len(gap_positions)}"
    )

    print(
        f"Gap-free positions: "
        f"{len(variable_positions) - len(gap_positions)}"
    )

    print(
        f"\nRaw feature matrix: "
        f"{raw_matrix.shape[0]} x "
        f"{raw_matrix.shape[1] - 1}"
    )

    print(
        f"Raw missing values: "
        f"{int(raw_matrix.iloc[:, 1:].isna().sum().sum())}"
    )

    print(
        f"\nPrimary ML matrix: "
        f"{ml_matrix.shape[0]} x "
        f"{ml_matrix.shape[1] - 1}"
    )

    print(
        f"ML missing values: "
        f"{int(ml_matrix.iloc[:, 1:].isna().sum().sum())}"
    )

    print(
        f"Constant features removed: "
        f"{len(constant_excluded)}"
    )

    print("\nOutput directory:")
    print(f"  {OUTPUT_DIR}")

    print("\nSummary:")
    print(f"  {summary_file}")

    print("\nNext:")
    print(
        "Review Step 3.0 QC before model training."
    )


if __name__ == "__main__":
    main()
