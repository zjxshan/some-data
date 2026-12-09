# ============================================================
# Step 1: GST sequence preprocessing and MSA analysis
# ============================================================
#
# Input:
#   input/gst_sequences.fasta
#   input/binding_energy.csv  (optional)
#
# Output:
#   results/gst_aligned.fasta
#   results/sequence_metadata.csv
#   results/alignment_position_info.csv
#   results/variable_positions.csv
#   results/aa_matrix.csv
#   results/summary.txt
#
# Requirements:
#   Python >= 3.9
#   biopython
#   pandas
#   numpy
#
# External program:
#   MAFFT >= 7
#
# ============================================================

import os
import sys
import shutil
import subprocess
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from Bio import SeqIO, AlignIO


# ============================================================
# 1. Configuration
# ============================================================

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("results")

FASTA_FILE = INPUT_DIR / "gst_sequences.fasta"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

# MAFFT executable
# If "mafft" is available in PATH, keep this.
# Windows users may need to provide the full path.
MAFFT = "mafft"

# Number of sequences expected
EXPECTED_N = 35

# Amino acids considered standard
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Minimum fraction of non-gap residues required
# for a column to be considered reliable
MIN_NON_GAP_FRACTION = 0.80

# Minimum number of different amino acids required
# for a column to be considered variable
MIN_UNIQUE_AA = 2


# ============================================================
# 2. Utility functions
# ============================================================

def calculate_entropy(residues):
    """
    Shannon entropy of amino-acid distribution.

    Gaps and unknown residues are ignored.
    """
    residues = [
        aa for aa in residues
        if aa in STANDARD_AA
    ]

    if len(residues) == 0:
        return np.nan

    counts = Counter(residues)
    total = len(residues)

    probs = np.array([
        count / total
        for count in counts.values()
    ])

    entropy = -np.sum(
        probs * np.log2(probs)
    )

    return entropy


def calculate_conservation(residues):
    """
    Fraction of the most common amino acid.
    """
    residues = [
        aa for aa in residues
        if aa in STANDARD_AA
    ]

    if len(residues) == 0:
        return np.nan

    counts = Counter(residues)

    return max(counts.values()) / len(residues)


def check_fasta(records):
    """
    Basic sequence quality control.
    """

    print("\n" + "=" * 70)
    print("Sequence quality control")
    print("=" * 70)

    print(f"Number of sequences: {len(records)}")

    if len(records) != EXPECTED_N:
        print(
            f"WARNING: expected {EXPECTED_N} sequences, "
            f"but found {len(records)}."
        )

    ids = [r.id for r in records]

    duplicated_ids = [
        item for item, count in Counter(ids).items()
        if count > 1
    ]

    if duplicated_ids:
        raise ValueError(
            f"Duplicated sequence IDs found: {duplicated_ids}"
        )

    metadata = []

    for record in records:

        seq = str(record.seq).upper()

        invalid = sorted(
            set(seq) - STANDARD_AA
        )

        metadata.append({
            "GST_ID": record.id,
            "Length": len(seq),
            "Invalid_AA": ",".join(invalid)
                if invalid else "",
            "N_standard_AA": sum(
                aa in STANDARD_AA for aa in seq
            ),
            "Fraction_standard_AA":
                sum(
                    aa in STANDARD_AA
                    for aa in seq
                ) / len(seq)
        })

    metadata_df = pd.DataFrame(metadata)

    print(
        f"Sequence length: "
        f"{metadata_df['Length'].min()}–"
        f"{metadata_df['Length'].max()} aa"
    )

    print(
        f"Mean length: "
        f"{metadata_df['Length'].mean():.1f} aa"
    )

    invalid_rows = metadata_df[
        metadata_df["Invalid_AA"] != ""
    ]

    if len(invalid_rows) > 0:

        print("\nWARNING: non-standard residues detected:")

        print(
            invalid_rows[
                ["GST_ID", "Invalid_AA"]
            ].to_string(index=False)
        )

    else:
        print("All sequences contain standard amino acids only.")

    return metadata_df


# ============================================================
# 3. Run MAFFT
# ============================================================

def run_mafft(input_fasta, output_fasta):

    print("\n" + "=" * 70)
    print("Running MAFFT")
    print("=" * 70)

    mafft_path = shutil.which(MAFFT)

    if mafft_path is None:

        raise FileNotFoundError(
            "\nMAFFT was not found in PATH.\n"
            "Please install MAFFT and make sure "
            "'mafft' can be executed from terminal.\n"
        )

    print(f"MAFFT: {mafft_path}")

    command = [
        mafft_path,
        "--localpair",
        "--maxiterate", "1000",
        str(input_fasta)
    ]

    print(
        "Command:",
        " ".join(command)
    )

    with open(
        output_fasta,
        "w",
        encoding="utf-8"
    ) as fout:

        subprocess.run(
            command,
            stdout=fout,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )

    print(
        f"MSA written to: {output_fasta}"
    )


# ============================================================
# 4. Analyze MSA
# ============================================================

def analyze_alignment(alignment):

    print("\n" + "=" * 70)
    print("Analyzing MSA")
    print("=" * 70)

    n_sequences = len(alignment)
    alignment_length = alignment.get_alignment_length()

    print(
        f"Sequences: {n_sequences}"
    )

    print(
        f"Alignment length: {alignment_length}"
    )

    records = list(alignment)

    ids = [
        record.id
        for record in records
    ]

    # --------------------------------------------------------
    # Build alignment matrix
    # --------------------------------------------------------

    matrix = np.array([
        list(str(record.seq).upper())
        for record in records
    ])

    # --------------------------------------------------------
    # Position statistics
    # --------------------------------------------------------

    position_info = []

    variable_positions = []

    for col_idx in range(alignment_length):

        residues = matrix[:, col_idx]

        non_gap = [
            aa for aa in residues
            if aa != "-"
        ]

        n_non_gap = len(non_gap)

        non_gap_fraction = (
            n_non_gap / n_sequences
        )

        aa_counter = Counter(
            aa for aa in non_gap
            if aa in STANDARD_AA
        )

        unique_aas = sorted(
            aa_counter.keys()
        )

        n_unique = len(unique_aas)

        entropy = calculate_entropy(
            non_gap
        )

        conservation = calculate_conservation(
            non_gap
        )

        if aa_counter:

            most_common_aa, most_common_count = (
                aa_counter.most_common(1)[0]
            )

            major_frequency = (
                most_common_count /
                n_non_gap
            )

        else:

            most_common_aa = ""
            major_frequency = np.nan

        # ----------------------------------------------------
        # Determine whether this is a variable position
        # ----------------------------------------------------

        is_reliable = (
            non_gap_fraction >=
            MIN_NON_GAP_FRACTION
        )

        is_variable = (
            is_reliable and
            n_unique >= MIN_UNIQUE_AA
        )

        # ----------------------------------------------------
        # Position numbering
        #
        # alignment position = 1-based
        #
        # ungapped reference position is not assigned here.
        # We will handle this separately.
        # ----------------------------------------------------

        position_info.append({

            "Alignment_Position":
                col_idx + 1,

            "NonGap_Count":
                n_non_gap,

            "NonGap_Fraction":
                non_gap_fraction,

            "Unique_AA":
                "".join(unique_aas),

            "N_Unique_AA":
                n_unique,

            "Major_AA":
                most_common_aa,

            "Major_Frequency":
                major_frequency,

            "Shannon_Entropy":
                entropy,

            "Conservation":
                conservation,

            "Reliable":
                is_reliable,

            "Variable":
                is_variable
        })

        if is_variable:

            variable_positions.append(
                col_idx
            )

    position_df = pd.DataFrame(
        position_info
    )

    # --------------------------------------------------------
    # Create amino acid matrix
    # --------------------------------------------------------

    aa_matrix = pd.DataFrame(
        matrix,
        index=ids
    )

    aa_matrix.index.name = "GST_ID"

    aa_matrix.columns = [
        f"Pos_{i + 1}"
        for i in range(alignment_length)
    ]

    return (
        position_df,
        aa_matrix,
        variable_positions
    )


# ============================================================
# 5. Construct variable-position matrix
# ============================================================

def build_variable_matrix(
    aa_matrix,
    variable_positions
):

    columns = [
        f"Pos_{idx + 1}"
        for idx in variable_positions
    ]

    variable_matrix = aa_matrix[
        columns
    ].copy()

    return variable_matrix


# ============================================================
# 6. Load binding energy
# ============================================================

def load_binding_energy(
    energy_file,
    sequence_ids
):

    if not energy_file.exists():

        print(
            "\nBinding-energy file not found."
        )

        print(
            "Sequence preprocessing will continue."
        )

        return None

    print(
        "\nLoading binding-energy data..."
    )

    # --------------------------------------------------------
    # Read only the two required columns
    # --------------------------------------------------------

    try:

        energy_df = pd.read_csv(
            energy_file,
            usecols=[
                "GST_ID",
                "Binding_Energy"
            ]
        )

    except ValueError as e:

        raise ValueError(
            "\nCannot read required columns from "
            "binding_energy.csv.\n\n"
            "The file must contain exactly these "
            "two columns:\n\n"
            "GST_ID,Binding_Energy\n\n"
            f"Original error:\n{e}"
        )

    # --------------------------------------------------------
    # Remove completely empty rows
    # --------------------------------------------------------

    energy_df = energy_df.dropna(
        how="all"
    )

    # --------------------------------------------------------
    # Clean GST_ID
    # --------------------------------------------------------

    energy_df["GST_ID"] = (
        energy_df["GST_ID"]
        .astype(str)
        .str.strip()
    )

    # Remove invalid IDs
    energy_df = energy_df[
        energy_df["GST_ID"].notna()
    ]

    # --------------------------------------------------------
    # Convert binding energy to numeric
    # --------------------------------------------------------

    energy_df["Binding_Energy"] = pd.to_numeric(
        energy_df["Binding_Energy"],
        errors="coerce"
    )

    # Remove rows with missing energy
    energy_df = energy_df.dropna(
        subset=[
            "GST_ID",
            "Binding_Energy"
        ]
    )

    # --------------------------------------------------------
    # Check duplicated IDs
    # --------------------------------------------------------

    if energy_df["GST_ID"].duplicated().any():

        duplicated = energy_df[
            energy_df["GST_ID"].duplicated(
                keep=False
            )
        ]

        raise ValueError(
            "\nDuplicated GST_ID in "
            "binding-energy file:\n\n"
            + duplicated.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Check sequence IDs
    # --------------------------------------------------------

    sequence_ids = [
        str(x).strip()
        for x in sequence_ids
    ]

    missing_energy = (
        set(sequence_ids)
        - set(energy_df["GST_ID"])
    )

    extra_energy = (
        set(energy_df["GST_ID"])
        - set(sequence_ids)
    )

    if missing_energy:

        print(
            "\nWARNING: sequences without "
            f"binding energy:\n"
            f"{sorted(missing_energy)}"
        )

    if extra_energy:

        print(
            "\nWARNING: energy entries without "
            f"sequence:\n"
            f"{sorted(extra_energy)}"
        )

    # --------------------------------------------------------
    # Sort according to sequence order
    # --------------------------------------------------------

    energy_df["GST_ID"] = pd.Categorical(
        energy_df["GST_ID"],
        categories=sequence_ids,
        ordered=True
    )

    energy_df = (
        energy_df
        .sort_values("GST_ID")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print(
        f"Valid energy records: "
        f"{len(energy_df)}"
    )

    print(
        f"Binding-energy range: "
        f"{energy_df['Binding_Energy'].min():.3f} "
        f"to "
        f"{energy_df['Binding_Energy'].max():.3f}"
    )

    print(
        f"Mean binding energy: "
        f"{energy_df['Binding_Energy'].mean():.3f}"
    )

    print(
        f"SD binding energy: "
        f"{energy_df['Binding_Energy'].std():.3f}"
    )

    # --------------------------------------------------------
    # Require one energy value per sequence
    # --------------------------------------------------------

    if (
        len(energy_df) !=
        len(sequence_ids)
    ):

        raise ValueError(
            "\nThe number of valid binding-energy "
            "records does not equal the number "
            "of GST sequences.\n\n"
            f"Sequences: {len(sequence_ids)}\n"
            f"Energy records: {len(energy_df)}\n\n"
            "Please check GST_ID matching."
        )

    return energy_df

# ============================================================
# 7. Generate summary report
# ============================================================

def generate_summary(
    metadata_df,
    position_df,
    variable_positions,
    energy_df
):

    summary_file = OUTPUT_DIR / "summary.txt"

    n_sequences = len(metadata_df)

    alignment_length = len(position_df)

    n_reliable = int(
        position_df["Reliable"].sum()
    )

    n_variable = len(
        variable_positions
    )

    n_conserved = (
        n_reliable -
        n_variable
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "GST sequence preprocessing summary\n"
        )

        f.write(
            "=" * 60 + "\n\n"
        )

        f.write(
            f"Number of sequences: "
            f"{n_sequences}\n"
        )

        f.write(
            f"Sequence length range: "
            f"{metadata_df['Length'].min()}–"
            f"{metadata_df['Length'].max()} aa\n"
        )

        f.write(
            f"Mean sequence length: "
            f"{metadata_df['Length'].mean():.2f} aa\n"
        )

        f.write(
            f"Alignment length: "
            f"{alignment_length}\n"
        )

        f.write(
            f"Reliable alignment positions: "
            f"{n_reliable}\n"
        )

        f.write(
            f"Conserved reliable positions: "
            f"{n_conserved}\n"
        )

        f.write(
            f"Variable reliable positions: "
            f"{n_variable}\n"
        )

        if energy_df is not None:

            f.write(
                f"\nBinding-energy records: "
                f"{len(energy_df)}\n"
            )

            f.write(
                f"Binding-energy range: "
                f"{energy_df['Binding_Energy'].min():.4f} "
                f"to "
                f"{energy_df['Binding_Energy'].max():.4f}\n"
            )

    print(
        f"\nSummary written to: {summary_file}"
    )


# ============================================================
# 8. Main
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("GST Sequence Preprocessing - Step 1")
    print("=" * 70)

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    INPUT_DIR.mkdir(
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        exist_ok=True
    )

    # --------------------------------------------------------
    # Check input FASTA
    # --------------------------------------------------------

    if not FASTA_FILE.exists():

        raise FileNotFoundError(
            f"\nFASTA file not found:\n"
            f"{FASTA_FILE}\n\n"
            f"Please place your GST FASTA file at:\n"
            f"{FASTA_FILE}"
        )

    # --------------------------------------------------------
    # Read FASTA
    # --------------------------------------------------------

    records = list(
        SeqIO.parse(
            FASTA_FILE,
            "fasta"
        )
    )

    if len(records) == 0:

        raise ValueError(
            "No sequences found in FASTA."
        )

    # --------------------------------------------------------
    # Sequence QC
    # --------------------------------------------------------

    metadata_df = check_fasta(
        records
    )

    metadata_file = (
        OUTPUT_DIR /
        "sequence_metadata.csv"
    )

    metadata_df.to_csv(
        metadata_file,
        index=False
    )

    # --------------------------------------------------------
    # Run MAFFT
    # --------------------------------------------------------

    aligned_file = (
        OUTPUT_DIR /
        "gst_aligned.fasta"
    )

    run_mafft(
        FASTA_FILE,
        aligned_file
    )

    # --------------------------------------------------------
    # Read MSA
    # --------------------------------------------------------

    alignment = AlignIO.read(
        aligned_file,
        "fasta"
    )

    # --------------------------------------------------------
    # Analyze MSA
    # --------------------------------------------------------

    (
        position_df,
        aa_matrix,
        variable_positions
    ) = analyze_alignment(
        alignment
    )

    # --------------------------------------------------------
    # Save position information
    # --------------------------------------------------------

    position_file = (
        OUTPUT_DIR /
        "alignment_position_info.csv"
    )

    position_df.to_csv(
        position_file,
        index=False
    )

    # --------------------------------------------------------
    # Save complete AA matrix
    # --------------------------------------------------------

    aa_matrix_file = (
        OUTPUT_DIR /
        "aa_matrix.csv"
    )

    aa_matrix.to_csv(
        aa_matrix_file
    )

    # --------------------------------------------------------
    # Variable-position matrix
    # --------------------------------------------------------

    variable_matrix = build_variable_matrix(
        aa_matrix,
        variable_positions
    )

    variable_matrix_file = (
        OUTPUT_DIR /
        "variable_positions.csv"
    )

    variable_matrix.to_csv(
        variable_matrix_file
    )

    # --------------------------------------------------------
    # Binding energy
    # --------------------------------------------------------

    energy_df = load_binding_energy(
        ENERGY_FILE,
        list(aa_matrix.index)
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    generate_summary(
        metadata_df,
        position_df,
        variable_positions,
        energy_df
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 1 COMPLETED")
    print("=" * 70)

    print(
        f"Sequences: "
        f"{len(records)}"
    )

    print(
        f"Original length: "
        f"{metadata_df['Length'].min()}–"
        f"{metadata_df['Length'].max()} aa"
    )

    print(
        f"MSA length: "
        f"{alignment.get_alignment_length()}"
    )

    print(
        f"Reliable positions: "
        f"{position_df['Reliable'].sum()}"
    )

    print(
        f"Variable positions: "
        f"{len(variable_positions)}"
    )

    print("\nOutput files:")

    print(
        f"  {aligned_file}"
    )

    print(
        f"  {metadata_file}"
    )

    print(
        f"  {position_file}"
    )

    print(
        f"  {variable_matrix_file}"
    )

    print(
        f"  {aa_matrix_file}"
    )

    print(
        f"  {OUTPUT_DIR / 'summary.txt'}"
    )


if __name__ == "__main__":
    main()
