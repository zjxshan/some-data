#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
Step 2.6
Automatic MSA QC + Literature Residue Mapping
============================================================

Purpose
-------
1. Verify that adding GST-36 reference does NOT alter
   the original 35-GST alignment coordinates.
2. Map experimentally/structurally characterized GST residues
   from the literature onto the 35-GST MSA coordinate system.
3. Cross-reference literature-supported positions with
   Step 2.5 phenotype-associated candidates.

IMPORTANT
---------
- The original 35 GST sequences remain the only ML samples.
- GST-36 is an external reference only.
- gst_aligned.fasta is NOT modified.
- gst_aligned_with_ref.fasta is used only for residue mapping.

Input
-----
results/gst_aligned.fasta
results/gst_aligned_with_ref.fasta
results/step2_5_candidates.csv   # automatically searched

Output
------
results/literature_mapping/
    literature_residues.csv
    literature_mapping.csv
    msa_coordinate_qc.csv
    alignment_consistency.txt
    candidate_literature_overlap.csv
    step2_6_summary.txt
"""

from pathlib import Path
import sys
import re
import pandas as pd


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "literature_mapping"

ORIGINAL_MSA = RESULTS_DIR / "gst_aligned.fasta"
REFERENCE_MSA = RESULTS_DIR / "gst_aligned_ref.fasta"

# Possible Step 2.5 candidate filenames
STEP25_CANDIDATE_FILES = [
    RESULTS_DIR / "step2_5" / "step2_5_all_positions.csv",     # ← 您实际生成的文件
    RESULTS_DIR / "step2_5" / "step2_5_top20.csv",             # 备选
    RESULTS_DIR / "step2_5" / "step2_5_supported_candidates.csv",  # 备选
    # 保留原有的根目录搜索以防万一
    RESULTS_DIR / "step2_5_candidates.csv",
    RESULTS_DIR / "step2_5_results.csv",
]

# ============================================================
# Literature reference residues
# ============================================================

LITERATURE_RESIDUES = [
    {
        "Reference_Protein": "GST-36",
        "Species": "Populus trichocarpa",
        "PDB": "8AGQ",
        "Residue": "V",
        "Position": 12,
        "Evidence": "Hydrophobic interaction + backbone H-bond",
        "Reference": "Eichenberger et al. Nature Catalysis 2023",
    },
    {
        "Reference_Protein": "GST-36",
        "Species": "Populus trichocarpa",
        "PDB": "8AGQ",
        "Residue": "R",
        "Position": 16,
        "Evidence": "Water-mediated bridge to substrate",
        "Reference": "Eichenberger et al. Nature Catalysis 2023",
    },
    {
        "Reference_Protein": "GST-36",
        "Species": "Populus trichocarpa",
        "PDB": "8AGQ",
        "Residue": "N",
        "Position": 108,
        "Evidence": "Hydrogen bond with substrate analogue; flavonoid recognition",
        "Reference": "Eichenberger et al. Nature Catalysis 2023",
    },
    {
        "Reference_Protein": "GST-36",
        "Species": "Populus trichocarpa",
        "PDB": "8AGQ",
        "Residue": "F",
        "Position": 112,
        "Evidence": "π-π interaction with substrate analogue",
        "Reference": "Eichenberger et al. Nature Catalysis 2023",
    },
    {
        "Reference_Protein": "GST-36",
        "Species": "Populus trichocarpa",
        "PDB": "8AGQ",
        "Residue": "V",
        "Position": 115,
        "Evidence": "Hydrophobic interaction with substrate",
        "Reference": "Eichenberger et al. Nature Catalysis 2023",
    },
    {
        "Reference_Protein": "GST-36",
        "Species": "Populus trichocarpa",
        "PDB": "8AGQ",
        "Residue": "Y",
        "Position": 175,
        "Evidence": "Water-mediated bridge to substrate",
        "Reference": "Eichenberger et al. Nature Catalysis 2023",
    },
]

# ============================================================
# Utility functions
# ============================================================

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(path):
    """Read FASTA into ordered dict-like dictionary."""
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


def normalize_id(identifier):
    """
    Normalize sequence IDs for comparison.

    Removes whitespace and common formatting differences.
    """
    return identifier.strip().split()[0]


def find_reference_id(sequences):
    """
    Identify GST-36 reference sequence.
    The user currently records it as GST-36.
    """
    candidates = []

    for sid in sequences:
        sid_lower = sid.lower()

        if (
            "gst-36" in sid_lower
            or "gst36" in sid_lower
            or "ptgstf8" in sid_lower
            or "8agq" in sid_lower
        ):
            candidates.append(sid)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        print("\nWARNING: Multiple possible reference IDs found:")
        for x in candidates:
            print("  ", x)

        print("Using the first match:", candidates[0])
        return candidates[0]

    return None


def find_step25_file():
    """Locate Step 2.5 candidate table."""
    for path in STEP25_CANDIDATE_FILES:
        if path.exists():
            return path

    return None


def locate_alignment_position(reference_sequence, residue_number):
    """
    Convert ungapped residue number in reference protein
    to alignment column.

    Alignment positions are 1-based.
    """
    ungapped_counter = 0

    for alignment_position, aa in enumerate(reference_sequence, start=1):

        if aa != "-":
            ungapped_counter += 1

            if ungapped_counter == residue_number:
                return alignment_position, aa

    return None, None


# ============================================================
# 1. Load alignments
# ============================================================

def load_alignments():

    print("=" * 70)
    print("STEP 2.6")
    print("Automatic MSA QC + Literature Residue Mapping")
    print("=" * 70)

    if not ORIGINAL_MSA.exists():
        raise FileNotFoundError(
            f"Original MSA not found:\n{ORIGINAL_MSA}"
        )

    if not REFERENCE_MSA.exists():
        raise FileNotFoundError(
            f"Reference-augmented MSA not found:\n{REFERENCE_MSA}"
        )

    original = read_fasta(ORIGINAL_MSA)
    reference = read_fasta(REFERENCE_MSA)

    print("\nOriginal MSA:")
    print(f"  File: {ORIGINAL_MSA}")
    print(f"  Sequences: {len(original)}")

    print("\nReference-augmented MSA:")
    print(f"  File: {REFERENCE_MSA}")
    print(f"  Sequences: {len(reference)}")

    return original, reference


# ============================================================
# 2. Alignment QC
# ============================================================

def alignment_qc(original, reference):

    print("\n" + "=" * 70)
    print("Checking alignment consistency")
    print("=" * 70)

    original_ids = list(original.keys())
    reference_ids = list(reference.keys())

    original_set = set(original_ids)
    reference_set = set(reference_ids)

    # --------------------------------------------
    # Sequence count
    # --------------------------------------------

    print(f"\nOriginal sequence count: {len(original_ids)}")
    print(f"Reference MSA count:     {len(reference_ids)}")

    # --------------------------------------------
    # Identify reference
    # --------------------------------------------

    reference_id = find_reference_id(reference)

    if reference_id is None:
        raise ValueError(
            "Could not identify GST-36 reference sequence "
            "in gst_aligned_with_ref.fasta.\n"
            "Expected an ID containing GST-36, GST36, GST-36, or 8AGQ."
        )

    print(f"Reference sequence identified as: {reference_id}")

    # --------------------------------------------
    # Check that all original sequences remain
    # --------------------------------------------

    missing = original_set - reference_set

    if missing:
        raise ValueError(
            "Original GST sequences missing from reference MSA:\n"
            + "\n".join(sorted(missing))
        )

    extra = reference_set - original_set

    print(f"\nAdditional sequence(s) in reference MSA:")
    for x in sorted(extra):
        print(f"  {x}")

    # --------------------------------------------
    # Alignment length
    # --------------------------------------------

    original_lengths = set(len(seq) for seq in original.values())
    reference_lengths = set(len(seq) for seq in reference.values())

    print(f"\nOriginal alignment lengths: {sorted(original_lengths)}")
    print(f"Reference alignment lengths: {sorted(reference_lengths)}")

    if len(original_lengths) != 1:
        raise ValueError("Original MSA sequences have inconsistent lengths.")

    if len(reference_lengths) != 1:
        raise ValueError(
            "Reference-augmented MSA sequences have inconsistent lengths."
        )

    original_len = next(iter(original_lengths))
    reference_len = next(iter(reference_lengths))

    # --------------------------------------------
    # Critical check:
    # compare all original GST sequences
    # column-by-column
    # --------------------------------------------

    print("\nComparing original 35 GST sequences column-by-column...")

    rows = []
    mismatch_count = 0

    for sid in original_ids:

        seq_original = original[sid]
        seq_reference = reference[sid]

        same_length = len(seq_original) == len(seq_reference)

        if not same_length:
            mismatch_count += 1

            rows.append({
                "GST_ID": sid,
                "Original_Length": len(seq_original),
                "Reference_MSA_Length": len(seq_reference),
                "Exact_Alignment_Identical": False,
                "Mismatch_Count": None,
            })

            continue

        mismatch_positions = [
            i + 1
            for i, (a, b)
            in enumerate(zip(seq_original, seq_reference))
            if a != b
        ]

        is_identical = len(mismatch_positions) == 0

        if not is_identical:
            mismatch_count += 1

        rows.append({
            "GST_ID": sid,
            "Original_Length": len(seq_original),
            "Reference_MSA_Length": len(seq_reference),
            "Exact_Alignment_Identical": is_identical,
            "Mismatch_Count": len(mismatch_positions),
        })

    qc_df = pd.DataFrame(rows)

    # --------------------------------------------
    # Report
    # --------------------------------------------

    print(
        f"\nOriginal GST sequences with identical alignment columns: "
        f"{qc_df['Exact_Alignment_Identical'].sum()}/{len(qc_df)}"
    )

    if mismatch_count == 0:

        print("\nPASS")
        print(
            "All original GST alignment columns are unchanged after "
            "adding GST-36 reference."
        )

    else:

        print("\nWARNING")
        print(
            f"{mismatch_count} original GST sequence(s) changed "
            "after reference addition."
        )

        print("\nAffected sequences:")
        print(
            qc_df[
                ~qc_df["Exact_Alignment_Identical"]
            ].to_string(index=False)
        )

    # --------------------------------------------
    # Write QC
    # --------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    qc_file = OUTPUT_DIR / "msa_coordinate_qc.csv"
    qc_df.to_csv(qc_file, index=False)

    return reference_id, qc_df


# ============================================================
# 3. Map literature residues
# ============================================================

def map_literature_residues(reference_sequences, reference_id):

    print("\n" + "=" * 70)
    print("Mapping literature residues")
    print("=" * 70)

    ref_sequence = reference_sequences[reference_id]

    results = []

    for item in LITERATURE_RESIDUES:

        ref_pos = item["Position"]
        expected_aa = item["Residue"]

        msa_pos, actual_aa = locate_alignment_position(
            ref_sequence,
            ref_pos
        )

        if msa_pos is None:

            status = "OUT_OF_RANGE"

        elif actual_aa != expected_aa:

            status = "REFERENCE_RESIDUE_MISMATCH"

        else:

            status = "PASS"

        result = dict(item)

        result.update({
            "Reference_ID_in_MSA": reference_id,
            "MSA_Position": msa_pos,
            "MSA_Residue": actual_aa,
            "Mapping_Status": status,
        })

        results.append(result)

    mapping_df = pd.DataFrame(results)

    print("\nLiterature residue mapping:")
    print(
        mapping_df[
            [
                "Reference_Protein",
                "Residue",
                "Position",
                "MSA_Position",
                "MSA_Residue",
                "Mapping_Status",
            ]
        ].to_string(index=False)
    )

    mapping_file = OUTPUT_DIR / "literature_mapping.csv"
    mapping_df.to_csv(mapping_file, index=False)

    return mapping_df


# ============================================================
# 4. Save literature input table
# ============================================================

def save_literature_table():

    df = pd.DataFrame(LITERATURE_RESIDUES)

    path = OUTPUT_DIR / "literature_residues.csv"

    df.to_csv(path, index=False)

    return path


# ============================================================
# 5. Cross-reference Step 2.5 candidates
# ============================================================

def cross_reference_candidates(mapping_df):

    print("\n" + "=" * 70)
    print("Cross-referencing Step 2.5 candidates")
    print("=" * 70)

    step25_file = find_step25_file()

    if step25_file is None:

        print("\nWARNING: Step 2.5 candidate table not found.")

        print("Expected one of:")
        for p in STEP25_CANDIDATE_FILES:
            print("  ", p)

        print(
            "\nLiterature mapping will still be completed, "
            "but candidate overlap cannot be generated."
        )

        return None

    print(f"\nStep 2.5 file:")
    print(f"  {step25_file}")

    df = pd.read_csv(step25_file)

    # Try to identify alignment position column
    position_candidates = [
        "Alignment_Position",
        "MSA_Position",
        "Position",
        "alignment_position",
    ]

    position_column = None

    for col in position_candidates:
        if col in df.columns:
            position_column = col
            break

    if position_column is None:

        raise ValueError(
            "Could not identify alignment-position column in "
            f"{step25_file}.\n"
            f"Available columns:\n{list(df.columns)}"
        )

    df["MSA_Position"] = pd.to_numeric(
        df[position_column],
        errors="coerce"
    ).astype("Int64")

    # Literature positions
    literature_positions = (
        mapping_df[
            mapping_df["Mapping_Status"] == "PASS"
        ]
        .groupby("MSA_Position")
        .agg(
            Literature_Proteins=(
                "Reference_Protein",
                lambda x: ";".join(sorted(set(x)))
            ),
            Literature_Residues=(
                "Residue",
                lambda x: ";".join(x)
            ),
            Literature_Positions=(
                "Position",
                lambda x: ";".join(map(str, x))
            ),
            Literature_Evidence=(
                "Evidence",
                lambda x: " | ".join(x)
            ),
        )
        .reset_index()
    )

    merged = df.merge(
        literature_positions,
        on="MSA_Position",
        how="left"
    )

    merged["Literature_Supported"] = (
        merged["Literature_Proteins"].notna()
    )

    # Distance to closest known literature position
    known_positions = sorted(
        literature_positions["MSA_Position"]
        .dropna()
        .astype(int)
        .tolist()
    )

    def closest_distance(pos):

        if pd.isna(pos) or not known_positions:
            return None

        return min(
            abs(int(pos) - x)
            for x in known_positions
        )

    merged["Distance_to_Nearest_Literature_Position"] = (
        merged["MSA_Position"].apply(closest_distance)
    )

    # Region classification
    def region_class(distance):

        if distance is None:
            return "Unknown"

        if distance == 0:
            return "Exact_literature_overlap"

        if distance <= 2:
            return "Adjacent_1_2_positions"

        if distance <= 5:
            return "Nearby_3_5_positions"

        return "Not_near_literature_site"

    merged["Literature_Proximity"] = (
        merged[
            "Distance_to_Nearest_Literature_Position"
        ].apply(region_class)
    )

    # Sort by candidate rank if available
    if "Combined_Rank" in merged.columns:
        merged = merged.sort_values(
            ["Combined_Rank", "MSA_Position"]
        )

    output = (
        OUTPUT_DIR /
        "candidate_literature_overlap.csv"
    )

    merged.to_csv(output, index=False)

    # Print relevant candidates
    relevant = merged[
        merged["Literature_Supported"]
        |
        merged["Literature_Proximity"].isin(
            [
                "Adjacent_1_2_positions",
                "Nearby_3_5_positions"
            ]
        )
    ]

    print(
        f"\nStep 2.5 candidate positions: {len(df)}"
    )

    print(
        f"Candidates overlapping literature positions: "
        f"{merged['Literature_Supported'].sum()}"
    )

    print(
        f"Candidates within ±2 MSA positions of literature sites: "
        f"{(merged['Literature_Proximity'] == 'Adjacent_1_2_positions').sum()}")

    print(
        f"Candidates within ±5 MSA positions of literature sites: "
        f"{(merged['Literature_Proximity'] == 'Nearby_3_5_positions').sum()}")
    if len(relevant) > 0:

        print("\nRelevant candidate positions:")
        print(
            relevant[
                [
                    "MSA_Position",
                    "Unique_AA",
                    "Max_Mean_Separation",
                    "Standardized_Separation",
                    "Permutation_P",
                    "Literature_Supported",
                    "Literature_Proteins",
                    "Literature_Residues",
                    "Literature_Positions",
                    "Distance_to_Nearest_Literature_Position",
                    "Literature_Proximity",
                ]
            ].to_string(index=False)
        )

    return merged


# ============================================================
# 6. Write summary
# ============================================================

def write_summary(
    original,
    reference,
    reference_id,
    qc_df,
    mapping_df,
    overlap_df,
):

    summary_file = OUTPUT_DIR / "step2_6_summary.txt"

    lines = []

    lines.append("=" * 70)
    lines.append("STEP 2.6 SUMMARY")
    lines.append("Automatic MSA QC + Literature Residue Mapping")
    lines.append("=" * 70)

    lines.append("")
    lines.append("DATASET")
    lines.append("-" * 70)
    lines.append(f"Original GST sequences: {len(original)}")
    lines.append(
        f"Reference-augmented sequences: {len(reference)}"
    )
    lines.append(
        f"Reference sequence: {reference_id}"
    )

    original_lengths = sorted(
        set(len(x) for x in original.values())
    )

    reference_lengths = sorted(
        set(len(x) for x in reference.values())
    )

    lines.append(
        f"Original MSA length: {original_lengths}"
    )

    lines.append(
        f"Reference MSA length: {reference_lengths}"
    )

    lines.append("")
    lines.append("ALIGNMENT QC")
    lines.append("-" * 70)

    identical = int(
        qc_df["Exact_Alignment_Identical"].sum()
    )

    total = len(qc_df)

    lines.append(
        f"Unchanged original GST alignments: "
        f"{identical}/{total}"
    )

    if identical == total:
        lines.append(
            "STATUS: PASS — original 35-GST alignment "
            "coordinates are unchanged."
        )
    else:
        lines.append(
            "STATUS: WARNING — some original GST alignment "
            "columns changed."
        )

    lines.append("")
    lines.append("LITERATURE MAPPING")
    lines.append("-" * 70)

    n_lit = len(mapping_df)

    n_pass = int(
        (mapping_df["Mapping_Status"] == "PASS").sum()
    )

    lines.append(
        f"Literature residues: {n_lit}"
    )

    lines.append(
        f"Successfully mapped: {n_pass}/{n_lit}"
    )

    if overlap_df is not None:

        lines.append("")
        lines.append("STEP 2.5 OVERLAP")
        lines.append("-" * 70)

        lines.append(
            f"Step 2.5 candidates: {len(overlap_df)}"
        )

        n_overlap = int(
            overlap_df["Literature_Supported"].sum()
        )

        lines.append(
            f"Exact literature overlaps: {n_overlap}"
        )

        n_near = int(
            overlap_df[
                "Literature_Proximity"
            ].isin(
                [
                    "Adjacent_1_2_positions",
                    "Nearby_3_5_positions"
                ]
            ).sum()
        )

        lines.append(
            f"Candidates within ±5 MSA positions: {n_near}"
        )

    lines.append("")
    lines.append("INTERPRETATION")
    lines.append("-" * 70)

    lines.append(
        "GST-36/8AGQ is treated as an external structural "
        "and biological reference, not as a 36th ML sample."
    )

    lines.append(
        "Literature residues are not used to define the primary "
        "ML feature set. They are retained as independent "
        "biological validation annotations."
    )

    lines.append(
        "Exact MSA-coordinate overlap indicates that a "
        "sequence-derived candidate corresponds to a known "
        "literature-supported residue."
    )

    lines.append(
        "Proximity within a few MSA positions is reported only "
        "as a local sequence-region relationship and does not "
        "imply spatial proximity in three-dimensional structure."
    )

    with open(summary_file, "w") as f:
        f.write("\n".join(lines))

    return summary_file


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    original, reference = load_alignments()

    # --------------------------------------------------------
    # QC
    # --------------------------------------------------------

    reference_id, qc_df = alignment_qc(
        original,
        reference
    )

    # --------------------------------------------------------
    # Literature table
    # --------------------------------------------------------

    literature_file = save_literature_table()

    # --------------------------------------------------------
    # Mapping
    # --------------------------------------------------------

    mapping_df = map_literature_residues(
        reference,
        reference_id
    )

    # --------------------------------------------------------
    # Candidate overlap
    # --------------------------------------------------------

    overlap_df = cross_reference_candidates(
        mapping_df
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary_file = write_summary(
        original,
        reference,
        reference_id,
        qc_df,
        mapping_df,
        overlap_df,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 2.6 COMPLETED")
    print("=" * 70)

    print(f"\nOriginal GST sequences: {len(original)}")
    print(f"Reference sequence: {reference_id}")

    identical = int(
        qc_df["Exact_Alignment_Identical"].sum()
    )

    print(
        f"Alignment consistency: "
        f"{identical}/{len(qc_df)} unchanged"
    )

    print(
        f"Literature residues mapped: "
        f"{(mapping_df['Mapping_Status'] == 'PASS').sum()}/{len(mapping_df)}"
    )

    print("\nOutput files:")
    print(f"  {literature_file}")
    print(f"  {OUTPUT_DIR / 'literature_mapping.csv'}")
    print(f"  {OUTPUT_DIR / 'msa_coordinate_qc.csv'}")
    print(f"  {OUTPUT_DIR / 'candidate_literature_overlap.csv'}")
    print(f"  {summary_file}")

    print("\nNext step:")
    print(
        "Inspect the mapping and candidate overlap before "
        "starting Step 3 ML."
    )


if __name__ == "__main__":
    main()


