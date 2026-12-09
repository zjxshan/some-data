# ============================================================
# STEP 2
# GST sequence–binding energy association analysis
# ============================================================
#
# Scientific purpose
# ------------------
# Identify GST sequence positions associated with differences
# in anthocyanin-binding energy.
#
# This is an exploratory association-analysis step.
# It is NOT the final machine-learning model.
#
# Methods
# -------
# 1. Mutual Information
#       categorical amino-acid identity
#
# 2. Kruskal–Wallis test
#       binding-energy distributions among amino-acid states
#
# 3. Spearman correlation
#       amino-acid physicochemical properties vs binding energy
#
# 4. Benjamini–Hochberg FDR correction
#
# 5. Combined exploratory ranking
#
# Input
# -----
# results/gst_aligned.fasta
# input/binding_energy.csv
#
# Output
# ------
# results/step2/
#
# ============================================================

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from scipy.stats import (
    spearmanr,
    kruskal
)

from sklearn.feature_selection import (
    mutual_info_regression
)

from statsmodels.stats.multitest import (
    multipletests
)

from Bio import AlignIO


# ============================================================
# 1. Configuration
# ============================================================

RESULTS_DIR = Path("results")

OUTPUT_DIR = (
    RESULTS_DIR /
    "step2"
)

ALIGNED_FASTA = (
    RESULTS_DIR /
    "gst_aligned.fasta"
)

ENERGY_FILE = (
    Path("input") /
    "binding_energy.csv"
)

# Reliable-position threshold
MIN_NON_GAP_FRACTION = 0.80

# Minimum number of sequences required for an AA group
MIN_GROUP_SIZE = 2

# Statistical threshold
ALPHA = 0.05

# Reproducibility
RANDOM_STATE = 42


# ============================================================
# 2. Amino-acid physicochemical properties
# ============================================================
#
# Values are normalized within each property later.
#
# Sources:
# - Kyte & Doolittle hydropathy
# - standard biochemical amino-acid properties
#
# These are used only as interpretable descriptors of
# sequence variation.
#
# ============================================================

AA_PROPERTIES = {

    # Hydrophobicity: Kyte-Doolittle
    "hydrophobicity": {
        "A": 1.8,
        "C": 2.5,
        "D": -3.5,
        "E": -3.5,
        "F": 2.8,
        "G": -0.4,
        "H": -3.2,
        "I": 4.5,
        "K": -3.9,
        "L": 3.8,
        "M": 1.9,
        "N": -3.5,
        "P": -1.6,
        "Q": -3.5,
        "R": -4.5,
        "S": -0.8,
        "T": -0.7,
        "V": 4.2,
        "W": -0.9,
        "Y": -1.3,
    },

    # Approximate molecular volume
    "volume": {
        "A": 88.6,
        "C": 108.5,
        "D": 111.1,
        "E": 138.4,
        "F": 189.9,
        "G": 60.1,
        "H": 153.2,
        "I": 166.7,
        "K": 168.6,
        "L": 166.7,
        "M": 162.9,
        "N": 114.1,
        "P": 112.7,
        "Q": 143.8,
        "R": 173.4,
        "S": 89.0,
        "T": 116.1,
        "V": 140.0,
        "W": 227.8,
        "Y": 193.6,
    },

    # Approximate polarity scale
    "polarity": {
        "A": 8.1,
        "C": 5.5,
        "D": 13.0,
        "E": 12.3,
        "F": 5.2,
        "G": 9.0,
        "H": 10.4,
        "I": 5.2,
        "K": 11.3,
        "L": 4.9,
        "M": 5.7,
        "N": 11.6,
        "P": 8.0,
        "Q": 10.5,
        "R": 10.5,
        "S": 9.2,
        "T": 8.6,
        "V": 5.9,
        "W": 5.4,
        "Y": 6.2,
    },

    # Formal charge
    "charge": {
        "A": 0,
        "C": 0,
        "D": -1,
        "E": -1,
        "F": 0,
        "G": 0,
        "H": 0,
        "I": 0,
        "K": 1,
        "L": 0,
        "M": 0,
        "N": 0,
        "P": 0,
        "Q": 0,
        "R": 1,
        "S": 0,
        "T": 0,
        "V": 0,
        "W": 0,
        "Y": 0,
    },

    # Aromaticity
    "aromaticity": {
        "A": 0,
        "C": 0,
        "D": 0,
        "E": 0,
        "F": 1,
        "G": 0,
        "H": 1,
        "I": 0,
        "K": 0,
        "L": 0,
        "M": 0,
        "N": 0,
        "P": 0,
        "Q": 0,
        "R": 0,
        "S": 0,
        "T": 0,
        "V": 0,
        "W": 1,
        "Y": 1,
    },

    # Approximate H-bond donor count
    "hbond_donor": {
        "A": 0,
        "C": 1,
        "D": 0,
        "E": 0,
        "F": 0,
        "G": 0,
        "H": 1,
        "I": 0,
        "K": 1,
        "L": 0,
        "M": 0,
        "N": 1,
        "P": 0,
        "Q": 1,
        "R": 1,
        "S": 1,
        "T": 1,
        "V": 0,
        "W": 1,
        "Y": 1,
    },

    # Approximate H-bond acceptor count
    "hbond_acceptor": {
        "A": 0,
        "C": 1,
        "D": 2,
        "E": 2,
        "F": 0,
        "G": 0,
        "H": 1,
        "I": 0,
        "K": 1,
        "L": 0,
        "M": 1,
        "N": 2,
        "P": 0,
        "Q": 2,
        "R": 1,
        "S": 1,
        "T": 1,
        "V": 0,
        "W": 0,
        "Y": 1,
    }
}


# ============================================================
# 3. Load alignment
# ============================================================

def load_alignment():

    if not ALIGNED_FASTA.exists():

        raise FileNotFoundError(
            f"\nAlignment file not found:\n"
            f"{ALIGNED_FASTA}\n"
        )

    alignment = AlignIO.read(
        ALIGNED_FASTA,
        "fasta"
    )

    ids = [
        record.id
        for record in alignment
    ]

    matrix = np.array([
        list(
            str(record.seq).upper()
        )
        for record in alignment
    ])

    return alignment, ids, matrix


# ============================================================
# 4. Load binding energy
# ============================================================

def load_energy(ids):

    if not ENERGY_FILE.exists():

        raise FileNotFoundError(
            f"\nBinding-energy file not found:\n"
            f"{ENERGY_FILE}\n"
        )

    df = pd.read_csv(
        ENERGY_FILE
    )

    required = {
        "GST_ID",
        "Binding_Energy"
    }

    missing_columns = (
        required
        -
        set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(
                sorted(
                    missing_columns
                )
            )
        )

    df = df[
        [
            "GST_ID",
            "Binding_Energy"
        ]
    ].copy()

    df["GST_ID"] = (
        df["GST_ID"]
        .astype(str)
        .str.strip()
    )

    df["Binding_Energy"] = pd.to_numeric(
        df["Binding_Energy"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "GST_ID",
            "Binding_Energy"
        ]
    )

    # Duplicate check
    duplicated = (
        df["GST_ID"]
        .duplicated(
            keep=False
        )
    )

    if duplicated.any():

        raise ValueError(
            "\nDuplicated GST_ID detected:\n"
            +
            df.loc[
                duplicated
            ]
            .to_string(
                index=False
            )
        )

    # Missing sequence IDs
    missing = (
        set(ids)
        -
        set(df["GST_ID"])
    )

    if missing:

        raise ValueError(
            "\nMissing binding-energy records for:\n"
            +
            "\n".join(
                sorted(missing)
            )
        )

    # Reorder according to FASTA
    df = (
        df
        .set_index(
            "GST_ID"
        )
        .loc[ids]
        .reset_index()
    )

    return df


# ============================================================
# 5. Shannon entropy
# ============================================================

def calculate_entropy(
    aa_column
):

    aas = [
        aa
        for aa in aa_column
        if aa != "-"
    ]

    if len(aas) == 0:

        return np.nan

    counts = Counter(
        aas
    )

    total = len(aas)

    probabilities = (
        np.array(
            list(
                counts.values()
            )
        )
        /
        total
    )

    entropy = -np.sum(
        probabilities *
        np.log2(
            probabilities
        )
    )

    return entropy


# ============================================================
# 6. Mutual Information
# ============================================================

def calculate_mutual_information(
    aa_column,
    energy
):

    mask = (
        aa_column != "-"
    )

    aas = aa_column[
        mask
    ]

    y = energy[
        mask
    ]

    unique_aas = sorted(
        set(aas)
    )

    if len(unique_aas) < 2:

        return np.nan

    # Explicit categorical encoding.
    # The numerical labels are NOT interpreted as ordered.
    mapping = {
        aa: i
        for i, aa in enumerate(
            unique_aas
        )
    }

    X = np.array([
        mapping[aa]
        for aa in aas
    ])

    X = X.reshape(
        -1,
        1
    )

    try:

        mi = (
            mutual_info_regression(
                X,
                y,
                discrete_features=True,
                random_state=RANDOM_STATE
            )[0]
        )

    except Exception:

        mi = np.nan

    return mi


# ============================================================
# 7. Kruskal-Wallis test
# ============================================================

def calculate_kruskal(
    aa_column,
    energy
):

    mask = (
        aa_column != "-"
    )

    aas = aa_column[
        mask
    ]

    y = energy[
        mask
    ]

    groups = []

    for aa in sorted(
        set(aas)
    ):

        values = y[
            aas == aa
        ]

        if len(values) >= MIN_GROUP_SIZE:

            groups.append(
                values
            )

    if len(groups) < 2:

        return np.nan, np.nan

    try:

        H, p = kruskal(
            *groups
        )

    except Exception:

        H = np.nan
        p = np.nan

    return H, p


# ============================================================
# 8. Physicochemical Spearman analysis
# ============================================================

def calculate_property_correlations(
    aa_column,
    energy
):

    mask = (
        aa_column != "-"
    )

    aas = aa_column[
        mask
    ]

    y = energy[
        mask
    ]

    output = {}

    for property_name, values in (
        AA_PROPERTIES.items()
    ):

        property_vector = np.array([
            values[aa]
            for aa in aas
        ], dtype=float)

        if (
            np.std(
                property_vector
            )
            == 0
        ):

            rho = np.nan
            p = np.nan

        else:

            try:

                rho, p = spearmanr(
                    property_vector,
                    y
                )

            except Exception:

                rho = np.nan
                p = np.nan

        output[
            property_name
        ] = (
            rho,
            p
        )

    return output


# ============================================================
# 9. Group statistics
# ============================================================

def calculate_group_statistics(
    aa_column,
    energy
):

    mask = (
        aa_column != "-"
    )

    aas = aa_column[
        mask
    ]

    y = energy[
        mask
    ]

    statistics = {}

    for aa in sorted(
        set(aas)
    ):

        values = y[
            aas == aa
        ]

        statistics[aa] = {

            "n":
                int(
                    len(values)
                ),

            "mean":
                float(
                    np.mean(values)
                ),

            "median":
                float(
                    np.median(values)
                ),

            "sd":
                float(
                    np.std(
                        values,
                        ddof=1
                    )
                )
                if len(values) > 1
                else np.nan,

            "min":
                float(
                    np.min(values)
                ),

            "max":
                float(
                    np.max(values)
                )
        }

    return statistics


# ============================================================
# 10. Analyze every alignment position
# ============================================================

def analyze_positions(
    matrix,
    energy
):

    n_sequences, n_positions = (
        matrix.shape
    )

    results = []

    print("\n" + "=" * 70)
    print(
        "Analyzing sequence–binding energy associations"
    )
    print("=" * 70)

    for pos in range(
        n_positions
    ):

        column = matrix[
            :,
            pos
        ]

        # ----------------------------------------------------
        # Gap filtering
        # ----------------------------------------------------

        non_gap_mask = (
            column != "-"
        )

        n_non_gap = int(
            np.sum(
                non_gap_mask
            )
        )

        non_gap_fraction = (
            n_non_gap /
            n_sequences
        )

        if (
            non_gap_fraction
            <
            MIN_NON_GAP_FRACTION
        ):

            continue

        aa_column = column[
            non_gap_mask
        ]

        y = energy[
            non_gap_mask
        ]

        unique_aas = sorted(
            set(
                aa_column
            )
        )

        n_unique = len(
            unique_aas
        )

        if n_unique < 2:

            continue

        # ----------------------------------------------------
        # Entropy
        # ----------------------------------------------------

        entropy = (
            calculate_entropy(
                aa_column
            )
        )

        # ----------------------------------------------------
        # Amino-acid counts
        # ----------------------------------------------------

        counts = Counter(
            aa_column
        )

        major_aa, major_count = (
            counts.most_common(1)[0]
        )

        major_frequency = (
            major_count /
            len(aa_column)
        )

        # ----------------------------------------------------
        # Mutual information
        # ----------------------------------------------------

        mi = (
            calculate_mutual_information(
                column,
                energy
            )
        )

        # ----------------------------------------------------
        # Kruskal-Wallis
        # ----------------------------------------------------

        kw_H, kw_p = (
            calculate_kruskal(
                column,
                energy
            )
        )

        # ----------------------------------------------------
        # Physicochemical properties
        # ----------------------------------------------------

        property_results = (
            calculate_property_correlations(
                column,
                energy
            )
        )

        # ----------------------------------------------------
        # Group statistics
        # ----------------------------------------------------

        group_statistics = (
            calculate_group_statistics(
                column,
                energy
            )
        )

        # ----------------------------------------------------
        # Maximum difference among AA means
        # ----------------------------------------------------

        means = [
            data["mean"]
            for data
            in group_statistics.values()
            if not np.isnan(
                data["mean"]
            )
        ]

        if len(means) >= 2:

            max_mean_difference = (
                max(means)
                -
                min(means)
            )

        else:

            max_mean_difference = np.nan

        # ----------------------------------------------------
        # Build result
        # ----------------------------------------------------

        row = {

            "Alignment_Position":
                pos + 1,

            "N_NonGap":
                n_non_gap,

            "NonGap_Fraction":
                non_gap_fraction,

            "N_Unique_AA":
                n_unique,

            "Unique_AA":
                "".join(
                    unique_aas
                ),

            "Major_AA":
                major_aa,

            "Major_Frequency":
                major_frequency,

            "Shannon_Entropy":
                entropy,

            "Mutual_Information":
                mi,

            "Kruskal_Wallis_H":
                kw_H,

            "Kruskal_Wallis_P":
                kw_p,

            "Max_Mean_Difference":
                max_mean_difference,

            "AA_Group_Statistics":
                str(
                    group_statistics
                )
        }

        # Add physicochemical results
        for property_name, (
            rho,
            p
        ) in property_results.items():

            row[
                f"{property_name}_rho"
            ] = rho

            row[
                f"{property_name}_p"
            ] = p

        results.append(
            row
        )

    return pd.DataFrame(
        results
    )


# ============================================================
# 11. FDR correction
# ============================================================

def add_fdr(df, p_column):
    # 生成 FDR 列名：去掉最后一个下划线及其后的 'p' 或 'P'，再拼上 '_FDR'
    if p_column.endswith("_p") or p_column.endswith("_P"):
        fdr_column = p_column.rsplit("_", 1)[0] + "_FDR"
    else:
        fdr_column = p_column + "_FDR"   # 保底

    df[fdr_column] = np.nan
    valid = df[p_column].notna()
    if valid.sum() > 0:
        _, q_values, _, _ = multipletests(
            df.loc[valid, p_column],
            alpha=ALPHA,
            method="fdr_bh"
        )
        df.loc[valid, fdr_column] = q_values
    return df

# ============================================================
# 12. Add all FDR corrections
# ============================================================

def apply_all_fdr(
    df
):

    # Kruskal-Wallis
    df = add_fdr(
        df,
        "Kruskal_Wallis_P"
    )

    # Physicochemical properties
    for property_name in (
        AA_PROPERTIES.keys()
    ):

        df = add_fdr(
            df,
            f"{property_name}_p"
        )

    return df


# ============================================================
# 13. Create exploratory rankings
# ============================================================

def create_rankings(
    df
):

    # --------------------------------------------------------
    # Rank MI
    # --------------------------------------------------------

    df["Rank_MI"] = (
        df[
            "Mutual_Information"
        ]
        .rank(
            ascending=False,
            method="min"
        )
    )

    # --------------------------------------------------------
    # Rank Kruskal-Wallis
    # --------------------------------------------------------

    df["Rank_KW"] = (
        df[
            "Kruskal_Wallis_H"
        ]
        .rank(
            ascending=False,
            method="min"
        )
    )

    # --------------------------------------------------------
    # Maximum physicochemical association
    # --------------------------------------------------------

    rho_columns = [
        f"{p}_rho"
        for p in AA_PROPERTIES.keys()
    ]

    df[
        "Max_Abs_Property_Rho"
    ] = (
        df[
            rho_columns
        ]
        .abs()
        .max(
            axis=1
        )
    )

    df["Rank_Property"] = (
        df[
            "Max_Abs_Property_Rho"
        ]
        .rank(
            ascending=False,
            method="min"
        )
    )

    # --------------------------------------------------------
    # Combined exploratory rank
    # --------------------------------------------------------

    df[
        "Combined_Rank"
    ] = (
        df[
            [
                "Rank_MI",
                "Rank_KW",
                "Rank_Property"
            ]
        ]
        .mean(
            axis=1
        )
    )

    return (
        df
        .sort_values(
            "Combined_Rank"
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# 14. Identify consensus candidates
# ============================================================

def identify_candidates(
    df
):

    # Significant categorical association
    categorical_sig = (
        (
            df[
                "Kruskal_Wallis_FDR"
            ]
            < ALPHA
        )
        |
        (
            df[
                "Mutual_Information"
            ]
            >= df[
                "Mutual_Information"
            ].quantile(
                0.90
            )
        )
    )

    # Significant physicochemical association
    property_fdr_columns = [
        f"{p}_FDR"
        for p in AA_PROPERTIES.keys()
    ]

    property_sig = (
        df[
            property_fdr_columns
        ]
        .lt(ALPHA)
        .any(
            axis=1
        )
    )

    # Strong physicochemical association
    property_strong = (
        df[
            "Max_Abs_Property_Rho"
        ]
        >= 0.40
    )

    df[
        "Categorical_Association"
    ] = categorical_sig

    df[
        "Property_Association"
    ] = (
        property_sig
        |
        property_strong
    )

    df[
        "Consensus_Candidate"
    ] = (
        categorical_sig
        &
        (
            property_sig
            |
            property_strong
        )
    )

    return df


# ============================================================
# 15. Save outputs
# ============================================================

def save_outputs(
    df
):

    # --------------------------------------------------------
    # Full table
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_DIR /
        "step2_all_positions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Consensus candidates
    # --------------------------------------------------------

    candidates = df[
        df[
            "Consensus_Candidate"
        ]
    ].copy()

    candidates.to_csv(
        OUTPUT_DIR /
        "step2_consensus_candidates.csv",
        index=False
    )

    # --------------------------------------------------------
    # Top 30
    # --------------------------------------------------------

    df.head(
        min(30, len(df))
    ).to_csv(
        OUTPUT_DIR /
        "step2_top30_candidates.csv",
        index=False
    )

    # --------------------------------------------------------
    # Top 10
    # --------------------------------------------------------

    df.head(
        min(10, len(df))
    ).to_csv(
        OUTPUT_DIR /
        "step2_top10_candidates.csv",
        index=False
    )


# ============================================================
# 16. Write report
# ============================================================

def write_report(
    df
):

    report_file = (
        OUTPUT_DIR /
        "step2_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "GST Step 2\n"
        )

        f.write(
            "Sequence–Binding Energy Association Analysis\n"
        )

        f.write(
            "=" * 70 +
            "\n\n"
        )

        f.write(
            f"Analyzed reliable variable positions: "
            f"{len(df)}\n\n"
        )

        # ----------------------------------------------------
        # Significant results
        # ----------------------------------------------------

        f.write(
            "Statistically significant associations\n"
        )

        f.write(
            "-" * 70 +
            "\n"
        )

        f.write(
            "Kruskal-Wallis FDR < 0.05: "
            f"{np.sum(df['Kruskal_Wallis_FDR'] < ALPHA)}\n"
        )

        for property_name in (
            AA_PROPERTIES.keys()
        ):

            column = (
                f"{property_name}_FDR"
            )

            f.write(
                f"{property_name} FDR < 0.05: "
                f"{np.sum(df[column] < ALPHA)}\n"
            )

        f.write(
            "\nConsensus candidates: "
            f"{np.sum(df['Consensus_Candidate'])}\n\n"
        )

        # ----------------------------------------------------
        # Top candidates
        # ----------------------------------------------------

        f.write(
            "Top 20 positions by combined exploratory rank\n"
        )

        f.write(
            "-" * 70 +
            "\n"
        )

        columns = [

            "Alignment_Position",

            "N_Unique_AA",

            "Unique_AA",

            "Shannon_Entropy",

            "Mutual_Information",

            "Kruskal_Wallis_H",

            "Kruskal_Wallis_FDR",

            "Max_Abs_Property_Rho",

            "Combined_Rank",

            "Consensus_Candidate"
        ]

        f.write(
            df[
                columns
            ]
            .head(20)
            .to_string(
                index=False
            )
        )

    return report_file


# ============================================================
# 17. Main
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n")
    print("=" * 70)
    print(
        "GST Sequence–Binding Energy Association"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Load alignment
    # --------------------------------------------------------

    alignment, ids, matrix = (
        load_alignment()
    )

    print(
        f"\nSequences: "
        f"{len(ids)}"
    )

    print(
        f"Alignment length: "
        f"{matrix.shape[1]}"
    )

    # --------------------------------------------------------
    # Load binding energy
    # --------------------------------------------------------

    energy_df = load_energy(
        ids
    )

    energy = (
        energy_df[
            "Binding_Energy"
        ]
        .values
        .astype(float)
    )

    print(
        f"Binding-energy records: "
        f"{len(energy)}"
    )

    print(
        f"Binding-energy range: "
        f"{energy.min():.3f} – "
        f"{energy.max():.3f}"
    )

    # --------------------------------------------------------
    # Analyze
    # --------------------------------------------------------

    result_df = (
        analyze_positions(
            matrix,
            energy
        )
    )

    # --------------------------------------------------------
    # FDR
    # --------------------------------------------------------

    result_df = (
        apply_all_fdr(
            result_df
        )
    )

    # --------------------------------------------------------
    # Ranking
    # --------------------------------------------------------

    result_df = (
        create_rankings(
            result_df
        )
    )

    # --------------------------------------------------------
    # Candidates
    # --------------------------------------------------------

    result_df = (
        identify_candidates(
            result_df
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_outputs(
        result_df
    )

    report = (
        write_report(
            result_df
        )
    )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("STEP 2 COMPLETED")
    print("=" * 70)

    print(
        f"Reliable variable positions analyzed: "
        f"{len(result_df)}"
    )

    print(
        "\nKruskal-Wallis FDR < 0.05: "
        f"{np.sum(result_df['Kruskal_Wallis_FDR'] < ALPHA)}"
    )

    print(
        "\nPhysicochemical properties with FDR < 0.05:"
    )

    for property_name in (
        AA_PROPERTIES.keys()
    ):

        column = (
            f"{property_name}_FDR"
        )

        count = np.sum(
            result_df[column]
            < ALPHA
        )

        print(
            f"  {property_name}: "
            f"{count}"
        )

    print(
        "\nConsensus candidates: "
        f"{np.sum(result_df['Consensus_Candidate'])}"
    )

    print(
        "\nTop 20 candidate positions:"
    )

    print(
        result_df[
            [
                "Alignment_Position",
                "N_Unique_AA",
                "Unique_AA",
                "Shannon_Entropy",
                "Mutual_Information",
                "Kruskal_Wallis_H",
                "Kruskal_Wallis_FDR",
                "Max_Abs_Property_Rho",
                "Combined_Rank",
                "Consensus_Candidate"
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    print(
        "\nOutput files:"
    )

    print(
        f"  {OUTPUT_DIR / 'step2_all_positions.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'step2_consensus_candidates.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'step2_top30_candidates.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'step2_top10_candidates.csv'}"
    )

    print(
        f"  {report}"
    )


# ============================================================
# 18. Run
# ============================================================

if __name__ == "__main__":

    main()
