# ============================================================
# STEP 2.5
# Phenotype Separation Analysis
# ============================================================
#
# Purpose
# -------
# Systematically evaluate all variable alignment positions
# for separation of binding-energy phenotypes among
# alternative amino-acid states.
#
# This step does NOT define final hotspots.
#
# It provides:
#   1. group-level binding-energy statistics
#   2. maximum mean separation
#   3. standardized effect size
#   4. Kruskal-Wallis statistic
#   5. permutation test
#   6. bootstrap confidence interval
#   7. sample-size-aware candidate ranking
#
# Input
# -----
# results/gst_aligned.fasta
# input/binding_energy.csv
#
# Output
# ------
# results/step2_5/
#
# ============================================================

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from scipy.stats import kruskal


# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = Path("results")

OUTPUT_DIR = (
    RESULTS_DIR /
    "step2_5"
)

ALIGNED_FASTA = (
    RESULTS_DIR /
    "gst_aligned.fasta"
)

ENERGY_FILE = (
    Path("input") /
    "binding_energy.csv"
)

# Only analyze positions with at least this fraction
# of non-gap residues.
MIN_NON_GAP_FRACTION = 0.80

# Minimum number of sequences per amino-acid group
MIN_GROUP_SIZE = 3

# Number of permutation replicates
N_PERMUTATIONS = 10000

# Bootstrap replicates
N_BOOTSTRAP = 5000

# Reproducibility
RANDOM_STATE = 42

# Number of top positions to visualize
TOP_N = 20

# Confidence interval
CI = 0.95


# ============================================================
# FASTA reader
# ============================================================

def read_fasta(fasta_file):

    sequences = []
    ids = []

    current_id = None
    current_seq = []

    with open(
        fasta_file,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_id is not None:

                    ids.append(
                        current_id
                    )

                    sequences.append(
                        "".join(
                            current_seq
                        ).upper()
                    )

                current_id = (
                    line[1:]
                    .split()[0]
                )

                current_seq = []

            else:

                current_seq.append(
                    line
                )

        # last sequence
        if current_id is not None:

            ids.append(
                current_id
            )

            sequences.append(
                "".join(
                    current_seq
                ).upper()
            )

    return ids, sequences


# ============================================================
# Load binding energy
# ============================================================

def load_energy(ids):

    if not ENERGY_FILE.exists():

        raise FileNotFoundError(
            f"Binding-energy file not found:\n"
            f"{ENERGY_FILE}"
        )

    df = pd.read_csv(
        ENERGY_FILE
    )

    required = {
        "GST_ID",
        "Binding_Energy"
    }

    missing = (
        required
        -
        set(df.columns)
    )

    if missing:

        raise ValueError(
            "Missing required columns: "
            +
            ", ".join(
                sorted(missing)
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

    # duplicate check
    if df["GST_ID"].duplicated().any():

        duplicated = df[
            df["GST_ID"].duplicated(
                keep=False
            )
        ]

        raise ValueError(
            "\nDuplicated GST_ID:\n"
            +
            duplicated.to_string(
                index=False
            )
        )

    # missing IDs
    missing_ids = (
        set(ids)
        -
        set(df["GST_ID"])
    )

    if missing_ids:

        raise ValueError(
            "\nMissing binding-energy data for:\n"
            +
            "\n".join(
                sorted(
                    missing_ids
                )
            )
        )

    # reorder according to FASTA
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
# Group statistics
# ============================================================

def group_statistics(
    aa,
    energy
):

    groups = {}

    for residue in sorted(
        set(aa)
    ):

        values = energy[
            aa == residue
        ]

        if len(values) == 0:
            continue

        groups[residue] = {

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

    return groups


# ============================================================
# Pairwise maximum mean separation
# ============================================================

def calculate_max_separation(
    groups
):

    valid_groups = {

        aa: data

        for aa, data
        in groups.items()

        if data["n"]
        >=
        MIN_GROUP_SIZE
    }

    if len(valid_groups) < 2:

        return (
            np.nan,
            None,
            None
        )

    max_difference = -np.inf
    high_group = None
    low_group = None

    amino_acids = list(
        valid_groups.keys()
    )

    for i in range(
        len(amino_acids)
    ):

        for j in range(
            i + 1,
            len(amino_acids)
        ):

            aa1 = amino_acids[i]
            aa2 = amino_acids[j]

            difference = abs(
                valid_groups[aa1]["mean"]
                -
                valid_groups[aa2]["mean"]
            )

            if difference > max_difference:

                max_difference = (
                    difference
                )

                if (
                    valid_groups[aa1]["mean"]
                    >
                    valid_groups[aa2]["mean"]
                ):

                    high_group = aa1
                    low_group = aa2

                else:

                    high_group = aa2
                    low_group = aa1

    return (
        float(max_difference),
        high_group,
        low_group
    )


# ============================================================
# Pooled within-group SD
# ============================================================

def calculate_pooled_sd(
    groups
):

    valid_groups = [

        data

        for data
        in groups.values()

        if data["n"]
        >=
        MIN_GROUP_SIZE

        and not np.isnan(
            data["sd"]
        )
    ]

    if len(valid_groups) < 2:

        return np.nan

    numerator = 0.0
    denominator = 0

    for data in valid_groups:

        n = data["n"]
        sd = data["sd"]

        numerator += (
            (n - 1)
            *
            sd ** 2
        )

        denominator += (
            n - 1
        )

    if denominator <= 0:

        return np.nan

    return float(
        np.sqrt(
            numerator /
            denominator
        )
    )


# ============================================================
# Standardized separation effect size
# ============================================================

def calculate_effect_size(
    max_separation,
    pooled_sd
):

    if (
        np.isnan(max_separation)
        or
        np.isnan(pooled_sd)
        or
        pooled_sd <= 0
    ):

        return np.nan

    return (
        max_separation /
        pooled_sd
    )


# ============================================================
# Kruskal-Wallis
# ============================================================

def calculate_kw(
    aa,
    energy
):

    groups = []

    for residue in sorted(
        set(aa)
    ):

        values = energy[
            aa == residue
        ]

        if len(values) >= MIN_GROUP_SIZE:

            groups.append(
                values
            )

    if len(groups) < 2:

        return (
            np.nan,
            np.nan
        )

    try:

        H, p = kruskal(
            *groups
        )

        return (
            float(H),
            float(p)
        )

    except Exception:

        return (
            np.nan,
            np.nan
        )


# ============================================================
# Permutation test
# ============================================================
#
# Null hypothesis:
# amino-acid identity is unrelated to binding energy.
#
# Test statistic:
# maximum difference between amino-acid group means.
#
# Important:
# The observed group labels are kept fixed.
# Energy values are randomly permuted.
#
# ============================================================

def permutation_test(
    aa,
    energy,
    observed_stat,
    rng,
    n_permutations=N_PERMUTATIONS
):

    if np.isnan(
        observed_stat
    ):

        return np.nan

    unique_aas = sorted(
        set(aa)
    )

    # Only groups satisfying minimum size
    valid_aas = [
        residue

        for residue
        in unique_aas

        if np.sum(
            aa == residue
        )
        >=
        MIN_GROUP_SIZE
    ]

    if len(valid_aas) < 2:

        return np.nan

    # Keep only valid groups
    mask = np.isin(
        aa,
        valid_aas
    )

    aa_valid = aa[
        mask
    ]

    energy_valid = energy[
        mask
    ]

    group_indices = {

        residue:
        np.where(
            aa_valid == residue
        )[0]

        for residue
        in valid_aas
    }

    permuted_stats = np.zeros(
        n_permutations,
        dtype=float
    )

    for i in range(
        n_permutations
    ):

        shuffled = rng.permutation(
            energy_valid
        )

        means = []

        for residue in valid_aas:

            idx = group_indices[
                residue
            ]

            means.append(
                np.mean(
                    shuffled[idx]
                )
            )

        permuted_stats[i] = (
            np.max(means)
            -
            np.min(means)
        )

    p = (
        np.sum(
            permuted_stats
            >=
            observed_stat
        )
        + 1
    ) / (
        n_permutations
        + 1
    )

    return float(p)


# ============================================================
# Bootstrap CI for maximum separation
# ============================================================

def bootstrap_separation_ci(
    aa,
    energy,
    rng,
    n_bootstrap=N_BOOTSTRAP
):

    valid_mask = np.array([
        np.sum(
            aa == residue
        ) >= MIN_GROUP_SIZE
        for residue in aa
    ])

    # Get valid AA states
    valid_aas = [

        residue

        for residue
        in sorted(
            set(aa)
        )

        if np.sum(
            aa == residue
        )
        >=
        MIN_GROUP_SIZE
    ]

    if len(valid_aas) < 2:

        return (
            np.nan,
            np.nan
        )

    boot_values = []

    for _ in range(
        n_bootstrap
    ):

        boot_energy = (
            energy.copy()
        )

        boot_aa = (
            aa.copy()
        )

        # Stratified bootstrap:
        # resample within each AA group
        sampled_energy = []

        for residue in valid_aas:

            values = energy[
                aa == residue
            ]

            sampled = rng.choice(
                values,
                size=len(values),
                replace=True
            )

            sampled_energy.append(
                (
                    residue,
                    sampled
                )
            )

        means = [

            np.mean(
                values
            )

            for residue, values
            in sampled_energy
        ]

        separation = (
            np.max(means)
            -
            np.min(means)
        )

        boot_values.append(
            separation
        )

    boot_values = np.array(
        boot_values
    )

    alpha = (
        1 -
        CI
    )

    lower = np.percentile(
        boot_values,
        100 *
        alpha /
        2
    )

    upper = np.percentile(
        boot_values,
        100 *
        (
            1 -
            alpha /
            2
        )
    )

    return (
        float(lower),
        float(upper)
    )


# ============================================================
# Analyze one position
# ============================================================

def analyze_position(
    position,
    column,
    energy,
    rng
):

    # remove gaps
    mask = (
        column != "-"
    )

    aa = column[
        mask
    ]

    y = energy[
        mask
    ]

    n = len(
        aa
    )

    non_gap_fraction = (
        n /
        len(column)
    )

    # --------------------------------------------------------
    # group information
    # --------------------------------------------------------

    groups = group_statistics(
        aa,
        y
    )

    valid_groups = {

        residue: data

        for residue, data
        in groups.items()

        if data["n"]
        >=
        MIN_GROUP_SIZE
    }

    n_groups = len(
        valid_groups
    )

    # --------------------------------------------------------
    # Shannon entropy
    # --------------------------------------------------------

    counts = Counter(
        aa
    )

    probabilities = (
        np.array(
            list(
                counts.values()
            )
        )
        /
        n
    )

    entropy = -np.sum(
        probabilities
        *
        np.log2(
            probabilities
        )
    )

    # --------------------------------------------------------
    # separation
    # --------------------------------------------------------

    (
        max_separation,
        high_group,
        low_group
    ) = calculate_max_separation(
        groups
    )

    pooled_sd = (
        calculate_pooled_sd(
            groups
        )
    )

    effect_size = (
        calculate_effect_size(
            max_separation,
            pooled_sd
        )
    )

    # --------------------------------------------------------
    # KW
    # --------------------------------------------------------

    kw_H, kw_p = (
        calculate_kw(
            column,
            energy
        )
    )

    # --------------------------------------------------------
    # permutation
    # --------------------------------------------------------

    permutation_p = (
        permutation_test(
            column,
            energy,
            max_separation,
            rng
        )
    )

    # --------------------------------------------------------
    # bootstrap CI
    # --------------------------------------------------------

    (
        ci_low,
        ci_high
    ) = bootstrap_separation_ci(
        column,
        energy,
        rng
    )

    # --------------------------------------------------------
    # sample-size information
    # --------------------------------------------------------

    min_group_n = (

        min(
            [
                data["n"]
                for data
                in valid_groups.values()
            ]
        )

        if valid_groups

        else 0
    )

    max_group_n = (

        max(
            [
                data["n"]
                for data
                in valid_groups.values()
            ]
        )

        if valid_groups

        else 0
    )

    # --------------------------------------------------------
    # result
    # --------------------------------------------------------

    result = {

        "Alignment_Position":
            position + 1,

        "N_NonGap":
            n,

        "NonGap_Fraction":
            non_gap_fraction,

        "N_Unique_AA":
            len(
                set(aa)
            ),

        "N_Valid_AA_Groups":
            n_groups,

        "Unique_AA":
            "".join(
                sorted(
                    set(aa)
                )
            ),

        "Shannon_Entropy":
            entropy,

        "Max_Mean_Separation":
            max_separation,

        "High_Energy_AA":
            high_group,

        "Low_Energy_AA":
            low_group,

        "Pooled_Within_Group_SD":
            pooled_sd,

        "Standardized_Separation":
            effect_size,

        "Kruskal_Wallis_H":
            kw_H,

        "Kruskal_Wallis_P":
            kw_p,

        "Permutation_P":
            permutation_p,

        "Bootstrap_CI_Lower":
            ci_low,

        "Bootstrap_CI_Upper":
            ci_high,

        "Min_Group_N":
            min_group_n,

        "Max_Group_N":
            max_group_n,

        "Group_Statistics":
            str(
                groups
            )
    }

    return result


# ============================================================
# Benjamini-Hochberg FDR
# ============================================================

def bh_fdr(
    p_values
):

    p = np.array(
        p_values,
        dtype=float
    )

    q = np.full(
        len(p),
        np.nan
    )

    valid = np.isfinite(
        p
    )

    if not np.any(valid):

        return q

    pv = p[
        valid
    ]

    order = np.argsort(
        pv
    )

    sorted_p = pv[
        order
    ]

    m = len(
        sorted_p
    )

    sorted_q = (
        sorted_p
        *
        m
        /
        np.arange(
            1,
            m + 1
        )
    )

    # enforce monotonicity
    sorted_q = np.minimum.accumulate(
        sorted_q[::-1]
    )[::-1]

    sorted_q = np.clip(
        sorted_q,
        0,
        1
    )

    q_valid = np.empty_like(
        sorted_q
    )

    q_valid[
        order
    ] = sorted_q

    q[
        valid
    ] = q_valid

    return q


# ============================================================
# Build candidate ranking
# ============================================================

def rank_positions(
    df
):

    # --------------------------------------------------------
    # Effect-size rank
    # --------------------------------------------------------

    df["Rank_Effect"] = (
        df[
            "Standardized_Separation"
        ]
        .rank(
            ascending=False,
            method="min"
        )
    )

    # --------------------------------------------------------
    # Absolute separation rank
    # --------------------------------------------------------

    df["Rank_Separation"] = (
        df[
            "Max_Mean_Separation"
        ]
        .rank(
            ascending=False,
            method="min"
        )
    )

    # --------------------------------------------------------
    # Permutation rank
    # --------------------------------------------------------

    df["Rank_Permutation"] = (
        df[
            "Permutation_P"
        ]
        .rank(
            ascending=True,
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
                "Rank_Effect",
                "Rank_Separation",
                "Rank_Permutation"
            ]
        ]
        .mean(
            axis=1
        )
    )

    return (
        df
        .sort_values(
            [
                "Combined_Rank",
                "Standardized_Separation"
            ],
            ascending=[
                True,
                False
            ]
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# Create plots
# ============================================================

def make_plots(
    df,
    sequences,
    energy
):

    print(
        "\nGenerating plots..."
    )

    # --------------------------------------------------------
    # Plot 1
    # Top positions by standardized separation
    # --------------------------------------------------------

    plot_df = (
        df
        .dropna(
            subset=[
                "Standardized_Separation"
            ]
        )
        .sort_values(
            "Standardized_Separation",
            ascending=False
        )
        .head(
            TOP_N
        )
        .sort_values(
            "Standardized_Separation"
        )
    )

    plt.figure(
        figsize=(
            9,
            7
        )
    )

    plt.barh(
        plot_df[
            "Alignment_Position"
        ].astype(str),
        plot_df[
            "Standardized_Separation"
        ]
    )

    plt.xlabel(
        "Standardized separation"
    )

    plt.ylabel(
        "Alignment position"
    )

    plt.title(
        "Top positions by binding-energy separation"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "top20_standardized_separation.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Plot 2
    # Absolute separation
    # --------------------------------------------------------

    plot_df = (
        df
        .dropna(
            subset=[
                "Max_Mean_Separation"
            ]
        )
        .sort_values(
            "Max_Mean_Separation",
            ascending=False
        )
        .head(
            TOP_N
        )
        .sort_values(
            "Max_Mean_Separation"
        )
    )

    plt.figure(
        figsize=(
            9,
            7
        )
    )

    plt.barh(
        plot_df[
            "Alignment_Position"
        ].astype(str),
        plot_df[
            "Max_Mean_Separation"
        ]
    )

    plt.xlabel(
        "Maximum mean binding-energy separation"
    )

    plt.ylabel(
        "Alignment position"
    )

    plt.title(
        "Top positions by absolute phenotype separation"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "top20_energy_separation.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Plot 3
    # Permutation P distribution
    # --------------------------------------------------------

    plt.figure(
        figsize=(
            8,
            6
        )
    )

    p_values = (
        df[
            "Permutation_P"
        ]
        .dropna()
        .values
    )

    if len(p_values) > 0:

        plt.hist(
            p_values,
            bins=20
        )

    plt.xlabel(
        "Permutation P-value"
    )

    plt.ylabel(
        "Number of positions"
    )

    plt.title(
        "Permutation-test distribution"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "permutation_p_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Plot 4
    # Top 20 separation vs effect size
    # --------------------------------------------------------

    plot_df = (
        df
        .dropna(
            subset=[
                "Max_Mean_Separation",
                "Standardized_Separation"
            ]
        )
    )

    plt.figure(
        figsize=(
            8,
            6
        )
    )

    plt.scatter(
        plot_df[
            "Max_Mean_Separation"
        ],
        plot_df[
            "Standardized_Separation"
        ]
    )

    plt.xlabel(
        "Maximum mean separation"
    )

    plt.ylabel(
        "Standardized separation"
    )

    plt.title(
        "Phenotype separation across variable positions"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "separation_vs_effect_size.png",
        dpi=300
    )

    plt.close()


# ============================================================
# Plot individual distributions for top positions
# ============================================================

def plot_top_distributions(
    df,
    sequences,
    energy
):

    top_positions = (
        df
        .head(
            TOP_N
        )[
            "Alignment_Position"
        ]
        .tolist()
    )

    for position in top_positions:

        column = np.array([
            seq[
                position - 1
            ]
            for seq in sequences
        ])

        mask = (
            column != "-"
        )

        aa = column[
            mask
        ]

        y = energy[
            mask
        ]

        valid_aas = [

            residue

            for residue
            in sorted(
                set(aa)
            )

            if np.sum(
                aa == residue
            )
            >=
            MIN_GROUP_SIZE
        ]

        if len(valid_aas) < 2:

            continue

        plt.figure(
            figsize=(
                8,
                6
            )
        )

        data = [
            y[
                aa == residue
            ]

            for residue
            in valid_aas
        ]

        plt.boxplot(
            data,
            showfliers=False
        )
        plt.xticks(
            ticks=range(1, len(valid_aas) + 1),
            labels=valid_aas
        )
        # individual points
        for i, values in enumerate(
            data,
            start=1
        ):

            jitter = (
                np.random
                .default_rng(
                    RANDOM_STATE
                )
                .normal(
                    i,
                    0.04,
                    size=len(values)
                )
            )

            plt.scatter(
                jitter,
                values,
                s=30,
                alpha=0.7
            )

        plt.xlabel(
            "Amino-acid state"
        )

        plt.ylabel(
            "Binding energy"
        )

        plt.title(
            f"Position {position}: "
            f"binding-energy distribution"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"position_{position}_distribution.png",
            dpi=300
        )

        plt.close()


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n")
    print("=" * 70)
    print(
        "STEP 2.5 - Phenotype Separation Analysis"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Load sequences
    # --------------------------------------------------------

    ids, sequences = read_fasta(
        ALIGNED_FASTA
    )

    print(
        f"\nSequences: "
        f"{len(sequences)}"
    )

    alignment_length = len(
        sequences[0]
    )

    print(
        f"Alignment length: "
        f"{alignment_length}"
    )

    # --------------------------------------------------------
    # Validate equal length
    # --------------------------------------------------------

    lengths = [
        len(seq)
        for seq in sequences
    ]

    if len(
        set(lengths)
    ) != 1:

        raise ValueError(
            "Alignment sequences have different lengths."
        )

    matrix = np.array([
        list(seq)
        for seq in sequences
    ])

    # --------------------------------------------------------
    # Load energy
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

    # --------------------------------------------------------
    # Random generator
    # --------------------------------------------------------

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    # --------------------------------------------------------
    # Analyze all positions
    # --------------------------------------------------------

    results = []

    print(
        "\nAnalyzing all alignment positions..."
    )

    for position in range(
        alignment_length
    ):

        column = matrix[
            :,
            position
        ]

        non_gap_fraction = (
            np.mean(
                column != "-"
            )
        )

        if (
            non_gap_fraction
            <
            MIN_NON_GAP_FRACTION
        ):

            continue

        # Only variable positions
        unique = set(
            column[
                column != "-"
            ]
        )

        if len(unique) < 2:

            continue

        result = analyze_position(
            position,
            column,
            energy,
            rng
        )

        results.append(
            result
        )

    df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # FDR
    # --------------------------------------------------------

    df[
        "Permutation_FDR"
    ] = bh_fdr(
        df[
            "Permutation_P"
        ]
    )

    df[
        "Kruskal_Wallis_FDR"
    ] = bh_fdr(
        df[
            "Kruskal_Wallis_P"
        ]
    )

    # --------------------------------------------------------
    # Ranking
    # --------------------------------------------------------

    df = rank_positions(
        df
    )

    # --------------------------------------------------------
    # Candidate categories
    # --------------------------------------------------------

    df[
        "Strong_Effect"
    ] = (
        df[
            "Standardized_Separation"
        ]
        >=
        0.8
    )

    df[
        "Large_Separation"
    ] = (
        df[
            "Max_Mean_Separation"
        ]
        >=
        3.0
    )

    df[
        "Permutation_Supported"
    ] = (
        df[
            "Permutation_FDR"
        ]
        <
        0.10
    )

    df[
        "Well_Supported_Candidate"
    ] = (
        df[
            "Strong_Effect"
        ]
        &
        df[
            "Large_Separation"
        ]
        &
        (
            df[
                "Permutation_Supported"
            ]
            |
            (
                df[
                    "Permutation_P"
                ]
                <
                0.05
            )
        )
    )

    # --------------------------------------------------------
    # Save all results
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_DIR /
        "step2_5_all_positions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Top 20
    # --------------------------------------------------------

    df.head(
        TOP_N
    ).to_csv(
        OUTPUT_DIR /
        "step2_5_top20.csv",
        index=False
    )

    # --------------------------------------------------------
    # Strong candidates
    # --------------------------------------------------------

    candidates = df[
        df[
            "Well_Supported_Candidate"
        ]
    ]

    candidates.to_csv(
        OUTPUT_DIR /
        "step2_5_supported_candidates.csv",
        index=False
    )

    # --------------------------------------------------------
    # Group statistics
    # --------------------------------------------------------

    group_rows = []

    for position in df[
        "Alignment_Position"
    ]:

        column = matrix[
            :,
            position - 1
        ]

        mask = (
            column != "-"
        )

        aa = column[
            mask
        ]

        y = energy[
            mask
        ]

        groups = group_statistics(
            aa,
            y
        )

        for residue, data in (
            groups.items()
        ):

            group_rows.append({

                "Alignment_Position":
                    position,

                "Amino_Acid":
                    residue,

                **data
            })

    group_df = pd.DataFrame(
        group_rows
    )

    group_df.to_csv(
        OUTPUT_DIR /
        "step2_5_group_statistics.csv",
        index=False
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    make_plots(
        df,
        sequences,
        energy
    )

    plot_top_distributions(
        df,
        sequences,
        energy
    )

    # --------------------------------------------------------
    # Summary report
    # --------------------------------------------------------

    report_file = (
        OUTPUT_DIR /
        "step2_5_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "STEP 2.5\n"
        )

        f.write(
            "Phenotype Separation Analysis\n"
        )

        f.write(
            "=" * 70 +
            "\n\n"
        )

        f.write(
            f"Variable positions analyzed: "
            f"{len(df)}\n"
        )

        f.write(
            f"Permutation FDR < 0.05: "
            f"{np.sum(df['Permutation_FDR'] < 0.05)}\n"
        )

        f.write(
            f"Permutation FDR < 0.10: "
            f"{np.sum(df['Permutation_FDR'] < 0.10)}\n"
        )

        f.write(
            f"Strong effect (standardized separation >= 0.8): "
            f"{np.sum(df['Strong_Effect'])}\n"
        )

        f.write(
            f"Large separation (>= 3 energy units): "
            f"{np.sum(df['Large_Separation'])}\n"
        )

        f.write(
            f"Well-supported candidates: "
            f"{np.sum(df['Well_Supported_Candidate'])}\n"
        )

        f.write(
            "\nTop 20 positions\n"
        )

        f.write(
            "-" * 70 +
            "\n"
        )

        columns = [

            "Alignment_Position",

            "Unique_AA",

            "N_Valid_AA_Groups",

            "Max_Mean_Separation",

            "High_Energy_AA",

            "Low_Energy_AA",

            "Standardized_Separation",

            "Kruskal_Wallis_P",

            "Kruskal_Wallis_FDR",

            "Permutation_P",

            "Permutation_FDR",

            "Bootstrap_CI_Lower",

            "Bootstrap_CI_Upper",

            "Min_Group_N",

            "Combined_Rank",

            "Well_Supported_Candidate"
        ]

        f.write(
            df[
                columns
            ]
            .head(
                TOP_N
            )
            .to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(
        "STEP 2.5 COMPLETED"
    )
    print("=" * 70)

    print(
        f"Variable positions analyzed: "
        f"{len(df)}"
    )

    print(
        f"Permutation FDR < 0.05: "
        f"{np.sum(df['Permutation_FDR'] < 0.05)}"
    )

    print(
        f"Permutation FDR < 0.10: "
        f"{np.sum(df['Permutation_FDR'] < 0.10)}"
    )

    print(
        f"Strong effect: "
        f"{np.sum(df['Strong_Effect'])}"
    )

    print(
        f"Large separation: "
        f"{np.sum(df['Large_Separation'])}"
    )

    print(
        f"Well-supported candidates: "
        f"{np.sum(df['Well_Supported_Candidate'])}"
    )

    print(
        "\nTop 20 positions:"
    )

    print(
        df[
            [
                "Alignment_Position",
                "Unique_AA",
                "Max_Mean_Separation",
                "High_Energy_AA",
                "Low_Energy_AA",
                "Standardized_Separation",
                "Permutation_P",
                "Permutation_FDR",
                "Min_Group_N",
                "Combined_Rank"
            ]
        ]
        .head(
            TOP_N
        )
        .to_string(
            index=False
        )
    )

    print(
        "\nOutput directory:"
    )

    print(
        f"  {OUTPUT_DIR}"
    )

    print(
        "\nKey files:"
    )

    print(
        "  step2_5_all_positions.csv"
    )

    print(
        "  step2_5_top20.csv"
    )

    print(
        "  step2_5_supported_candidates.csv"
    )

    print(
        "  step2_5_group_statistics.csv"
    )

    print(
        "  step2_5_report.txt"
    )

    print(
        "\nFigures:"
    )

    print(
        "  top20_standardized_separation.png"
    )

    print(
        "  top20_energy_separation.png"
    )

    print(
        "  permutation_p_distribution.png"
    )

    print(
        "  separation_vs_effect_size.png"
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    main()
