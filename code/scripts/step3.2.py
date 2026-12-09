#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3.1
GST Physicochemical PCA + Correlation + Binding-energy Landscape
======================================================================

Input
-----
results/step3/physicochemical_matrix_ml.csv
binding-energy file

Purpose
-------
1. Examine redundancy among physicochemical features
2. Perform PCA on the 35 x p feature matrix
3. Quantify explained variance
4. Visualize GST distribution in PCA space
5. Project binding energy onto PCA space
6. Evaluate correlations between PCs and binding energy

IMPORTANT
---------
- PCA is exploratory only.
- PCA is NOT used as the final predictive model.
- Binding energy is NOT used to construct PCA.
- Standardization is performed before PCA.
- No supervised feature selection is performed here.
- GST-36 / PtGSTF8 is not included.

Outputs
-------
results/step3/step3_1/

    pca_scores.csv
    pca_loadings.csv
    pca_explained_variance.csv
    feature_correlation_summary.csv
    pc_binding_energy_correlation.csv

    pca_scree_plot.png
    pca_variance_curve.png
    pca_1_2_binding_energy.png
    pca_1_3_binding_energy.png
    pca_2_3_binding_energy.png
    feature_correlation_histogram.png

    step3_1_summary.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ======================================================================
# Configuration
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"
STEP3_DIR = RESULTS_DIR / "step3"
OUTPUT_DIR = STEP3_DIR / "step3_1"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FEATURE_FILE = (
    STEP3_DIR /
    "physicochemical_matrix_ml.csv"
)

ENERGY_FILE = (
    RESULTS_DIR /
    "binding_energy.csv"
)

N_PCS_TO_SAVE = 10


# ======================================================================
# Utilities
# ======================================================================

def find_energy_file():

    candidates = [
        RESULTS_DIR / "binding_energy.csv",
        RESULTS_DIR / "binding_energy.xlsx",
        RESULTS_DIR / "binding_energy.xls",
        RESULTS_DIR / "binding_energy_data.csv",
        RESULTS_DIR / "binding_energy_data.xlsx",
        BASE_DIR / "input" / "binding_energy.csv",
        BASE_DIR / "input" / "binding_energy.xlsx",
    ]

    for path in candidates:

        if path.exists():
            return path

    raise FileNotFoundError(
        "\nCould not automatically locate the binding-energy file.\n"
        "Please set ENERGY_FILE in the script to the correct file.\n"
        f"Searched locations:\n"
        + "\n".join(
            str(x) for x in candidates
        )
    )


def load_energy(path):

    suffix = path.suffix.lower()

    if suffix == ".csv":

        df = pd.read_csv(path)

    elif suffix in [".xlsx", ".xls"]:

        df = pd.read_excel(path)

    else:

        raise ValueError(
            f"Unsupported energy file format: {suffix}"
        )

    # --------------------------------------------------------------
    # Identify GST ID
    # --------------------------------------------------------------

    id_candidates = [
        "GST_ID",
        "GST",
        "Protein",
        "Protein_ID",
        "ID",
        "Name",
    ]

    id_col = None

    for col in id_candidates:

        if col in df.columns:
            id_col = col
            break

    if id_col is None:

        raise ValueError(
            "Could not identify GST ID column.\n"
            f"Available columns: {list(df.columns)}"
        )

    # --------------------------------------------------------------
    # Identify energy
    # --------------------------------------------------------------

    energy_candidates = [
        "Binding_Energy",
        "Binding Energy",
        "binding_energy",
        "binding energy",
        "Energy",
        "energy",
        "ΔG",
        "dG",
    ]

    energy_col = None

    for col in energy_candidates:

        if col in df.columns:
            energy_col = col
            break

    if energy_col is None:

        raise ValueError(
            "Could not identify binding-energy column.\n"
            f"Available columns: {list(df.columns)}"
        )

    result = df[
        [id_col, energy_col]
    ].copy()

    result.columns = [
        "GST_ID",
        "Binding_Energy"
    ]

    result["Binding_Energy"] = pd.to_numeric(
        result["Binding_Energy"],
        errors="coerce"
    )

    result = result.dropna(
        subset=[
            "GST_ID",
            "Binding_Energy"
        ]
    )

    result["GST_ID"] = (
        result["GST_ID"]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------------
    # Duplicate QC
    # --------------------------------------------------------------

    duplicates = (
        result["GST_ID"]
        .duplicated(
            keep=False
        )
    )

    if duplicates.any():

        dup = result.loc[
            duplicates
        ]

        raise ValueError(
            "Duplicated GST_ID detected:\n"
            f"{dup.to_string(index=False)}"
        )

    return result


# ======================================================================
# Feature loading
# ======================================================================

def load_features():

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            f"Feature matrix not found:\n"
            f"{FEATURE_FILE}"
        )

    df = pd.read_csv(
        FEATURE_FILE
    )

    if "GST_ID" not in df.columns:

        raise ValueError(
            "GST_ID column missing."
        )

    feature_columns = [
        c for c in df.columns
        if c != "GST_ID"
    ]

    X = df[
        feature_columns
    ].copy()

    # --------------------------------------------------------------
    # Numerical QC
    # --------------------------------------------------------------

    for col in feature_columns:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    missing = int(
        X.isna().sum().sum()
    )

    if missing > 0:

        raise ValueError(
            f"ML feature matrix contains "
            f"{missing} missing values."
        )

    # --------------------------------------------------------------
    # Constant feature QC
    # --------------------------------------------------------------

    constant = [
        c for c in feature_columns
        if X[c].nunique() <= 1
    ]

    if constant:

        raise ValueError(
            f"Constant features remain: "
            f"{len(constant)}"
        )

    print(
        f"Samples: {len(df)}"
    )

    print(
        f"Features: {len(feature_columns)}"
    )

    return (
        df["GST_ID"].astype(str),
        X
    )


# ======================================================================
# Feature correlation
# ======================================================================

def analyze_feature_correlation(X):

    print(
        "\nCalculating feature correlations..."
    )

    corr = X.corr(
        method="spearman"
    )

    upper = corr.where(
        np.triu(
            np.ones(
                corr.shape
            ),
            k=1
        ).astype(bool)
    )

    values = (
        upper
        .stack()
        .abs()
        .values
    )

    if len(values) == 0:

        return pd.DataFrame()

    summary = pd.DataFrame({

        "Metric": [

            "N_feature_pairs",

            "Mean_abs_Spearman",

            "Median_abs_Spearman",

            "Fraction_abs_rho_ge_0.7",

            "Fraction_abs_rho_ge_0.8",

            "Fraction_abs_rho_ge_0.9",

            "Max_abs_Spearman",

        ],

        "Value": [

            len(values),

            np.mean(values),

            np.median(values),

            np.mean(
                values >= 0.7
            ),

            np.mean(
                values >= 0.8
            ),

            np.mean(
                values >= 0.9
            ),

            np.max(values),

        ]

    })

    return summary


# ======================================================================
# PCA
# ======================================================================

def perform_pca(X):

    print(
        "\nStandardizing physicochemical features..."
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print(
        "Running PCA..."
    )

    # Full PCA
    pca_full = PCA()

    scores_full = (
        pca_full
        .fit_transform(X_scaled)
    )

    explained = (
        pca_full
        .explained_variance_ratio_
    )

    cumulative = np.cumsum(
        explained
    )

    # Number of PCs needed
    pc_80 = np.argmax(
        cumulative >= 0.80
    ) + 1

    pc_90 = np.argmax(
        cumulative >= 0.90
    ) + 1

    pc_95 = np.argmax(
        cumulative >= 0.95
    ) + 1

    n_save = min(
        N_PCS_TO_SAVE,
        scores_full.shape[1]
    )

    scores = scores_full[
        :, :n_save
    ]

    loadings = (
        pca_full
        .components_
        [:n_save, :]
        .T
    )

    explained_df = pd.DataFrame({

        "PC": [
            f"PC{i+1}"
            for i in range(
                len(explained)
            )
        ],

        "Explained_Variance":
            explained,

        "Cumulative_Variance":
            cumulative,

    })

    scores_df = pd.DataFrame(
        scores,
        columns=[
            f"PC{i+1}"
            for i in range(n_save)
        ]
    )

    loadings_df = pd.DataFrame(
        loadings,
        columns=[
            f"PC{i+1}"
            for i in range(n_save)
        ]
    )

    loadings_df.insert(
        0,
        "Feature",
        X.columns
    )

    print(
        f"\nPCs explaining >=80% variance: "
        f"{pc_80}"
    )

    print(
        f"PCs explaining >=90% variance: "
        f"{pc_90}"
    )

    print(
        f"PCs explaining >=95% variance: "
        f"{pc_95}"
    )

    print(
        f"PC1 variance: "
        f"{explained[0]:.4f}"
    )

    print(
        f"PC2 variance: "
        f"{explained[1]:.4f}"
    )

    print(
        f"PC3 variance: "
        f"{explained[2]:.4f}"
    )

    return (
        pca_full,
        scaler,
        explained_df,
        scores_df,
        loadings_df
    )


# ======================================================================
# Binding-energy correlation with PCs
# ======================================================================

def pc_energy_analysis(
    scores_df,
    energy_df
):

    merged = scores_df.merge(
        energy_df,
        on="GST_ID",
        how="inner"
    )

    if len(merged) != 35:

        raise ValueError(
            f"Expected 35 matched GSTs, "
            f"found {len(merged)}."
        )

    records = []

    pc_columns = [
        c for c in scores_df.columns
        if c.startswith("PC")
    ]

    y = merged[
        "Binding_Energy"
    ].values

    for pc in pc_columns:

        x = merged[pc].values

        pearson_r, pearson_p = pearsonr(
            x,
            y
        )

        spearman_rho, spearman_p = (
            spearmanr(
                x,
                y
            )
        )

        records.append({

            "PC": pc,

            "Pearson_r":
                pearson_r,

            "Pearson_p":
                pearson_p,

            "Spearman_rho":
                spearman_rho,

            "Spearman_p":
                spearman_p,

        })

    return (
        merged,
        pd.DataFrame(records)
    )


# ======================================================================
# Plotting
# ======================================================================

def plot_scree(
    explained_df
):

    plt.figure(
        figsize=(8, 5)
    )

    x = np.arange(
        1,
        len(explained_df) + 1
    )

    y = (
        explained_df[
            "Explained_Variance"
        ]
        .values
    )

    plt.plot(
        x,
        y,
        marker="o"
    )

    plt.xlabel(
        "Principal Component"
    )

    plt.ylabel(
        "Explained Variance Ratio"
    )

    plt.title(
        "PCA Scree Plot"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "pca_scree_plot.png",
        dpi=300
    )

    plt.close()


def plot_variance_curve(
    explained_df
):

    plt.figure(
        figsize=(8, 5)
    )

    x = np.arange(
        1,
        len(explained_df) + 1
    )

    y = (
        explained_df[
            "Cumulative_Variance"
        ]
        .values
    )

    plt.plot(
        x,
        y,
        marker="o"
    )

    plt.axhline(
        0.80,
        linestyle="--"
    )

    plt.axhline(
        0.90,
        linestyle="--"
    )

    plt.axhline(
        0.95,
        linestyle="--"
    )

    plt.xlabel(
        "Number of Principal Components"
    )

    plt.ylabel(
        "Cumulative Explained Variance"
    )

    plt.title(
        "Cumulative PCA Explained Variance"
    )

    plt.ylim(
        0,
        1.02
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "pca_variance_curve.png",
        dpi=300
    )

    plt.close()


def plot_pca_pair(
    merged,
    xpc,
    ypc,
    filename,
    title
):

    plt.figure(
        figsize=(8, 6)
    )

    scatter = plt.scatter(
        merged[xpc],
        merged[ypc],
        c=merged[
            "Binding_Energy"
        ],
        s=70
    )

    plt.xlabel(
        xpc
    )

    plt.ylabel(
        ypc
    )

    plt.title(
        title
    )

    cbar = plt.colorbar(
        scatter
    )

    cbar.set_label(
        "Binding Energy"
    )

    for _, row in merged.iterrows():

        plt.annotate(
            row["GST_ID"],
            (
                row[xpc],
                row[ypc]
            ),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points"
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        filename,
        dpi=300
    )

    plt.close()


def plot_correlation_histogram(
    X
):

    corr = X.corr(
        method="spearman"
    )

    upper = corr.where(
        np.triu(
            np.ones(
                corr.shape
            ),
            k=1
        ).astype(bool)
    )

    values = (
        upper
        .stack()
        .values
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        values,
        bins=40
    )

    plt.xlabel(
        "Spearman correlation"
    )

    plt.ylabel(
        "Number of feature pairs"
    )

    plt.title(
        "Distribution of Feature Correlations"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "feature_correlation_histogram.png",
        dpi=300
    )

    plt.close()


# ======================================================================
# PCA loading inspection
# ======================================================================

def top_pca_features(
    loadings_df,
    n=20
):

    records = []

    pc_columns = [
        c for c in loadings_df.columns
        if c.startswith("PC")
    ]

    for pc in pc_columns:

        temp = loadings_df[
            [
                "Feature",
                pc
            ]
        ].copy()

        temp["Abs_Loading"] = (
            temp[pc].abs()
        )

        temp = temp.sort_values(
            "Abs_Loading",
            ascending=False
        )

        top = temp.head(n)

        for _, row in top.iterrows():

            records.append({

                "PC": pc,

                "Feature":
                    row["Feature"],

                "Loading":
                    row[pc],

                "Abs_Loading":
                    row["Abs_Loading"],

            })

    return pd.DataFrame(
        records
    )


# ======================================================================
# Summary
# ======================================================================

def write_summary(
    feature_df,
    explained_df,
    corr_summary,
    energy_corr
):

    cumulative = (
        explained_df[
            "Cumulative_Variance"
        ]
        .values
    )

    pc80 = np.argmax(
        cumulative >= 0.80
    ) + 1

    pc90 = np.argmax(
        cumulative >= 0.90
    ) + 1

    pc95 = np.argmax(
        cumulative >= 0.95
    ) + 1

    lines = [

        "=" * 70,

        "STEP 3.1 SUMMARY",

        "GST Physicochemical PCA + Binding-energy Landscape",

        "=" * 70,

        "",

        "DATASET",

        "-" * 70,

        f"GST sequences: "
        f"{len(feature_df)}",

        f"Physicochemical features: "
        f"{feature_df.shape[1] - 1}",

        "",

        "PCA",

        "-" * 70,

        f"PCs required for 80% variance: "
        f"{pc80}",

        f"PCs required for 90% variance: "
        f"{pc90}",

        f"PCs required for 95% variance: "
        f"{pc95}",

        f"PC1 explained variance: "
        f"{explained_df.iloc[0]['Explained_Variance']:.4f}",

        f"PC2 explained variance: "
        f"{explained_df.iloc[1]['Explained_Variance']:.4f}",

        f"PC3 explained variance: "
        f"{explained_df.iloc[2]['Explained_Variance']:.4f}",

        "",

        "FEATURE CORRELATION",

        "-" * 70,

    ]

    if not corr_summary.empty:

        for _, row in corr_summary.iterrows():

            lines.append(
                f"{row['Metric']}: "
                f"{row['Value']:.6f}"
                if isinstance(
                    row["Value"],
                    (float, np.floating)
                )
                else
                f"{row['Metric']}: "
                f"{row['Value']}"
            )

    lines.extend([

        "",

        "PC vs BINDING ENERGY",

        "-" * 70,

    ])

    for _, row in energy_corr.iterrows():

        lines.append(

            f"{row['PC']}: "
            f"Pearson r = "
            f"{row['Pearson_r']:.4f}, "
            f"p = "
            f"{row['Pearson_p']:.4g}; "
            f"Spearman rho = "
            f"{row['Spearman_rho']:.4f}, "
            f"p = "
            f"{row['Spearman_p']:.4g}"

        )

    lines.extend([

        "",

        "INTERPRETATION NOTE",

        "-" * 70,

        "PCA is exploratory and unsupervised.",

        "Binding energy was not used to construct the PCA.",

        "A PC-energy correlation does not by itself establish "
        "causality or predictive performance.",

        "Supervised prediction will be evaluated separately "
        "using cross-validated Elastic Net and XGBoost.",

    ])

    with open(
        OUTPUT_DIR /
        "step3_1_summary.txt",
        "w"
    ) as f:

        f.write(
            "\n".join(lines)
        )


# ======================================================================
# Main
# ======================================================================

def main():

    print("=" * 70)
    print("STEP 3.1")
    print(
        "GST Physicochemical PCA + "
        "Binding-energy Landscape"
    )
    print("=" * 70)

    # --------------------------------------------------------------
    # Load features
    # --------------------------------------------------------------

    print(
        "\nLoading ML feature matrix..."
    )

    gst_ids, X = load_features()

    feature_df = X.copy()

    feature_df.insert(
        0,
        "GST_ID",
        gst_ids
    )

    # --------------------------------------------------------------
    # Load energy
    # --------------------------------------------------------------

    print(
        "\nLoading binding-energy data..."
    )

    energy_path = find_energy_file()

    print(
        f"Energy file: "
        f"{energy_path}"
    )

    energy_df = load_energy(
        energy_path
    )

    print(
        f"Binding-energy records: "
        f"{len(energy_df)}"
    )

    # --------------------------------------------------------------
    # Feature correlation
    # --------------------------------------------------------------

    corr_summary = (
        analyze_feature_correlation(
            X
        )
    )

    corr_summary.to_csv(
        OUTPUT_DIR /
        "feature_correlation_summary.csv",
        index=False
    )

    # --------------------------------------------------------------
    # PCA
    # --------------------------------------------------------------

    (
        pca,
        scaler,
        explained_df,
        scores_df,
        loadings_df
    ) = perform_pca(
        X
    )

    # Add GST ID
    scores_df.insert(
        0,
        "GST_ID",
        gst_ids.values
    )

    explained_df.to_csv(
        OUTPUT_DIR /
        "pca_explained_variance.csv",
        index=False
    )

    scores_df.to_csv(
        OUTPUT_DIR /
        "pca_scores.csv",
        index=False
    )

    loadings_df.to_csv(
        OUTPUT_DIR /
        "pca_loadings.csv",
        index=False
    )

    # --------------------------------------------------------------
    # PCA vs binding energy
    # --------------------------------------------------------------

    (
        merged,
        energy_corr
    ) = pc_energy_analysis(
        scores_df,
        energy_df
    )

    energy_corr.to_csv(
        OUTPUT_DIR /
        "pc_binding_energy_correlation.csv",
        index=False
    )

    # --------------------------------------------------------------
    # PCA feature loadings
    # --------------------------------------------------------------

    top_loading_df = top_pca_features(
        loadings_df,
        n=20
    )

    top_loading_df.to_csv(
        OUTPUT_DIR /
        "top_pca_features.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Plots
    # --------------------------------------------------------------

    print(
        "\nGenerating plots..."
    )

    plot_scree(
        explained_df
    )

    plot_variance_curve(
        explained_df
    )

    plot_pca_pair(
        merged,
        "PC1",
        "PC2",
        "pca_1_2_binding_energy.png",
        "GST Physicochemical PCA: PC1 vs PC2"
    )

    plot_pca_pair(
        merged,
        "PC1",
        "PC3",
        "pca_1_3_binding_energy.png",
        "GST Physicochemical PCA: PC1 vs PC3"
    )

    plot_pca_pair(
        merged,
        "PC2",
        "PC3",
        "pca_2_3_binding_energy.png",
        "GST Physicochemical PCA: PC2 vs PC3"
    )

    plot_correlation_histogram(
        X
    )

    # --------------------------------------------------------------
    # Summary
    # --------------------------------------------------------------

    write_summary(
        feature_df,
        explained_df,
        corr_summary,
        energy_corr
    )

    # --------------------------------------------------------------
    # Final output
    # --------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 3.1 COMPLETED")
    print("=" * 70)

    print(
        f"\nGST sequences: "
        f"{len(X)}"
    )

    print(
        f"ML features: "
        f"{X.shape[1]}"
    )

    print(
        f"PC1 variance: "
        f"{explained_df.iloc[0]['Explained_Variance']:.4f}"
    )

    print(
        f"PC2 variance: "
        f"{explained_df.iloc[1]['Explained_Variance']:.4f}"
    )

    print(
        f"PC3 variance: "
        f"{explained_df.iloc[2]['Explained_Variance']:.4f}"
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
        "  pca_explained_variance.csv"
    )

    print(
        "  pca_scores.csv"
    )

    print(
        "  pca_loadings.csv"
    )

    print(
        "  pc_binding_energy_correlation.csv"
    )

    print(
        "  top_pca_features.csv"
    )

    print(
        "  step3_1_summary.txt"
    )

    print(
        "\nNext:"
    )

    print(
        "Review PCA variance, feature redundancy, "
        "and PC-binding-energy relationships."
    )


if __name__ == "__main__":
    main()
