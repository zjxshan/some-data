#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3.2
GST Elastic Net Regression
Nested Cross-Validation + Stability Selection
======================================================================

Purpose
-------
Identify physicochemical sequence features associated with binding
energy while controlling overfitting in the small-sample/high-
dimensional setting.

Dataset
-------
n = 35 GST sequences
p = 440 physicochemical features

Design
------
Outer CV:
    5-fold repeated 20 times

Inner CV:
    5-fold CV for alpha and l1_ratio selection

Model:
    StandardScaler + ElasticNet

Important
---------
1. PCA is NOT used as the predictive input.
2. Literature residues are NOT used for model selection.
3. Step 2.5 candidate positions are NOT used for model selection.
4. Feature selection occurs independently within each training fold.
5. Stability is assessed across repeated outer folds.
6. Position-level aggregation is performed after feature-level analysis.

Outputs
-------
results/step3/step3_2/

    outer_cv_predictions.csv
    outer_cv_metrics.csv
    hyperparameter_summary.csv

    feature_stability.csv
    position_stability.csv
    coefficient_summary.csv

    elastic_net_summary.txt

    prediction_observed_vs_predicted.png
    metric_distribution.png
    feature_stability.png
    position_stability.png
"""

from pathlib import Path

import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr

from sklearn.exceptions import ConvergenceWarning

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import (
    RepeatedKFold,
    KFold,
    GridSearchCV
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


warnings.filterwarnings(
    "ignore",
    category=ConvergenceWarning
)


# ======================================================================
# Configuration
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"

STEP3_DIR = RESULTS_DIR / "step3"

OUTPUT_DIR = STEP3_DIR / "step3_2"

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

RANDOM_STATE = 42

OUTER_SPLITS = 5
OUTER_REPEATS = 20

INNER_SPLITS = 5

# Elastic Net parameter grid
ALPHA_GRID = np.logspace(
    -3,
    1,
    25
)

L1_RATIO_GRID = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    1.00
]

# Feature selection threshold
COEF_TOL = 1e-8


# ======================================================================
# Load feature matrix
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
            "GST_ID column not found."
        )

    feature_cols = [
        c for c in df.columns
        if c != "GST_ID"
    ]

    X = df[
        feature_cols
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if X.isna().sum().sum() > 0:

        raise ValueError(
            "Feature matrix contains missing values."
        )

    if len(df) != 35:

        raise ValueError(
            f"Expected 35 GSTs, "
            f"found {len(df)}."
        )

    print(
        f"Samples: {len(df)}"
    )

    print(
        f"Features: {len(feature_cols)}"
    )

    return (
        df["GST_ID"].astype(str),
        X
    )


# ======================================================================
# Locate and load energy data
# ======================================================================

def find_energy_file():

    candidates = [

        RESULTS_DIR /
        "binding_energy.csv",

        RESULTS_DIR /
        "binding_energy.xlsx",

        RESULTS_DIR /
        "binding_energy.xls",

        RESULTS_DIR /
        "binding_energy_data.csv",

        RESULTS_DIR /
        "binding_energy_data.xlsx",

        BASE_DIR /
        "input" /
        "binding_energy.csv",

        BASE_DIR /
        "input" /
        "binding_energy.xlsx",

    ]

    for path in candidates:

        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not locate binding-energy file.\n"
        "Please modify ENERGY_FILE."
    )


def load_energy(path):

    if path.suffix.lower() == ".csv":

        df = pd.read_csv(path)

    elif path.suffix.lower() in [
        ".xlsx",
        ".xls"
    ]:

        df = pd.read_excel(path)

    else:

        raise ValueError(
            "Unsupported energy file format."
        )

    id_candidates = [
        "GST_ID",
        "GST",
        "Protein",
        "Protein_ID",
        "ID",
        "Name"
    ]

    energy_candidates = [
        "Binding_Energy",
        "Binding Energy",
        "binding_energy",
        "binding energy",
        "Energy",
        "energy",
        "ΔG",
        "dG"
    ]

    id_col = None
    energy_col = None

    for c in id_candidates:

        if c in df.columns:
            id_col = c
            break

    for c in energy_candidates:

        if c in df.columns:
            energy_col = c
            break

    if id_col is None:

        raise ValueError(
            "GST ID column not found."
        )

    if energy_col is None:

        raise ValueError(
            "Binding-energy column not found."
        )

    result = df[
        [
            id_col,
            energy_col
        ]
    ].copy()

    result.columns = [
        "GST_ID",
        "Binding_Energy"
    ]

    result["GST_ID"] = (
        result["GST_ID"]
        .astype(str)
        .str.strip()
    )

    result["Binding_Energy"] = pd.to_numeric(
        result["Binding_Energy"],
        errors="coerce"
    )

    result = result.dropna()

    if result["GST_ID"].duplicated().any():

        duplicates = result[
            result["GST_ID"].duplicated(
                keep=False
            )
        ]

        raise ValueError(
            "Duplicated GST_ID detected:\n"
            + duplicates.to_string(
                index=False
            )
        )

    return result


# ======================================================================
# Feature metadata
# ======================================================================

def parse_feature_metadata(
    feature_names
):
    """
    Convert feature names such as

        Pos216_Hydrophobicity
        Pos216_Volume
        Pos216_Charge

    into:

        MSA_Position
        Property
    """

    records = []

    for feature in feature_names:

        feature_str = str(feature)

        position = np.nan
        property_name = "Unknown"

        if feature_str.startswith("Pos"):

            try:

                position_part = (
                    feature_str
                    .split("_")[0]
                )

                position = int(
                    position_part.replace(
                        "Pos",
                        ""
                    )
                )

            except Exception:

                position = np.nan

        if "Hydrophobicity" in feature_str:

            property_name = (
                "Hydrophobicity"
            )

        elif "Volume" in feature_str:

            property_name = "Volume"

        elif "Charge" in feature_str:

            property_name = "Charge"

        records.append({

            "Feature":
                feature,

            "MSA_Position":
                position,

            "Property":
                property_name

        })

    return pd.DataFrame(
        records
    )


# ======================================================================
# Elastic Net model
# ======================================================================

def build_model():

    model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "elasticnet",
            ElasticNet(
                max_iter=100000,
                tol=1e-6,
                random_state=RANDOM_STATE
            )
        )

    ])

    return model


# ======================================================================
# Metrics
# ======================================================================

def calculate_metrics(
    y_true,
    y_pred
):

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    rho, rho_p = spearmanr(
        y_true,
        y_pred
    )

    try:

        pearson_r, pearson_p = pearsonr(
            y_true,
            y_pred
        )

    except Exception:

        pearson_r = np.nan
        pearson_p = np.nan

    return {

        "RMSE":
            rmse,

        "MAE":
            mae,

        "R2":
            r2,

        "Spearman_rho":
            rho,

        "Spearman_p":
            rho_p,

        "Pearson_r":
            pearson_r,

        "Pearson_p":
            pearson_p

    }


# ======================================================================
# Nested repeated CV
# ======================================================================

def run_nested_cv(
    X,
    y,
    feature_names
):

    outer_cv = RepeatedKFold(
        n_splits=OUTER_SPLITS,
        n_repeats=OUTER_REPEATS,
        random_state=RANDOM_STATE
    )

    inner_cv = KFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    predictions = []

    metrics = []

    coefficient_records = []

    hyperparameter_records = []

    iteration = 0

    total_iterations = (
        OUTER_SPLITS *
        OUTER_REPEATS
    )

    for train_idx, test_idx in outer_cv.split(X):

        iteration += 1

        print(
            f"\rOuter CV "
            f"{iteration}/"
            f"{total_iterations}",
            end=""
        )

        X_train = X.iloc[
            train_idx
        ]

        X_test = X.iloc[
            test_idx
        ]

        y_train = y.iloc[
            train_idx
        ]

        y_test = y.iloc[
            test_idx
        ]

        model = build_model()

        param_grid = {

            "elasticnet__alpha":
                ALPHA_GRID,

            "elasticnet__l1_ratio":
                L1_RATIO_GRID

        }

        search = GridSearchCV(

            estimator=model,

            param_grid=param_grid,

            scoring="neg_mean_squared_error",

            cv=inner_cv,

            n_jobs=-1,

            refit=True

        )

        search.fit(
            X_train,
            y_train
        )

        best_model = (
            search.best_estimator_
        )

        y_pred = (
            best_model
            .predict(X_test)
        )

        metric = calculate_metrics(
            y_test.values,
            y_pred
        )

        metric["Iteration"] = (
            iteration
        )

        metrics.append(
            metric
        )

        # ----------------------------------------------------------
        # Predictions
        # ----------------------------------------------------------

        for idx, true, pred in zip(
            test_idx,
            y_test.values,
            y_pred
        ):

            predictions.append({

                "Iteration":
                    iteration,

                "Sample_Index":
                    idx,

                "GST_ID":
                    str(idx),

                "Observed":
                    true,

                "Predicted":
                    pred

            })

        # ----------------------------------------------------------
        # Hyperparameters
        # ----------------------------------------------------------

        hyperparameter_records.append({

            "Iteration":
                iteration,

            "Alpha":
                search.best_params_[
                    "elasticnet__alpha"
                ],

            "L1_Ratio":
                search.best_params_[
                    "elasticnet__l1_ratio"
                ],

            "Inner_CV_Best_Score":
                search.best_score_

        })

        # ----------------------------------------------------------
        # Coefficients
        # ----------------------------------------------------------

        coefficients = (
            best_model[
                "elasticnet"
            ].coef_
        )

        for feature, coef in zip(
            feature_names,
            coefficients
        ):

            coefficient_records.append({

                "Iteration":
                    iteration,

                "Feature":
                    feature,

                "Coefficient":
                    coef,

                "Selected":
                    abs(coef) >
                    COEF_TOL

            })

    print()

    return (
        pd.DataFrame(predictions),
        pd.DataFrame(metrics),
        pd.DataFrame(
            hyperparameter_records
        ),
        pd.DataFrame(
            coefficient_records
        )
    )


# ======================================================================
# Stability analysis
# ======================================================================

def summarize_feature_stability(
    coefficient_df,
    feature_metadata
):

    summary = []

    total_iterations = (
        coefficient_df[
            "Iteration"
        ].nunique()
    )

    for feature, group in (
        coefficient_df
        .groupby("Feature")
    ):

        coefficients = (
            group[
                "Coefficient"
            ]
            .values
        )

        selected = (
            np.abs(coefficients)
            > COEF_TOL
        )

        selected_count = (
            selected.sum()
        )

        summary.append({

            "Feature":
                feature,

            "MSA_Position":
                feature_metadata
                .loc[
                    feature_metadata[
                        "Feature"
                    ] == feature,
                    "MSA_Position"
                ]
                .iloc[0],

            "Property":
                feature_metadata
                .loc[
                    feature_metadata[
                        "Feature"
                    ] == feature,
                    "Property"
                ]
                .iloc[0],

            "Selection_Count":
                selected_count,

            "Selection_Frequency":
                selected_count /
                total_iterations,

            "Mean_Coefficient":
                coefficients.mean(),

            "Median_Coefficient":
                np.median(
                    coefficients
                ),

            "Mean_Abs_Coefficient":
                np.mean(
                    np.abs(
                        coefficients
                    )
                ),

            "Median_Abs_Coefficient":
                np.median(
                    np.abs(
                        coefficients
                    )
                ),

            "Coefficient_SD":
                np.std(
                    coefficients
                ),

            "Positive_Fraction":
                np.mean(
                    coefficients > 0
                ),

            "Negative_Fraction":
                np.mean(
                    coefficients < 0
                )

        })

    result = pd.DataFrame(
        summary
    )

    result = result.sort_values(
        [
            "Selection_Frequency",
            "Mean_Abs_Coefficient"
        ],
        ascending=False
    )

    return result


# ======================================================================
# Position-level aggregation
# ======================================================================

def summarize_position_stability(
    feature_stability
):

    records = []

    for position, group in (
        feature_stability
        .groupby("MSA_Position")
    ):

        group = group.copy()

        # Best property at this position
        best_idx = (
            group[
                "Selection_Frequency"
            ]
            .idxmax()
        )

        best_feature = (
            group.loc[
                best_idx,
                "Feature"
            ]
        )

        best_property = (
            group.loc[
                best_idx,
                "Property"
            ]
        )

        best_frequency = (
            group.loc[
                best_idx,
                "Selection_Frequency"
            ]
        )

        # Position-level stability:
        # maximum selection frequency
        # among the three physicochemical
        # properties.
        position_frequency = (
            group[
                "Selection_Frequency"
            ]
            .max()
        )

        # Number of properties selected
        # with frequency >= 0.5
        n_stable_properties = (
            (
                group[
                    "Selection_Frequency"
                ] >= 0.50
            )
            .sum()
        )

        records.append({

            "MSA_Position":
                int(position),

            "Best_Feature":
                best_feature,

            "Best_Property":
                best_property,

            "Best_Selection_Frequency":
                best_frequency,

            "Position_Selection_Frequency":
                position_frequency,

            "N_Stable_Properties":
                n_stable_properties,

            "Mean_Abs_Coefficient":
                group[
                    "Mean_Abs_Coefficient"
                ].max(),

            "Mean_Absolute_Coefficient":
                group[
                    "Mean_Abs_Coefficient"
                ].mean(),

            "Properties":

                ";".join(
                    group[
                        "Property"
                    ]
                    .astype(str)
                )

        })

    result = pd.DataFrame(
        records
    )

    result = result.sort_values(
        [
            "Position_Selection_Frequency",
            "Mean_Abs_Coefficient"
        ],
        ascending=False
    )

    return result


# ======================================================================
# Coefficient summary
# ======================================================================

def summarize_coefficients(
    coefficient_df
):

    result = (
        coefficient_df
        .groupby("Feature")
        .agg(

            Mean_Coefficient=(
                "Coefficient",
                "mean"
            ),

            Median_Coefficient=(
                "Coefficient",
                "median"
            ),

            SD_Coefficient=(
                "Coefficient",
                "std"
            ),

            Mean_Abs_Coefficient=(
                "Coefficient",
                lambda x:
                np.mean(
                    np.abs(x)
                )
            ),

            Max_Abs_Coefficient=(
                "Coefficient",
                lambda x:
                np.max(
                    np.abs(x)
                )

            )

        )
        .reset_index()
    )

    return result


# ======================================================================
# Plots
# ======================================================================

def plot_predictions(
    prediction_df
):

    y_true = (
        prediction_df[
            "Observed"
        ]
    )

    y_pred = (
        prediction_df[
            "Predicted"
        ]
    )

    plt.figure(
        figsize=(7, 7)
    )

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.65
    )

    lim_min = min(
        y_true.min(),
        y_pred.min()
    )

    lim_max = max(
        y_true.max(),
        y_pred.max()
    )

    plt.plot(
        [lim_min, lim_max],
        [lim_min, lim_max],
        linestyle="--"
    )

    plt.xlabel(
        "Observed Binding Energy"
    )

    plt.ylabel(
        "Out-of-fold Predicted Binding Energy"
    )

    plt.title(
        "Elastic Net: Observed vs Predicted"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "prediction_observed_vs_predicted.png",
        dpi=300
    )

    plt.close()


def plot_metric_distribution(
    metrics_df
):

    metric_names = [
        "R2",
        "RMSE",
        "MAE",
        "Spearman_rho"
    ]

    for metric in metric_names:

        plt.figure(
            figsize=(7, 5)
        )

        plt.hist(
            metrics_df[metric],
            bins=20
        )

        plt.xlabel(
            metric
        )

        plt.ylabel(
            "Frequency"
        )

        plt.title(
            f"Outer-CV Distribution: {metric}"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"metric_{metric}.png",
            dpi=300
        )

        plt.close()


def plot_feature_stability(
    feature_stability
):

    top = (
        feature_stability
        .head(20)
        .sort_values(
            "Selection_Frequency"
        )
    )

    plt.figure(
        figsize=(9, 7)
    )

    plt.barh(
        top["Feature"],
        top[
            "Selection_Frequency"
        ]
    )

    plt.xlabel(
        "Selection Frequency"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Elastic Net Feature Stability"
    )

    plt.xlim(
        0,
        1
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "feature_stability.png",
        dpi=300
    )

    plt.close()


def plot_position_stability(
    position_stability
):

    top = (
        position_stability
        .head(20)
        .sort_values(
            "Position_Selection_Frequency"
        )
    )

    labels = (
        top[
            "MSA_Position"
        ]
        .astype(int)
        .astype(str)
    )

    plt.figure(
        figsize=(8, 7)
    )

    plt.barh(
        labels,
        top[
            "Position_Selection_Frequency"
        ]
    )

    plt.xlabel(
        "Position Selection Frequency"
    )

    plt.ylabel(
        "MSA Position"
    )

    plt.title(
        "Elastic Net Position Stability"
    )

    plt.xlim(
        0,
        1
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "position_stability.png",
        dpi=300
    )

    plt.close()


# ======================================================================
# Summary
# ======================================================================

def write_summary(
    feature_df,
    energy_df,
    metrics_df,
    hyperparameters,
    feature_stability,
    position_stability
):

    lines = []

    lines.append(
        "=" * 70
    )

    lines.append(
        "STEP 3.2 SUMMARY"
    )

    lines.append(
        "GST Elastic Net Regression"
    )

    lines.append(
        "=" * 70
    )

    lines.append("")

    lines.append(
        "DATASET"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"GST sequences: "
        f"{len(feature_df)}"
    )

    lines.append(
        f"Features: "
        f"{feature_df.shape[1] - 1}"
    )

    lines.append(
        f"Binding-energy records: "
        f"{len(energy_df)}"
    )

    lines.append("")

    lines.append(
        "CROSS-VALIDATION"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"Outer folds: "
        f"{OUTER_SPLITS}"
    )

    lines.append(
        f"Outer repeats: "
        f"{OUTER_REPEATS}"
    )

    lines.append(
        f"Total outer iterations: "
        f"{OUTER_SPLITS * OUTER_REPEATS}"
    )

    lines.append(
        f"Inner folds: "
        f"{INNER_SPLITS}"
    )

    lines.append("")

    lines.append(
        "OUTER-CV PERFORMANCE"
    )

    lines.append(
        "-" * 70
    )

    for metric in [
        "R2",
        "RMSE",
        "MAE",
        "Spearman_rho"
    ]:

        values = metrics_df[
            metric
        ]

        lines.append(

            f"{metric}: "
            f"mean = "
            f"{values.mean():.4f}; "
            f"median = "
            f"{values.median():.4f}; "
            f"SD = "
            f"{values.std():.4f}"

        )

    lines.append("")

    lines.append(
        "HYPERPARAMETERS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(

        f"Alpha median: "
        f"{hyperparameters['Alpha'].median():.6g}"

    )

    lines.append(

        f"Alpha range: "
        f"{hyperparameters['Alpha'].min():.6g} – "
        f"{hyperparameters['Alpha'].max():.6g}"

    )

    lines.append(

        f"L1 ratio median: "
        f"{hyperparameters['L1_Ratio'].median():.3f}"

    )

    lines.append(

        f"L1 ratio range: "
        f"{hyperparameters['L1_Ratio'].min():.3f} – "
        f"{hyperparameters['L1_Ratio'].max():.3f}"

    )

    lines.append("")

    lines.append(
        "FEATURE STABILITY"
    )

    lines.append(
        "-" * 70
    )

    lines.append(

        f"Features selected at least once: "
        f"{np.sum(feature_stability['Selection_Frequency'] > 0)}"

    )

    lines.append(

        f"Features selected >=50% of iterations: "
        f"{np.sum(feature_stability['Selection_Frequency'] >= 0.50)}"

    )

    lines.append(

        f"Features selected >=75% of iterations: "
        f"{np.sum(feature_stability['Selection_Frequency'] >= 0.75)}"

    )

    lines.append(

        f"Features selected >=90% of iterations: "
        f"{np.sum(feature_stability['Selection_Frequency'] >= 0.90)}"

    )

    lines.append("")

    lines.append(
        "TOP POSITION-LEVEL CANDIDATES"
    )

    lines.append(
        "-" * 70
    )

    top_positions = (
        position_stability
        .head(20)
    )

    for _, row in (
        top_positions.iterrows()
    ):

        lines.append(

            f"Position "
            f"{int(row['MSA_Position'])}: "
            f"{row['Best_Feature']} | "
            f"frequency = "
            f"{row['Position_Selection_Frequency']:.3f}"

        )

    lines.append("")

    lines.append(
        "INTERPRETATION"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        "Elastic Net was evaluated using repeated nested "
        "cross-validation."
    )

    lines.append(
        "Feature stability reflects selection frequency across "
        "outer-CV iterations."
    )

    lines.append(
        "Position-level stability is derived from the "
        "physicochemical features mapped to each MSA position."
    )

    lines.append(
        "Literature-derived residues and Step 2.5 candidates "
        "were not used to select model features."
    )

    lines.append(
        "Stable Elastic Net features should be interpreted as "
        "candidate associations rather than causal determinants."
    )

    with open(
        OUTPUT_DIR /
        "elastic_net_summary.txt",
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

    print(
        "STEP 3.2"
    )

    print(
        "GST Elastic Net Regression"
    )

    print("=" * 70)

    # --------------------------------------------------------------
    # Load data
    # --------------------------------------------------------------

    print(
        "\nLoading ML feature matrix..."
    )

    gst_ids, X = load_features()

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

    # --------------------------------------------------------------
    # Match samples
    # --------------------------------------------------------------

    feature_sample_df = pd.DataFrame({

        "GST_ID":
            gst_ids

    })

    merged = (
        feature_sample_df
        .merge(
            energy_df,
            on="GST_ID",
            how="inner"
        )
    )

    if len(merged) != 35:

        raise ValueError(
            f"Expected 35 matched GSTs, "
            f"found {len(merged)}."
        )

    # Preserve correct ordering
    order = merged[
        "GST_ID"
    ].tolist()

    X = X.copy()

    X.insert(
        0,
        "GST_ID",
        gst_ids.values
    )

    X = X.set_index(
        "GST_ID"
    ).loc[
        order
    ]

    X = X.reset_index()

    y = merged[
        "Binding_Energy"
    ].reset_index(
        drop=True
    )

    X_features = X.drop(
        columns=[
            "GST_ID"
        ]
    )

    feature_names = (
        X_features.columns
        .tolist()
    )

    # --------------------------------------------------------------
    # Metadata
    # --------------------------------------------------------------

    feature_metadata = (
        parse_feature_metadata(
            feature_names
        )
    )

    feature_metadata.to_csv(
        OUTPUT_DIR /
        "feature_metadata.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Nested CV
    # --------------------------------------------------------------

    print(
        "\nRunning repeated nested "
        "Elastic Net CV..."
    )

    (
        prediction_df,
        metrics_df,
        hyperparameters,
        coefficient_df
    ) = run_nested_cv(
        X_features,
        y,
        feature_names
    )

    # --------------------------------------------------------------
    # Correct GST IDs in prediction table
    # --------------------------------------------------------------

    prediction_df[
        "GST_ID"
    ] = prediction_df[
        "Sample_Index"
    ].apply(
        lambda x:
        order[int(x)]
    )

    prediction_df.to_csv(
        OUTPUT_DIR /
        "outer_cv_predictions.csv",
        index=False
    )

    metrics_df.to_csv(
        OUTPUT_DIR /
        "outer_cv_metrics.csv",
        index=False
    )

    hyperparameters.to_csv(
        OUTPUT_DIR /
        "hyperparameter_summary.csv",
        index=False
    )

    coefficient_df.to_csv(
        OUTPUT_DIR /
        "coefficient_all_iterations.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Stability
    # --------------------------------------------------------------

    print(
        "\nCalculating feature stability..."
    )

    feature_stability = (
        summarize_feature_stability(
            coefficient_df,
            feature_metadata
        )
    )

    feature_stability.to_csv(
        OUTPUT_DIR /
        "feature_stability.csv",
        index=False
    )

    print(
        "\nAggregating to residue positions..."
    )

    position_stability = (
        summarize_position_stability(
            feature_stability
        )
    )

    position_stability.to_csv(
        OUTPUT_DIR /
        "position_stability.csv",
        index=False
    )

    coefficient_summary = (
        summarize_coefficients(
            coefficient_df
        )
    )

    coefficient_summary.to_csv(
        OUTPUT_DIR /
        "coefficient_summary.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Plots
    # --------------------------------------------------------------

    print(
        "\nGenerating plots..."
    )

    plot_predictions(
        prediction_df
    )

    plot_metric_distribution(
        metrics_df
    )

    plot_feature_stability(
        feature_stability
    )

    plot_position_stability(
        position_stability
    )

    # --------------------------------------------------------------
    # Summary
    # --------------------------------------------------------------

    write_summary(
        X,
        energy_df,
        metrics_df,
        hyperparameters,
        feature_stability,
        position_stability
    )

    # --------------------------------------------------------------
    # Final console output
    # --------------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "STEP 3.2 COMPLETED"
    )

    print("=" * 70)

    print(
        f"\nGST sequences: "
        f"{len(X)}"
    )

    print(
        f"Features: "
        f"{len(feature_names)}"
    )

    print(
        f"Outer CV iterations: "
        f"{len(metrics_df)}"
    )

    print(
        "\nPerformance:"
    )

    print(
        f"  Mean R2: "
        f"{metrics_df['R2'].mean():.4f}"
    )

    print(
        f"  Median R2: "
        f"{metrics_df['R2'].median():.4f}"
    )

    print(
        f"  Mean RMSE: "
        f"{metrics_df['RMSE'].mean():.4f}"
    )

    print(
        f"  Mean MAE: "
        f"{metrics_df['MAE'].mean():.4f}"
    )

    print(
        f"  Mean Spearman rho: "
        f"{metrics_df['Spearman_rho'].mean():.4f}"
    )

    print(
        "\nStable features:"
    )

    print(
        f"  >=50%: "
        f"{np.sum(feature_stability['Selection_Frequency'] >= 0.50)}"
    )

    print(
        f"  >=75%: "
        f"{np.sum(feature_stability['Selection_Frequency'] >= 0.75)}"
    )

    print(
        f"  >=90%: "
        f"{np.sum(feature_stability['Selection_Frequency'] >= 0.90)}"
    )

    print(
        "\nOutput directory:"
    )

    print(
        f"  {OUTPUT_DIR}"
    )

    print(
        "\nNext:"
    )

    print(
        "Review Elastic Net performance, "
        "hyperparameter stability, and "
        "feature/position selection frequencies."
    )


if __name__ == "__main__":
    main()
