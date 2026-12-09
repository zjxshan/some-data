#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3.2-QC
Correct handling of ConstantInputWarning
======================================================================

Purpose
-------
Recalculate outer-CV performance metrics from the already completed
Elastic Net predictions.

Important
---------
ConstantInputWarning in Pearson/Spearman correlation is NOT treated
as model failure.

For each outer-CV iteration:

    RMSE / MAE / R2
        -> always calculated

    Pearson / Spearman
        -> calculated only when both observed and predicted values
           have non-zero variance

Undefined correlations are recorded as NaN.

No outer-CV iteration is discarded.

======================================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr,
    spearmanr
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# ======================================================================
# Paths
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]

STEP3_DIR = (
    BASE_DIR /
    "results" /
    "step3"
)

INPUT_DIR = (
    STEP3_DIR /
    "step3_2"
)

OUTPUT_DIR = (
    STEP3_DIR /
    "step3_2_qc"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


PREDICTION_FILE = (
    INPUT_DIR /
    "outer_cv_predictions.csv"
)

METRIC_FILE = (
    INPUT_DIR /
    "outer_cv_metrics.csv"
)


# ======================================================================
# Safe correlation
# ======================================================================

def safe_spearman(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    if len(y_true) < 3:

        return np.nan, np.nan

    if np.std(y_true) == 0:

        return np.nan, np.nan

    if np.std(y_pred) == 0:

        return np.nan, np.nan

    rho, p = spearmanr(
        y_true,
        y_pred
    )

    return rho, p


def safe_pearson(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    if len(y_true) < 3:

        return np.nan, np.nan

    if np.std(y_true) == 0:

        return np.nan, np.nan

    if np.std(y_pred) == 0:

        return np.nan, np.nan

    r, p = pearsonr(
        y_true,
        y_pred
    )

    return r, p


# ======================================================================
# Calculate metrics for one fold
# ======================================================================

def calculate_fold_metrics(
    group
):

    y_true = (
        group["Observed"]
        .astype(float)
        .values
    )

    y_pred = (
        group["Predicted"]
        .astype(float)
        .values
    )

    # --------------------------------------------------------------
    # Basic predictive metrics
    # --------------------------------------------------------------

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

    # --------------------------------------------------------------
    # Safe correlations
    # --------------------------------------------------------------

    spearman_rho, spearman_p = (
        safe_spearman(
            y_true,
            y_pred
        )
    )

    pearson_r, pearson_p = (
        safe_pearson(
            y_true,
            y_pred
        )
    )

    # --------------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------------

    observed_std = np.std(
        y_true
    )

    predicted_std = np.std(
        y_pred
    )

    observed_constant = (
        observed_std == 0
    )

    predicted_constant = (
        predicted_std == 0
    )

    correlation_defined = (
        not observed_constant
        and
        not predicted_constant
        and
        len(y_true) >= 3
    )

    return {

        "Iteration":
            group["Iteration"].iloc[0],

        "N_Test":
            len(group),

        "RMSE":
            rmse,

        "MAE":
            mae,

        "R2":
            r2,

        "Spearman_rho":
            spearman_rho,

        "Spearman_p":
            spearman_p,

        "Pearson_r":
            pearson_r,

        "Pearson_p":
            pearson_p,

        "Observed_SD":
            observed_std,

        "Predicted_SD":
            predicted_std,

        "Observed_Constant":
            observed_constant,

        "Predicted_Constant":
            predicted_constant,

        "Correlation_Defined":
            correlation_defined

    }


# ======================================================================
# Summary helper
# ======================================================================

def summarize_metric(
    df,
    column
):

    values = (
        pd.to_numeric(
            df[column],
            errors="coerce"
        )
        .dropna()
    )

    if len(values) == 0:

        return {

            "N_valid": 0,
            "N_invalid": len(df),
            "Mean": np.nan,
            "Median": np.nan,
            "SD": np.nan,
            "Min": np.nan,
            "Max": np.nan

        }

    return {

        "N_valid":
            len(values),

        "N_invalid":
            len(df) - len(values),

        "Mean":
            values.mean(),

        "Median":
            values.median(),

        "SD":
            values.std(),

        "Min":
            values.min(),

        "Max":
            values.max()

    }


# ======================================================================
# Main
# ======================================================================

def main():

    print(
        "=" * 70
    )

    print(
        "STEP 3.2-QC"
    )

    print(
        "Correct ConstantInput handling"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------------

    if not PREDICTION_FILE.exists():

        raise FileNotFoundError(
            f"Prediction file not found:\n"
            f"{PREDICTION_FILE}"
        )

    print(
        "\nLoading existing Elastic Net predictions..."
    )

    pred = pd.read_csv(
        PREDICTION_FILE
    )

    required = [
        "Iteration",
        "Observed",
        "Predicted"
    ]

    missing = [
        c for c in required
        if c not in pred.columns
    ]

    if missing:

        raise ValueError(
            "Missing columns:\n"
            + "\n".join(missing)
        )

    print(
        f"Prediction records: "
        f"{len(pred)}"
    )

    print(
        f"Outer-CV iterations: "
        f"{pred['Iteration'].nunique()}"
    )

    # --------------------------------------------------------------
    # Recalculate metrics
    # --------------------------------------------------------------

    print(
        "\nRecalculating metrics..."
    )

    records = []

    for iteration, group in (
        pred.groupby(
            "Iteration",
            sort=True
        )
    ):

        records.append(
            calculate_fold_metrics(
                group
            )
        )

    metrics = pd.DataFrame(
        records
    )

    # --------------------------------------------------------------
    # Save fold-level metrics
    # --------------------------------------------------------------

    fold_file = (
        OUTPUT_DIR /
        "outer_cv_metrics_corrected.csv"
    )

    metrics.to_csv(
        fold_file,
        index=False
    )

    # --------------------------------------------------------------
    # Diagnose constant predictions
    # --------------------------------------------------------------

    constant_iterations = (
        metrics[
            metrics[
                "Predicted_Constant"
            ]
        ]
    )

    print(
        "\nConstant-prediction folds:"
    )

    print(
        f"  {len(constant_iterations)} / "
        f"{len(metrics)}"
    )

    if len(constant_iterations) > 0:

        print(
            "\nIterations with constant predictions:"
        )

        print(
            constant_iterations[
                [
                    "Iteration",
                    "N_Test",
                    "Predicted_SD",
                    "R2",
                    "RMSE",
                    "MAE"
                ]
            ]
            .to_string(
                index=False
            )
        )

    # --------------------------------------------------------------
    # Correlation availability
    # --------------------------------------------------------------

    spearman_valid = (
        metrics[
            "Spearman_rho"
        ]
        .notna()
        .sum()
    )

    pearson_valid = (
        metrics[
            "Pearson_r"
        ]
        .notna()
        .sum()
    )

    print(
        "\nCorrelation availability:"
    )

    print(
        f"  Spearman valid: "
        f"{spearman_valid} / "
        f"{len(metrics)}"
    )

    print(
        f"  Spearman undefined: "
        f"{len(metrics) - spearman_valid}"
    )

    print(
        f"  Pearson valid: "
        f"{pearson_valid} / "
        f"{len(metrics)}"
    )

    print(
        f"  Pearson undefined: "
        f"{len(metrics) - pearson_valid}"
    )

    # --------------------------------------------------------------
    # Overall summary
    # --------------------------------------------------------------

    summary_records = []

    for metric in [
        "RMSE",
        "MAE",
        "R2",
        "Spearman_rho",
        "Pearson_r"
    ]:

        stats = summarize_metric(
            metrics,
            metric
        )

        stats[
            "Metric"
        ] = metric

        summary_records.append(
            stats
        )

    summary = pd.DataFrame(
        summary_records
    )

    summary = summary[
        [
            "Metric",
            "N_valid",
            "N_invalid",
            "Mean",
            "Median",
            "SD",
            "Min",
            "Max"
        ]
    ]

    summary_file = (
        OUTPUT_DIR /
        "metric_summary_corrected.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    # --------------------------------------------------------------
    # Constant-input report
    # --------------------------------------------------------------

    diagnostic = metrics[
        [
            "Iteration",
            "N_Test",
            "Observed_SD",
            "Predicted_SD",
            "Observed_Constant",
            "Predicted_Constant",
            "Correlation_Defined",
            "RMSE",
            "MAE",
            "R2",
            "Spearman_rho",
            "Pearson_r"
        ]
    ]

    diagnostic_file = (
        OUTPUT_DIR /
        "constant_input_diagnostic.csv"
    )

    diagnostic.to_csv(
        diagnostic_file,
        index=False
    )

    # --------------------------------------------------------------
    # Write summary text
    # --------------------------------------------------------------

    lines = []

    lines.append(
        "=" * 70
    )

    lines.append(
        "STEP 3.2-QC SUMMARY"
    )

    lines.append(
        "=" * 70
    )

    lines.append("")

    lines.append(
        "Purpose:"
    )

    lines.append(
        "Correctly handle undefined Pearson/Spearman "
        "correlations caused by constant input."
    )

    lines.append("")

    lines.append(
        f"Outer-CV iterations: "
        f"{len(metrics)}"
    )

    lines.append(
        f"Total prediction records: "
        f"{len(pred)}"
    )

    lines.append("")

    lines.append(
        "Constant prediction folds:"
    )

    lines.append(
        f"{len(constant_iterations)} / "
        f"{len(metrics)}"
    )

    lines.append("")

    lines.append(
        "Correlation availability:"
    )

    lines.append(
        f"Spearman valid: "
        f"{spearman_valid} / "
        f"{len(metrics)}"
    )

    lines.append(
        f"Spearman undefined: "
        f"{len(metrics) - spearman_valid}"
    )

    lines.append(
        f"Pearson valid: "
        f"{pearson_valid} / "
        f"{len(metrics)}"
    )

    lines.append(
        f"Pearson undefined: "
        f"{len(metrics) - pearson_valid}"
    )

    lines.append("")

    lines.append(
        "Performance summary:"
    )

    lines.append(
        summary.to_string(
            index=False
        )
    )

    lines.append("")

    lines.append(
        "Interpretation:"
    )

    lines.append(
        "Undefined Pearson/Spearman correlations were retained "
        "as NaN and were excluded only from the corresponding "
        "correlation summary."
    )

    lines.append(
        "No outer-CV iteration was discarded because of "
        "ConstantInputWarning."
    )

    lines.append(
        "RMSE, MAE, and R2 were retained for every valid "
        "outer-CV iteration."
    )

    with open(
        OUTPUT_DIR /
        "step3_2_qc_summary.txt",
        "w"
    ) as f:

        f.write(
            "\n".join(lines)
        )

    # --------------------------------------------------------------
    # Console summary
    # --------------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "STEP 3.2-QC COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        "\nCorrected performance:"
    )

    for metric in [
        "RMSE",
        "MAE",
        "R2",
        "Spearman_rho",
        "Pearson_r"
    ]:

        row = summary[
            summary["Metric"] == metric
        ].iloc[0]

        print(
            f"  {metric}: "
            f"mean = {row['Mean']:.4f}; "
            f"median = {row['Median']:.4f}; "
            f"valid = {int(row['N_valid'])}"
        )

    print(
        "\nConstant prediction folds: "
        f"{len(constant_iterations)} / "
        f"{len(metrics)}"
    )

    print(
        "\nOutput:"
    )

    print(
        f"  {fold_file}"
    )

    print(
        f"  {summary_file}"
    )

    print(
        f"  {diagnostic_file}"
    )

    print(
        f"  {OUTPUT_DIR / 'step3_2_qc_summary.txt'}"
    )


if __name__ == "__main__":
    main()
