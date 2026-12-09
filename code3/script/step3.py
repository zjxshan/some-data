#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
STEP 3 (Reference-Anchored) - Fixed Data Leakage
Multivariate interpretable ML with stability selection
============================================================

Purpose
-------
- Encode 214 positions into 642 continuous features
  (hydrophobicity, volume, charge).
- Fit Elastic Net (linear, sparse) and XGBoost (nonlinear)
  with repeated bootstrap stability selection.
- Aggregate feature importance back to residue level.
- Generate consensus hotspots.

Key Fixes
---------
1. NO full-data standardization before LOOCV or Bootstrap
2. LOOCV: scaler fit on training set ONLY within each fold
3. Elastic Net Bootstrap: scaler fit on bootstrap sample ONLY
4. XGBoost: raw features (no scaling needed)
5. Feature metadata preserved for proper residue aggregation

Input
-----
results/reference_anchored_core.fasta  (214 columns, 8AGQ numbering)
input/binding_energy.csv               (35 records)

Output
------
results/step3_reference/
    step3_model_performance.csv
    step3_elastic_net_top20.csv
    step3_xgboost_top20.csv
    step3_consensus_candidates.csv
    step3_full_importance.csv
    step3_summary.txt
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = RESULTS_DIR / "step3_reference"

ALIGNED_FASTA = RESULTS_DIR / "reference_anchored_core.fasta"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

RANDOM_STATE = 42
N_BOOTSTRAP = 100
N_JOBS = -1

XGB_PARAMS = {
    'n_estimators': 200,
    'learning_rate': 0.01,
    'max_depth': 2,
    'subsample': 0.7,
    'colsample_bytree': 0.3,
    'reg_alpha': 0.5,
    'reg_lambda': 1.0,
    'random_state': RANDOM_STATE,
    'verbosity': 0,
    'n_jobs': N_JOBS,
}

EN_ALPHAS = [0.001, 0.01, 0.1, 0.5, 1.0]
EN_L1_RATIOS = [0.3, 0.5, 0.7, 0.9, 0.99]
STABILITY_THRESHOLD = 0.80

# ============================================================
# Amino acid property dictionaries
# ============================================================

AA_PROPERTIES = {
    'A': {'hydrophobicity': 1.8, 'volume': 88.6, 'charge': 0},
    'C': {'hydrophobicity': 2.5, 'volume': 108.5, 'charge': 0},
    'D': {'hydrophobicity': -3.5, 'volume': 111.1, 'charge': -1},
    'E': {'hydrophobicity': -3.5, 'volume': 138.4, 'charge': -1},
    'F': {'hydrophobicity': 2.8, 'volume': 189.9, 'charge': 0},
    'G': {'hydrophobicity': -0.4, 'volume': 60.1, 'charge': 0},
    'H': {'hydrophobicity': -3.2, 'volume': 153.2, 'charge': 0},
    'I': {'hydrophobicity': 4.5, 'volume': 166.7, 'charge': 0},
    'K': {'hydrophobicity': -3.9, 'volume': 168.6, 'charge': 1},
    'L': {'hydrophobicity': 3.8, 'volume': 166.7, 'charge': 0},
    'M': {'hydrophobicity': 1.9, 'volume': 162.9, 'charge': 0},
    'N': {'hydrophobicity': -3.5, 'volume': 114.1, 'charge': 0},
    'P': {'hydrophobicity': -1.6, 'volume': 112.7, 'charge': 0},
    'Q': {'hydrophobicity': -3.5, 'volume': 143.8, 'charge': 0},
    'R': {'hydrophobicity': -4.5, 'volume': 173.4, 'charge': 1},
    'S': {'hydrophobicity': -0.8, 'volume': 89.0, 'charge': 0},
    'T': {'hydrophobicity': -0.7, 'volume': 116.1, 'charge': 0},
    'V': {'hydrophobicity': 4.2, 'volume': 140.0, 'charge': 0},
    'W': {'hydrophobicity': -0.9, 'volume': 227.8, 'charge': 0},
    'Y': {'hydrophobicity': -1.3, 'volume': 193.6, 'charge': 0},
    '-': {'hydrophobicity': np.nan, 'volume': np.nan, 'charge': np.nan},
}

PROP_NAMES = ['hydrophobicity', 'volume', 'charge']

# ============================================================
# Utilities
# ============================================================

def read_fasta(fasta_file):
    ids, seqs = [], []
    with open(fasta_file, 'r') as f:
        cur_id, cur_seq = None, []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append(''.join(cur_seq).upper())
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line.upper())
        if cur_id is not None:
            ids.append(cur_id)
            seqs.append(''.join(cur_seq))
    return ids, seqs


def load_energy(ids, energy_file):
    df = pd.read_csv(energy_file)
    df['GST_ID'] = df['GST_ID'].astype(str).str.strip()
    df['Binding_Energy'] = pd.to_numeric(df['Binding_Energy'], errors='coerce')
    df = df.dropna(subset=['GST_ID', 'Binding_Energy'])
    if df['GST_ID'].duplicated().any():
        raise ValueError("Duplicated GST_ID")
    ref_ids = {'8AGQ', 'GST-36'}
    df = df[~df['GST_ID'].isin(ref_ids)]
    missing = set(ids) - set(df['GST_ID'])
    if missing:
        raise ValueError(f"Missing binding energy for: {sorted(missing)}")
    df = df.set_index('GST_ID').loc[ids].reset_index()
    return df['Binding_Energy'].values.astype(float)


def encode_sequences(seqs, positions):
    """Raw encoding, NO scaling."""
    n_samples = len(seqs)
    n_pos = len(positions)
    X = np.full((n_samples, n_pos * 3), np.nan, dtype=float)
    for i, seq in enumerate(seqs):
        for j, pos in enumerate(positions):
            aa = seq[pos] if pos < len(seq) else '-'
            props = AA_PROPERTIES.get(aa, {'hydrophobicity': np.nan, 'volume': np.nan, 'charge': np.nan})
            X[i, j*3] = props['hydrophobicity']
            X[i, j*3+1] = props['volume']
            X[i, j*3+2] = props['charge']
    return X


def aggregate_residue_importance(coef_array, n_positions):
    """Aggregate 3 properties per residue using mean absolute value."""
    scores = np.zeros(n_positions)
    for i in range(n_positions):
        idx = i * 3
        vals = coef_array[idx:idx+3]
        scores[i] = np.nanmean(np.abs(vals))
    return scores


def aggregate_residue_shap(shap_array, n_positions):
    """Aggregate SHAP values per residue using mean absolute value."""
    scores = np.zeros(n_positions)
    for i in range(n_positions):
        idx = i * 3
        vals = shap_array[idx:idx+3]
        scores[i] = np.nanmean(np.abs(vals))
    return scores


# ============================================================
# 1. Prepare data (NO scaling at this stage)
# ============================================================

def prepare_data():
    print("="*70)
    print("STEP 3 (Reference-Anchored): Preparing data")
    print("="*70)

    ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
    ref_ids = {'8AGQ', 'GST-36'}
    keep = [i for i, sid in enumerate(ids_all) if sid not in ref_ids]
    ids = [ids_all[i] for i in keep]
    seqs = [seqs_all[i] for i in keep]

    if len(ids) != 35:
        print(f"WARNING: Expected 35 sequences, found {len(ids)}")
    print(f"Loaded {len(ids)} sequences from {ALIGNED_FASTA}")

    alignment_len = len(seqs[0])
    variable_positions = list(range(alignment_len))
    print(f"Using all {len(variable_positions)} positions (8AGQ numbering 1-{alignment_len})")

    # Raw encoding (NO scaling)
    X_raw = encode_sequences(seqs, variable_positions)
    print(f"Raw feature matrix shape: {X_raw.shape}")

    # Fill missing values with column medians
    col_medians = np.nanmedian(X_raw, axis=0)
    for i in range(X_raw.shape[1]):
        mask = np.isnan(X_raw[:, i])
        if mask.any():
            X_raw[mask, i] = col_medians[i]
    print("Missing values filled with column medians.")

    y = load_energy(ids, ENERGY_FILE)
    print(f"Binding energy loaded, shape: {y.shape}")

    return X_raw, y, variable_positions, ids


# ============================================================
# 2. LOOCV (scaler fit on training set ONLY)
# ============================================================

def evaluate_loocv(X_raw, y):
    print("\n" + "="*70)
    print("LOOCV performance evaluation (NO data leakage)")
    print("="*70)

    loo = LeaveOneOut()
    y_pred_en = []
    y_pred_xgb = []
    y_true = []

    for train_idx, test_idx in loo.split(X_raw):
        X_train, X_test = X_raw[train_idx], X_raw[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit scaler ONLY on training data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Elastic Net
        en = ElasticNetCV(l1_ratio=EN_L1_RATIOS, alphas=EN_ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_train_scaled, y_train)
        y_pred_en.append(en.predict(X_test_scaled)[0])

        # XGBoost (no scaling needed)
        xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
        xgb_model.fit(X_train, y_train)
        y_pred_xgb.append(xgb_model.predict(X_test)[0])

        y_true.append(y_test[0])

    y_true = np.array(y_true)
    y_pred_en = np.array(y_pred_en)
    y_pred_xgb = np.array(y_pred_xgb)

    r2_en = r2_score(y_true, y_pred_en)
    rmse_en = np.sqrt(mean_squared_error(y_true, y_pred_en))
    r2_xgb = r2_score(y_true, y_pred_xgb)
    rmse_xgb = np.sqrt(mean_squared_error(y_true, y_pred_xgb))

    baseline = np.full_like(y_true, np.mean(y_true))
    r2_baseline = r2_score(y_true, baseline)

    perf_df = pd.DataFrame({
        'Model': ['ElasticNet', 'XGBoost', 'Baseline'],
        'R2': [r2_en, r2_xgb, r2_baseline],
        'RMSE': [rmse_en, rmse_xgb, np.sqrt(mean_squared_error(y_true, baseline))]
    })
    print("LOOCV results:")
    print(perf_df.to_string(index=False))
    return perf_df


# ============================================================
# 3. Elastic Net Bootstrap Stability (scaler per bootstrap)
# ============================================================

def elastic_net_stability(X_raw, y, n_bootstrap=N_BOOTSTRAP):
    print("\n" + "="*70)
    print("Elastic Net stability selection (scaler per bootstrap)")
    print("="*70)

    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X_raw.shape
    n_positions = n_features // 3

    coef_freq = np.zeros(n_positions)
    coef_avg_abs = np.zeros(n_positions)

    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X_raw[idx, :]
        y_boot = y[idx]

        # Fit scaler ONLY on bootstrap sample
        scaler = StandardScaler()
        X_boot_scaled = scaler.fit_transform(X_boot)

        model = ElasticNetCV(
            l1_ratio=EN_L1_RATIOS,
            alphas=EN_ALPHAS,
            cv=3,
            max_iter=10000,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )
        model.fit(X_boot_scaled, y_boot)

        coef = model.coef_
        residue_coef = aggregate_residue_importance(coef, n_positions)
        non_zero = residue_coef > 1e-6
        coef_freq[non_zero] += 1
        for i in range(n_positions):
            if non_zero[i]:
                coef_avg_abs[i] += residue_coef[i]

        if (b+1) % 20 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} done")

    coef_freq /= n_bootstrap
    coef_avg_abs /= n_bootstrap
    coef_avg_abs_nonzero = np.divide(coef_avg_abs, coef_freq, out=np.zeros_like(coef_avg_abs), where=coef_freq>0)
    en_score = coef_freq * coef_avg_abs_nonzero

    en_df = pd.DataFrame({
        'Residue_Index': range(n_positions),
        'Frequency': coef_freq,
        'Mean_Abs_Coeff': coef_avg_abs_nonzero,
        'EN_Score': en_score
    })
    en_df.sort_values('EN_Score', ascending=False, inplace=True)
    en_df.reset_index(drop=True, inplace=True)
    return en_df


# ============================================================
# 4. XGBoost Bootstrap Stability (no scaling needed)
# ============================================================

def xgboost_shap_stability(X_raw, y, n_bootstrap=N_BOOTSTRAP):
    print("\n" + "="*70)
    print("XGBoost + SHAP stability selection")
    print("="*70)

    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X_raw.shape
    n_positions = n_features // 3

    shap_freq = np.zeros(n_positions)
    shap_avg_score = np.zeros(n_positions)

    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X_raw[idx, :]
        y_boot = y[idx]

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_boot, y_boot)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_boot)

        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        residue_shap = aggregate_residue_shap(mean_abs_shap, n_positions)

        top20_indices = np.argsort(residue_shap)[-20:]
        shap_freq[top20_indices] += 1
        shap_avg_score += residue_shap

        if (b+1) % 20 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} done")

    shap_freq /= n_bootstrap
    shap_avg_score /= n_bootstrap
    xgb_score = shap_freq * shap_avg_score

    xgb_df = pd.DataFrame({
        'Residue_Index': range(n_positions),
        'Frequency_in_Top20': shap_freq,
        'Mean_ABS_SHAP': shap_avg_score,
        'XGB_Score': xgb_score
    })
    xgb_df.sort_values('XGB_Score', ascending=False, inplace=True)
    xgb_df.reset_index(drop=True, inplace=True)
    return xgb_df


# ============================================================
# 5. Consensus ranking (stable across models)
# ============================================================

def generate_consensus(en_df, xgb_df, variable_positions, threshold=STABILITY_THRESHOLD):
    merged = pd.merge(
        en_df[['Residue_Index', 'Frequency', 'EN_Score']],
        xgb_df[['Residue_Index', 'Frequency_in_Top20', 'XGB_Score']],
        on='Residue_Index', how='inner'
    )

    mask = (merged['Frequency'] >= threshold) & (merged['Frequency_in_Top20'] >= threshold)
    consensus = merged[mask].copy()
    consensus['Combined_Score'] = consensus['EN_Score'] + consensus['XGB_Score']
    consensus.sort_values('Combined_Score', ascending=False, inplace=True)
    consensus.reset_index(drop=True, inplace=True)

    consensus['8AGQ_Position'] = consensus['Residue_Index'].apply(lambda x: variable_positions[x] + 1)

    anchor_set = {12, 16, 108, 112, 115, 175}
    def label_anchor(pos):
        if pos in anchor_set:
            return 'Direct_Hit'
        elif any(abs(pos - a) <= 3 for a in anchor_set):
            return 'Nearby'
        return 'Novel'
    consensus['Literature_Status'] = consensus['8AGQ_Position'].apply(label_anchor)

    return consensus


# ============================================================
# 6. Main
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare data (NO scaling)
    X_raw, y, variable_positions, ids = prepare_data()

    # Save raw data
    np.save(OUTPUT_DIR / "X_raw.npy", X_raw)
    np.save(OUTPUT_DIR / "y.npy", y)

    # LOOCV (scaler per fold)
    perf_df = evaluate_loocv(X_raw, y)
    perf_df.to_csv(OUTPUT_DIR / "step3_model_performance.csv", index=False)

    # Elastic Net stability (scaler per bootstrap)
    en_df = elastic_net_stability(X_raw, y)
    en_top20 = en_df.head(20).copy()
    en_top20['8AGQ_Position'] = en_top20['Residue_Index'].apply(lambda x: variable_positions[x] + 1)
    en_top20.to_csv(OUTPUT_DIR / "step3_elastic_net_top20.csv", index=False)

    # XGBoost stability (no scaling needed)
    xgb_df = xgboost_shap_stability(X_raw, y)
    xgb_top20 = xgb_df.head(20).copy()
    xgb_top20['8AGQ_Position'] = xgb_top20['Residue_Index'].apply(lambda x: variable_positions[x] + 1)
    xgb_top20.to_csv(OUTPUT_DIR / "step3_xgboost_top20.csv", index=False)

    # Consensus
    consensus = generate_consensus(en_df, xgb_df, variable_positions)
    consensus.to_csv(OUTPUT_DIR / "step3_consensus_candidates.csv", index=False)

    # Full importance
    full_merge = pd.merge(en_df, xgb_df, on='Residue_Index', how='outer')
    full_merge['8AGQ_Position'] = full_merge['Residue_Index'].apply(
        lambda x: variable_positions[x] + 1 if pd.notna(x) else np.nan
    )
    anchor_set = {12, 16, 108, 112, 115, 175}
    def label_anchor_full(pos):
        if pd.isna(pos):
            return 'NA'
        if pos in anchor_set:
            return 'Direct_Hit'
        elif any(abs(pos - a) <= 3 for a in anchor_set):
            return 'Nearby'
        return 'Novel'
    full_merge['Literature_Status'] = full_merge['8AGQ_Position'].apply(label_anchor_full)
    full_merge.sort_values('EN_Score', ascending=False, inplace=True)
    full_merge.to_csv(OUTPUT_DIR / "step3_full_importance.csv", index=False)

    # Summary
    summary_lines = []
    summary_lines.append("="*70)
    summary_lines.append("STEP 3 (Reference-Anchored) SUMMARY")
    summary_lines.append("="*70)
    summary_lines.append("")
    summary_lines.append(f"Number of sequences: {len(ids)}")
    summary_lines.append(f"Number of positions: {len(variable_positions)} (8AGQ numbering 1-{len(variable_positions)})")
    summary_lines.append(f"Number of features: {X_raw.shape[1]}")
    summary_lines.append("")
    summary_lines.append("LOOCV Performance (NO data leakage):")
    summary_lines.append(perf_df.to_string(index=False))
    summary_lines.append("")
    summary_lines.append(f"Stability threshold: {STABILITY_THRESHOLD}")
    summary_lines.append(f"Consensus candidates: {len(consensus)}")
    summary_lines.append("")
    if len(consensus) > 0:
        summary_lines.append("Top 5 consensus candidates:")
        for _, row in consensus.head(5).iterrows():
            summary_lines.append(f"  Pos {int(row['8AGQ_Position'])}: score={row['Combined_Score']:.4f}, {row['Literature_Status']}")
    else:
        summary_lines.append("No consensus candidates passed stability threshold.")
    summary_lines.append("")
    summary_lines.append("Literature anchors: 12, 16, 108, 112, 115, 175")
    summary_lines.append("Output: " + str(OUTPUT_DIR))

    with open(OUTPUT_DIR / "step3_summary.txt", 'w') as f:
        f.write('\n'.join(summary_lines))

    print("\n" + "="*70)
    print("STEP 3 (Reference-Anchored) COMPLETED")
    print("="*70)
    print(f"Consensus candidates: {len(consensus)}")
    if len(consensus) > 0:
        print("\nTop 5:")
        print(consensus[['8AGQ_Position', 'Combined_Score', 'Literature_Status']].head(5).to_string(index=False))
    else:
        print("None")
    print(f"\nOutput directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
