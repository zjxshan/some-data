#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
STEP 3 (Reduced Feature Version)
Multivariate interpretable ML with stability selection
============================================================

Purpose
-------
- Encode 204 variable positions into 612 continuous features
  (hydrophobicity, volume, charge).
- Select Top K features by Pearson correlation with binding energy.
- Fit Elastic Net and XGBoost with bootstrap stability selection.
- Aggregate importance back to residue level.
- Generate consensus hotspots.
- Validate against PtGSTF8 literature sites.

This version reduces feature space to K strongest univariate signals
to mitigate overfitting and improve model performance.

Input
-----
results/gst_aligned.fasta          (35 sequences only)
input/binding_energy.csv           (35 records)

Output
------
results/step3_reduced/
    step3_model_performance.csv
    step3_elastic_net_top20.csv
    step3_xgboost_top20.csv
    step3_consensus_candidates.csv
    step3_full_importance.csv
    step3_summary.txt
    selected_features.csv          (list of selected feature indices and their correlations)
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]   # code/
RESULTS_DIR = BASE_DIR / "results"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = RESULTS_DIR / "step3_reduced"

ALIGNED_FASTA = RESULTS_DIR / "gst_aligned.fasta"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

RANDOM_STATE = 42
N_BOOTSTRAP = 100          # Number of bootstrap iterations
N_JOBS = -1                # use all cores

# Number of top features to retain (based on univariate correlation)
TOP_K_FEATURES = 50

# XGBoost parameters (low complexity, strong regularization)
XGB_PARAMS = {
    'n_estimators': 200,
    'learning_rate': 0.01,
    'max_depth': 2,
    'subsample': 0.7,
    'colsample_bytree': 0.5,   # increased because we have fewer features
    'reg_alpha': 0.5,
    'reg_lambda': 1.0,
    'random_state': RANDOM_STATE,
    'verbosity': 0,
    'n_jobs': N_JOBS,
}

# Elastic Net hyperparameter grid
EN_ALPHAS = [0.001, 0.01, 0.1, 0.5, 1.0]
EN_L1_RATIOS = [0.3, 0.5, 0.7, 0.9, 0.99]

# Threshold for stability selection
STABILITY_THRESHOLD = 0.80

# ============================================================
# Amino acid property dictionaries
# ============================================================

AA_PROPERTIES = {
    'A': {'hydrophobicity': 1.8, 'volume': 88.6, 'charge': 0, 'polarity': 8.1, 'aromatic': 0, 'hbond_donor': 0},
    'C': {'hydrophobicity': 2.5, 'volume': 108.5, 'charge': 0, 'polarity': 5.5, 'aromatic': 0, 'hbond_donor': 1},
    'D': {'hydrophobicity': -3.5, 'volume': 111.1, 'charge': -1, 'polarity': 13.0, 'aromatic': 0, 'hbond_donor': 0},
    'E': {'hydrophobicity': -3.5, 'volume': 138.4, 'charge': -1, 'polarity': 12.3, 'aromatic': 0, 'hbond_donor': 0},
    'F': {'hydrophobicity': 2.8, 'volume': 189.9, 'charge': 0, 'polarity': 5.2, 'aromatic': 1, 'hbond_donor': 0},
    'G': {'hydrophobicity': -0.4, 'volume': 60.1, 'charge': 0, 'polarity': 9.0, 'aromatic': 0, 'hbond_donor': 0},
    'H': {'hydrophobicity': -3.2, 'volume': 153.2, 'charge': 0, 'polarity': 10.4, 'aromatic': 1, 'hbond_donor': 1},
    'I': {'hydrophobicity': 4.5, 'volume': 166.7, 'charge': 0, 'polarity': 5.2, 'aromatic': 0, 'hbond_donor': 0},
    'K': {'hydrophobicity': -3.9, 'volume': 168.6, 'charge': 1, 'polarity': 11.3, 'aromatic': 0, 'hbond_donor': 1},
    'L': {'hydrophobicity': 3.8, 'volume': 166.7, 'charge': 0, 'polarity': 4.9, 'aromatic': 0, 'hbond_donor': 0},
    'M': {'hydrophobicity': 1.9, 'volume': 162.9, 'charge': 0, 'polarity': 5.7, 'aromatic': 0, 'hbond_donor': 0},
    'N': {'hydrophobicity': -3.5, 'volume': 114.1, 'charge': 0, 'polarity': 11.6, 'aromatic': 0, 'hbond_donor': 1},
    'P': {'hydrophobicity': -1.6, 'volume': 112.7, 'charge': 0, 'polarity': 8.0, 'aromatic': 0, 'hbond_donor': 0},
    'Q': {'hydrophobicity': -3.5, 'volume': 143.8, 'charge': 0, 'polarity': 10.5, 'aromatic': 0, 'hbond_donor': 1},
    'R': {'hydrophobicity': -4.5, 'volume': 173.4, 'charge': 1, 'polarity': 10.5, 'aromatic': 0, 'hbond_donor': 1},
    'S': {'hydrophobicity': -0.8, 'volume': 89.0, 'charge': 0, 'polarity': 9.2, 'aromatic': 0, 'hbond_donor': 1},
    'T': {'hydrophobicity': -0.7, 'volume': 116.1, 'charge': 0, 'polarity': 8.6, 'aromatic': 0, 'hbond_donor': 1},
    'V': {'hydrophobicity': 4.2, 'volume': 140.0, 'charge': 0, 'polarity': 5.9, 'aromatic': 0, 'hbond_donor': 0},
    'W': {'hydrophobicity': -0.9, 'volume': 227.8, 'charge': 0, 'polarity': 5.4, 'aromatic': 1, 'hbond_donor': 1},
    'Y': {'hydrophobicity': -1.3, 'volume': 193.6, 'charge': 0, 'polarity': 6.2, 'aromatic': 1, 'hbond_donor': 1},
    '-': {'hydrophobicity': np.nan, 'volume': np.nan, 'charge': np.nan, 'polarity': np.nan, 'aromatic': np.nan, 'hbond_donor': np.nan},
}
PROPERTY_NAMES = ['hydrophobicity', 'volume', 'charge','polarity','aromatic','hbond_donor']

# ============================================================
# Utilities
# ============================================================

def read_fasta(fasta_file):
    """Read FASTA into list of (id, sequence) without gaps."""
    ids = []
    seqs = []
    with open(fasta_file, 'r') as f:
        cur_id = None
        cur_seq = []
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
    """Load binding energy, reorder to match ids."""
    df = pd.read_csv(energy_file)
    df['GST_ID'] = df['GST_ID'].astype(str).str.strip()
    df['Binding_Energy'] = pd.to_numeric(df['Binding_Energy'], errors='coerce')
    df = df.dropna(subset=['GST_ID', 'Binding_Energy'])
    if df['GST_ID'].duplicated().any():
        raise ValueError("Duplicated GST_ID in binding_energy.csv")
    missing = set(ids) - set(df['GST_ID'])
    if missing:
        raise ValueError(f"Missing binding energy for: {sorted(missing)}")
    df = df.set_index('GST_ID').loc[ids].reset_index()
    return df['Binding_Energy'].values.astype(float)

def encode_sequences(seqs, positions):
    """
    Encode sequences into feature matrix.
    seqs: list of strings (with gaps)
    positions: list of MSA column indices (0-based) to use.
    Returns X (n_samples, n_positions * 3).
    """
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

def aggregate_residue_importance(coef_array, n_positions, agg_func='mean_abs'):
    scores = np.zeros(n_positions)
    for i in range(n_positions):
        idx = i * 3
        vals = coef_array[idx:idx+3]
        if agg_func == 'mean_abs':
            scores[i] = np.nanmean(np.abs(vals))
        elif agg_func == 'sum_abs':
            scores[i] = np.nansum(np.abs(vals))
        else:
            scores[i] = np.nanmean(vals)
    return scores

def select_top_features(X, y, k=TOP_K_FEATURES):
    """
    Select top k features based on absolute Pearson correlation with y.
    Returns selected feature indices (list) and correlation dataframe.
    """
    n_features = X.shape[1]
    corr_list = []
    for i in range(n_features):
        x = X[:, i]
        if np.std(x) == 0:
            corr_list.append((i, 0.0))
        else:
            r, _ = pearsonr(x, y)
            corr_list.append((i, r))
    # Sort by absolute correlation descending
    corr_list.sort(key=lambda x: abs(x[1]), reverse=True)
    selected_indices = [idx for idx, _ in corr_list[:k]]
    # Save correlation info for all features
    corr_df = pd.DataFrame(corr_list, columns=['Feature_Index', 'Correlation'])
    corr_df['Abs_Correlation'] = corr_df['Correlation'].abs()
    corr_df.sort_values('Abs_Correlation', ascending=False, inplace=True)
    corr_df.reset_index(drop=True, inplace=True)
    return selected_indices, corr_df

# ============================================================
# Model evaluation (LOOCV) using reduced features
# ============================================================

def evaluate_loocv_reduced(X, y):
    print("\n" + "="*70)
    print("LOOCV performance evaluation (reduced features)")
    print("="*70)

    loo = LeaveOneOut()
    y_pred_en = []
    y_pred_xgb = []
    y_true = []

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Elastic Net
        en = ElasticNetCV(l1_ratio=EN_L1_RATIOS, alphas=EN_ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_train_scaled, y_train)
        y_pred_en.append(en.predict(X_test_scaled)[0])

        # XGBoost
        xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
        xgb_model.fit(X_train_scaled, y_train)
        y_pred_xgb.append(xgb_model.predict(X_test_scaled)[0])

        y_true.append(y_test[0])

    y_true = np.array(y_true)
    y_pred_en = np.array(y_pred_en)
    y_pred_xgb = np.array(y_pred_xgb)

    r2_en = r2_score(y_true, y_pred_en)
    rmse_en = np.sqrt(mean_squared_error(y_true, y_pred_en))
    r2_xgb = r2_score(y_true, y_pred_xgb)
    rmse_xgb = np.sqrt(mean_squared_error(y_true, y_pred_xgb))

    # Baseline
    y_pred_baseline = np.full_like(y_true, np.mean(y_true))
    r2_baseline = r2_score(y_true, y_pred_baseline)

    result = {
        'Model': ['ElasticNet', 'XGBoost', 'Baseline'],
        'R2': [r2_en, r2_xgb, r2_baseline],
        'RMSE': [rmse_en, rmse_xgb, np.sqrt(mean_squared_error(y_true, y_pred_baseline))]
    }
    perf_df = pd.DataFrame(result)
    print("LOOCV results:")
    print(perf_df.to_string(index=False))
    return perf_df

# ============================================================
# Stability selection functions (identical to original, but using X_reduced)
# ============================================================

def elastic_net_stability(X, y, n_bootstrap=N_BOOTSTRAP):
    print("\n" + "="*70)
    print("Elastic Net stability selection (reduced features)")
    print("="*70)

    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X.shape
    n_positions = n_features // 3

    coef_freq = np.zeros(n_positions)
    coef_avg_abs = np.zeros(n_positions)
    coef_sign_stability = np.zeros(n_positions)

    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[idx, :]
        y_boot = y[idx]

        model = ElasticNetCV(
            l1_ratio=EN_L1_RATIOS,
            alphas=EN_ALPHAS,
            cv=3,
            max_iter=10000,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )
        model.fit(X_boot, y_boot)
        coef = model.coef_
        residue_coef = aggregate_residue_importance(coef, n_positions, agg_func='mean_abs')
        residue_signed = aggregate_residue_importance(coef, n_positions, agg_func='sum_abs')
        non_zero = residue_coef > 1e-6
        coef_freq[non_zero] += 1
        for i in range(n_positions):
            if non_zero[i]:
                coef_avg_abs[i] += residue_coef[i]
            if residue_signed[i] > 0:
                coef_sign_stability[i] += 1
            elif residue_signed[i] < 0:
                coef_sign_stability[i] -= 1

        if (b+1) % 20 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} done")

    coef_freq /= n_bootstrap
    coef_avg_abs /= n_bootstrap
    coef_avg_abs_nonzero = np.divide(coef_avg_abs, coef_freq, out=np.zeros_like(coef_avg_abs), where=coef_freq>0)
    sign_stability = np.divide(coef_sign_stability, n_bootstrap, out=np.zeros_like(coef_sign_stability), where=coef_freq>0)
    en_score = coef_freq * coef_avg_abs_nonzero

    en_df = pd.DataFrame({
        'Residue_Index': range(n_positions),
        'Frequency': coef_freq,
        'Mean_Abs_Coeff': coef_avg_abs_nonzero,
        'Sign_Stability': sign_stability,
        'EN_Score': en_score
    })
    en_df.sort_values('EN_Score', ascending=False, inplace=True)
    en_df.reset_index(drop=True, inplace=True)
    return en_df

def xgboost_shap_stability(X, y, n_bootstrap=N_BOOTSTRAP):
    print("\n" + "="*70)
    print("XGBoost + SHAP stability selection (reduced features)")
    print("="*70)

    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X.shape
    n_positions = n_features // 3

    shap_freq = np.zeros(n_positions)
    shap_avg_score = np.zeros(n_positions)

    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[idx, :]
        y_boot = y[idx]

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_boot, y_boot)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_boot)
        mean_abs_shap_per_residue = aggregate_residue_importance(
            np.mean(np.abs(shap_values), axis=0), n_positions, agg_func='mean_abs'
        )
        # Determine top-20 residues
        top20_indices = np.argsort(mean_abs_shap_per_residue)[-20:]
        shap_freq[top20_indices] += 1
        shap_avg_score += mean_abs_shap_per_residue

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

def generate_consensus(en_df, xgb_df, variable_positions, threshold=STABILITY_THRESHOLD):
    merged = pd.merge(en_df[['Residue_Index', 'Frequency', 'EN_Score']],
                      xgb_df[['Residue_Index', 'Frequency_in_Top20', 'XGB_Score']],
                      on='Residue_Index', how='inner')
    mask = (merged['Frequency'] >= threshold) & (merged['Frequency_in_Top20'] >= threshold)
    consensus = merged[mask].copy()
    consensus['Combined_Score'] = consensus['EN_Score'] + consensus['XGB_Score']
    consensus.sort_values('Combined_Score', ascending=False, inplace=True)
    consensus.reset_index(drop=True, inplace=True)
    consensus['MSA_Position'] = consensus['Residue_Index'].apply(lambda x: variable_positions[x] + 1)

    # Literature anchors
    anchor_set = {37, 41, 143, 147, 150, 218}
    def label_anchor(pos):
        if pos in anchor_set:
            return 'Direct_Hit'
        elif any(abs(pos - a) <= 3 for a in anchor_set):
            return 'Nearby'
        else:
            return 'Novel'
    consensus['Literature_Status'] = consensus['MSA_Position'].apply(label_anchor)
    return consensus

# ============================================================
# Main execution
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("STEP 3 (Reduced Feature Version)")
    print("="*70)

    # 1. Load and encode
    ids, seqs = read_fasta(ALIGNED_FASTA)
    if len(ids) != 35:
        print(f"WARNING: Expected 35 sequences, found {len(ids)}.")
    print(f"Loaded {len(ids)} sequences from {ALIGNED_FASTA}")

    alignment_len = len(seqs[0])
    variable_positions = []
    for pos in range(alignment_len):
        col = [seq[pos] for seq in seqs]
        unique = set([aa for aa in col if aa != '-'])
        if len(unique) >= 2:
            variable_positions.append(pos)
    print(f"Variable positions: {len(variable_positions)}")

    X_raw = encode_sequences(seqs, variable_positions)
    print(f"Raw feature matrix shape: {X_raw.shape}")

    # Fill missing with medians
    col_medians = np.nanmedian(X_raw, axis=0)
    for i in range(X_raw.shape[1]):
        mask = np.isnan(X_raw[:, i])
        if mask.any():
            X_raw[mask, i] = col_medians[i]
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    y = load_energy(ids, ENERGY_FILE)
    print(f"Binding energy loaded, shape: {y.shape}")

    # Save original X,y for possible later use
    np.save(OUTPUT_DIR / "X_full.npy", X)
    np.save(OUTPUT_DIR / "y.npy", y)
    np.save(OUTPUT_DIR / "variable_positions.npy", np.array(variable_positions))

    # 2. Feature selection
    print(f"\nSelecting top {TOP_K_FEATURES} features based on univariate correlation...")
    selected_indices, corr_df = select_top_features(X, y, k=TOP_K_FEATURES)
    X_reduced = X[:, selected_indices]
    print(f"Reduced feature matrix shape: {X_reduced.shape}")

    # Save selected feature info
    corr_df.to_csv(OUTPUT_DIR / "selected_features.csv", index=False)
    # Also save the mapping from reduced feature index to original feature index
    np.save(OUTPUT_DIR / "selected_feature_indices.npy", np.array(selected_indices))

    # 3. LOOCV evaluation
    perf_df = evaluate_loocv_reduced(X_reduced, y)
    perf_df.to_csv(OUTPUT_DIR / "step3_model_performance.csv", index=False)

    # 4. Elastic Net stability
    en_df = elastic_net_stability(X_reduced, y)
    en_top20 = en_df.head(20).copy()
    en_top20['MSA_Position'] = en_top20['Residue_Index'].apply(lambda x: variable_positions[x] + 1)
    en_top20.to_csv(OUTPUT_DIR / "step3_elastic_net_top20.csv", index=False)

    # 5. XGBoost stability
    xgb_df = xgboost_shap_stability(X_reduced, y)
    xgb_top20 = xgb_df.head(20).copy()
    xgb_top20['MSA_Position'] = xgb_top20['Residue_Index'].apply(lambda x: variable_positions[x] + 1)
    xgb_top20.to_csv(OUTPUT_DIR / "step3_xgboost_top20.csv", index=False)

    # 6. Consensus
    consensus = generate_consensus(en_df, xgb_df, variable_positions)
    consensus.to_csv(OUTPUT_DIR / "step3_consensus_candidates.csv", index=False)

    # 7. Full importance merge
    full_merge = pd.merge(en_df, xgb_df, on='Residue_Index', how='outer')
    full_merge['MSA_Position'] = full_merge['Residue_Index'].apply(
        lambda x: variable_positions[x] + 1 if pd.notna(x) else np.nan
    )
    anchor_set = {37, 41, 143, 147, 150, 218}
    def label_anchor_full(pos):
        if pd.isna(pos):
            return 'NA'
        if pos in anchor_set:
            return 'Direct_Hit'
        elif any(abs(pos - a) <= 3 for a in anchor_set):
            return 'Nearby'
        else:
            return 'Novel'
    full_merge['Literature_Status'] = full_merge['MSA_Position'].apply(label_anchor_full)
    full_merge.sort_values('EN_Score', ascending=False, inplace=True)
    full_merge.to_csv(OUTPUT_DIR / "step3_full_importance.csv", index=False)

    # 8. Summary
    summary_lines = []
    summary_lines.append("="*70)
    summary_lines.append("STEP 3 (Reduced) SUMMARY")
    summary_lines.append("="*70)
    summary_lines.append(f"Number of sequences: {len(ids)}")
    summary_lines.append(f"Variable positions: {len(variable_positions)}")
    summary_lines.append(f"Original features: {X.shape[1]}")
    summary_lines.append(f"Selected top K features: {TOP_K_FEATURES}")
    summary_lines.append("")
    summary_lines.append("LOOCV Performance:")
    summary_lines.append(perf_df.to_string(index=False))
    summary_lines.append("")
    summary_lines.append(f"Consensus candidates (freq ≥ {STABILITY_THRESHOLD}): {len(consensus)}")
    if len(consensus) > 0:
        summary_lines.append("Top 5 candidates:")
        top5 = consensus[['MSA_Position', 'Combined_Score', 'Literature_Status']].head(5)
        for _, row in top5.iterrows():
            summary_lines.append(f"  Pos {int(row['MSA_Position'])}: score={row['Combined_Score']:.4f}, {row['Literature_Status']}")
    else:
        summary_lines.append("No consensus candidates.")
    summary_lines.append("")
    summary_lines.append("Literature anchors (PtGSTF8): 37, 41, 143, 147, 150, 218")
    summary_lines.append(f"Output directory: {OUTPUT_DIR}")

    with open(OUTPUT_DIR / "step3_summary.txt", 'w') as f:
        f.write('\n'.join(summary_lines))

    print("\n" + "="*70)
    print("STEP 3 (Reduced) COMPLETED")
    print("="*70)
    print(f"Consensus candidates: {len(consensus)}")
    if len(consensus) > 0:
        print("Top 5:")
        print(consensus[['MSA_Position', 'Combined_Score', 'Literature_Status']].head(5).to_string(index=False))
    else:
        print("None")
    print(f"\nOutput directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
