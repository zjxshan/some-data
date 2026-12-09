#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 3 - Pocket + Nearby (扩展口袋区域)
分析核心口袋及邻近残基的 ML 稳定性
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
OUTPUT_DIR = RESULTS_DIR / "step3_pocket_nearby"

ALIGNED_FASTA = RESULTS_DIR / "reference_anchored_core.fasta"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

# 核心口袋
CORE_POSITIONS = [11, 12, 13, 35, 108, 111, 112, 115, 116, 120, 172, 175]

# 扩展 ±3 生成邻近位点
NEARBY_POSITIONS = set()
for pos in CORE_POSITIONS:
    for offset in range(-3, 4):
        if offset != 0:
            neighbor = pos + offset
            if 1 <= neighbor <= 214 and neighbor not in CORE_POSITIONS:
                NEARBY_POSITIONS.add(neighbor)

POCKET_PLUS_NEARBY = sorted(CORE_POSITIONS + list(NEARBY_POSITIONS))

RANDOM_STATE = 42
N_BOOTSTRAP = 100
N_JOBS = -1

XGB_PARAMS = {
    'n_estimators': 200,
    'learning_rate': 0.01,
    'max_depth': 2,
    'subsample': 0.7,
    'colsample_bytree': 0.5,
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
# Amino acid properties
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


def encode_positions(seqs, positions):
    n_samples = len(seqs)
    n_pos = len(positions)
    X = np.full((n_samples, n_pos * 3), np.nan, dtype=float)
    for i, seq in enumerate(seqs):
        for j, pos in enumerate(positions):
            aa = seq[pos-1] if pos <= len(seq) else '-'
            props = AA_PROPERTIES.get(aa, {'hydrophobicity': 0.0, 'volume': 100.0, 'charge': 0.0})
            X[i, j*3] = props['hydrophobicity']
            X[i, j*3+1] = props['volume']
            X[i, j*3+2] = props['charge']
    return X


def aggregate_residue_importance(coef_array, n_positions):
    scores = np.zeros(n_positions)
    for i in range(n_positions):
        idx = i * 3
        vals = coef_array[idx:idx+3]
        scores[i] = np.nanmean(np.abs(vals))
    return scores


def aggregate_residue_shap(shap_array, n_positions):
    scores = np.zeros(n_positions)
    for i in range(n_positions):
        idx = i * 3
        vals = shap_array[idx:idx+3]
        scores[i] = np.nanmean(np.abs(vals))
    return scores


# ============================================================
# 1. Prepare data
# ============================================================

def prepare_data():
    print("="*70)
    print("STEP 3 - Pocket + Nearby")
    print(f"Core pocket: {len(CORE_POSITIONS)} residues")
    print(f"Nearby (±3): {len(NEARBY_POSITIONS)} residues")
    print(f"Total: {len(POCKET_PLUS_NEARBY)} residues")
    print("="*70)

    ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
    ref_ids = {'8AGQ', 'GST-36'}
    keep = [i for i, sid in enumerate(ids_all) if sid not in ref_ids]
    ids = [ids_all[i] for i in keep]
    seqs = [seqs_all[i] for i in keep]

    print(f"Loaded {len(ids)} sequences")

    X_raw = encode_positions(seqs, POCKET_PLUS_NEARBY)
    print(f"Raw feature matrix shape: {X_raw.shape}")

    # Fill missing with column medians
    col_medians = np.nanmedian(X_raw, axis=0)
    for i in range(X_raw.shape[1]):
        mask = np.isnan(X_raw[:, i])
        if mask.any():
            X_raw[mask, i] = col_medians[i]

    if np.any(np.isnan(X_raw)):
        print("Warning: Some NaN values remain, replacing with 0")
        X_raw = np.nan_to_num(X_raw, nan=0.0)

    y = load_energy(ids, ENERGY_FILE)
    print(f"Binding energy loaded, shape: {y.shape}")

    return X_raw, y, ids


# ============================================================
# 2. LOOCV
# ============================================================

def evaluate_loocv(X_raw, y):
    print("\n" + "="*70)
    print("LOOCV performance evaluation")
    print("="*70)

    loo = LeaveOneOut()
    y_pred_en, y_pred_xgb, y_true = [], [], []

    for train_idx, test_idx in loo.split(X_raw):
        X_train, X_test = X_raw[train_idx], X_raw[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        en = ElasticNetCV(l1_ratio=EN_L1_RATIOS, alphas=EN_ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
        en.fit(X_train_scaled, y_train)
        y_pred_en.append(en.predict(X_test_scaled)[0])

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
    print(perf_df.to_string(index=False))
    return perf_df


# ============================================================
# 3. Elastic Net stability
# ============================================================

def elastic_net_stability(X_raw, y, n_bootstrap=N_BOOTSTRAP):
    print("\n" + "="*70)
    print("Elastic Net stability selection")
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

        scaler = StandardScaler()
        X_boot_scaled = scaler.fit_transform(X_boot)

        model = ElasticNetCV(l1_ratio=EN_L1_RATIOS, alphas=EN_ALPHAS, cv=3, max_iter=10000, random_state=RANDOM_STATE)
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
        '8AGQ_Position': POCKET_PLUS_NEARBY,
        'Frequency': coef_freq,
        'Mean_Abs_Coeff': coef_avg_abs_nonzero,
        'EN_Score': en_score
    })
    en_df.sort_values('EN_Score', ascending=False, inplace=True)
    en_df.reset_index(drop=True, inplace=True)
    return en_df


# ============================================================
# 4. XGBoost stability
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

        top5_indices = np.argsort(residue_shap)[-5:]
        shap_freq[top5_indices] += 1
        shap_avg_score += residue_shap

        if (b+1) % 20 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} done")

    shap_freq /= n_bootstrap
    shap_avg_score /= n_bootstrap
    xgb_score = shap_freq * shap_avg_score

    xgb_df = pd.DataFrame({
        'Residue_Index': range(n_positions),
        '8AGQ_Position': POCKET_PLUS_NEARBY,
        'Frequency_in_Top5': shap_freq,
        'Mean_ABS_SHAP': shap_avg_score,
        'XGB_Score': xgb_score
    })
    xgb_df.sort_values('XGB_Score', ascending=False, inplace=True)
    xgb_df.reset_index(drop=True, inplace=True)
    return xgb_df


# ============================================================
# 5. Consensus
# ============================================================

def generate_consensus(en_df, xgb_df, threshold=STABILITY_THRESHOLD):
    # 合并
    merged = pd.merge(
        en_df[['Residue_Index', 'Frequency', 'EN_Score']],
        xgb_df[['Residue_Index', 'Frequency_in_Top5', 'XGB_Score']],
        on='Residue_Index'
    )
    merged['8AGQ_Position'] = merged['Residue_Index'].apply(lambda x: POCKET_PLUS_NEARBY[x])

    mask = (merged['Frequency'] >= threshold) & (merged['Frequency_in_Top5'] >= threshold)
    consensus = merged[mask].copy()
    consensus['Combined_Score'] = consensus['EN_Score'] + consensus['XGB_Score']
    consensus.sort_values('Combined_Score', ascending=False, inplace=True)
    consensus.reset_index(drop=True, inplace=True)

    # 标注核心 vs 邻近
    core_set = set(CORE_POSITIONS)
    def label_region(pos):
        return 'Core' if pos in core_set else 'Nearby'
    consensus['Region'] = consensus['8AGQ_Position'].apply(label_region)

    anchor_set = {12, 16, 108, 112, 115, 175}
    def label_anchor(pos):
        return 'Direct_Hit' if pos in anchor_set else 'Novel'
    consensus['Literature_Status'] = consensus['8AGQ_Position'].apply(label_anchor)

    return consensus


# ============================================================
# 6. Main
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_raw, y, ids = prepare_data()

    perf_df = evaluate_loocv(X_raw, y)
    perf_df.to_csv(OUTPUT_DIR / "step3_pocket_nearby_performance.csv", index=False)

    en_df = elastic_net_stability(X_raw, y)
    en_df.to_csv(OUTPUT_DIR / "step3_pocket_nearby_elastic_net.csv", index=False)

    xgb_df = xgboost_shap_stability(X_raw, y)
    xgb_df.to_csv(OUTPUT_DIR / "step3_pocket_nearby_xgboost.csv", index=False)

    consensus = generate_consensus(en_df, xgb_df)
    consensus.to_csv(OUTPUT_DIR / "step3_pocket_nearby_consensus.csv", index=False)

    print("\n" + "="*70)
    print("Pocket + Nearby ML COMPLETED")
    print("="*70)
    print(f"Consensus candidates: {len(consensus)}")
    if len(consensus) > 0:
        print(consensus[['8AGQ_Position', 'Combined_Score', 'Region', 'Literature_Status']].to_string(index=False))
    else:
        print("None")
    print(f"\nOutput: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
