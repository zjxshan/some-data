#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
======================================================================
STEP 3 - Pocket-Only XGBoost Model
基于 12 个结构口袋残基的 XGBoost 建模 + SHAP 解释
======================================================================

目的：
  - 在 12 个口袋残基（36 维特征）上训练 XGBoost
  - 捕捉弹性网络无法捕获的非线性/交互效应
  - 用 SHAP 解释每个残基的贡献
  - 与弹性网络结果对比，生成共识排名

输入：
  results/gst_aligned.fasta            (35 条序列)
  input/binding_energy.csv

输出：
  results/step3_pocket_xgboost/
    loocv_predictions.csv
    loocv_performance.csv
    shap_importance.csv
    shap_summary_plot.png
    shap_importance_plot.png
    stability_selection.csv
    model_comparison.csv
    pocket_xgboost_summary.txt
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
import shap

# ======================================================================
# 配置
# ======================================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = RESULTS_DIR / "step3_pocket_xgboost"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MSA_FILE = RESULTS_DIR / "gst_aligned.fasta"
ENERGY_FILE = INPUT_DIR / "binding_energy.csv"

# 12 个口袋残基的 MSA 列号
POCKET_POSITIONS = [36, 37, 38, 62, 143, 146, 147, 150, 151, 155, 215, 218]

# PDB 标签
PDB_LABELS = {
    36: "A11", 37: "V12", 38: "C13", 62: "L35",
    143: "N108", 146: "V111", 147: "F112",
    150: "V115", 151: "F116", 155: "I120",
    215: "A172", 218: "Y175"
}

# XGBoost 参数（强正则化，防过拟合）
XGB_PARAMS = {
    'n_estimators': 300,
    'learning_rate': 0.01,
    'max_depth': 2,
    'subsample': 0.7,
    'colsample_bytree': 0.6,
    'reg_alpha': 0.5,
    'reg_lambda': 1.0,
    'random_state': 42,
    'verbosity': 0,
    'n_jobs': -1,
}

RANDOM_STATE = 42
N_BOOTSTRAP = 100

# ======================================================================
# 氨基酸属性字典
# ======================================================================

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

# ======================================================================
# 辅助函数
# ======================================================================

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
    missing = set(ids) - set(df['GST_ID'])
    if missing:
        raise ValueError(f"Missing energy for: {sorted(missing)}")
    df = df.set_index('GST_ID').loc[ids].reset_index()
    return df['Binding_Energy'].values.astype(float)

def encode_pocket(seqs, positions):
    """提取指定列，编码为 (n_samples, n_positions * 3)"""
    n = len(seqs)
    X = np.full((n, len(positions) * 3), np.nan, dtype=float)
    for i, seq in enumerate(seqs):
        for j, pos in enumerate(positions):
            aa = seq[pos-1] if pos <= len(seq) else '-'
            props = AA_PROPERTIES.get(aa, {'hydrophobicity': np.nan, 'volume': np.nan, 'charge': np.nan})
            X[i, j*3] = props['hydrophobicity']
            X[i, j*3+1] = props['volume']
            X[i, j*3+2] = props['charge']
    # 填充缺失值
    for col in range(X.shape[1]):
        col_data = X[:, col]
        mask = np.isnan(col_data)
        if mask.any():
            median = np.nanmedian(col_data[~mask])
            X[mask, col] = median
    return X

def get_feature_names(positions):
    """生成可读的特征名"""
    names = []
    for pos in positions:
        pdb = PDB_LABELS.get(pos, f"Pos{pos}")
        for prop in PROP_NAMES:
            names.append(f"{pdb}_{prop}")
    return names

# ======================================================================
# LOOCV 评估
# ======================================================================

def evaluate_loocv_xgboost(X, y):
    loo = LeaveOneOut()
    y_pred = []
    y_true = []
    
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # XGBoost
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_train_scaled, y_train)
        y_pred.append(model.predict(X_test_scaled)[0])
        y_true.append(y_test[0])
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, rmse, y_true, y_pred

# ======================================================================
# SHAP 分析（全数据）
# ======================================================================

def shap_analysis(X, y, feature_names):
    """在全部数据上训练模型，计算 SHAP 值"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X_scaled, y)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    
    # 聚合到残基级别（3 个属性取平均）
    n_residues = len(POCKET_POSITIONS)
    residue_shap = np.zeros(n_residues)
    for i in range(n_residues):
        residue_shap[i] = np.mean(mean_abs_shap[i*3:(i+1)*3])
    
    # 构建结果表
    results = []
    for i, pos in enumerate(POCKET_POSITIONS):
        pdb = PDB_LABELS.get(pos, f"Pos{pos}")
        results.append({
            'MSA_Position': pos,
            'PDB_Residue': pdb,
            'Mean_ABS_SHAP': residue_shap[i],
            'SHAP_Rank': np.argsort(-residue_shap)[i] + 1
        })
    df = pd.DataFrame(results)
    df.sort_values('Mean_ABS_SHAP', ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    df['SHAP_Rank'] = range(1, len(df) + 1)
    
    return df, shap_values, model, scaler

# ======================================================================
# Bootstrap 稳定性选择
# ======================================================================

def bootstrap_stability_xgboost(X, y, n_bootstrap=N_BOOTSTRAP):
    """Bootstrap 重采样，记录每个残基进入 Top 5/10 的频率"""
    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = X.shape
    n_residues = len(POCKET_POSITIONS)
    
    # 记录每个残基被选中的次数（SHAP 均值进入 Top N）
    top5_count = np.zeros(n_residues)
    top10_count = np.zeros(n_residues)
    shap_scores_sum = np.zeros(n_residues)
    
    for b in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[idx, :]
        y_boot = y[idx]
        
        # 标准化
        scaler = StandardScaler()
        X_boot_scaled = scaler.fit_transform(X_boot)
        
        # 训练 XGBoost
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_boot_scaled, y_boot)
        
        # 计算 SHAP
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_boot_scaled)
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        
        # 聚合到残基级别
        residue_shap = np.zeros(n_residues)
        for i in range(n_residues):
            residue_shap[i] = np.mean(mean_abs_shap[i*3:(i+1)*3])
        
        shap_scores_sum += residue_shap
        
        # 判断是否进入 Top 5 / Top 10
        top5_indices = np.argsort(-residue_shap)[:5]
        top10_indices = np.argsort(-residue_shap)[:10]
        
        for idx in top5_indices:
            top5_count[idx] += 1
        for idx in top10_indices:
            top10_count[idx] += 1
        
        if (b+1) % 20 == 0:
            print(f"  Bootstrap {b+1}/{n_bootstrap} done")
    
    # 归一化
    top5_freq = top5_count / n_bootstrap
    top10_freq = top10_count / n_bootstrap
    mean_shap = shap_scores_sum / n_bootstrap
    
    # 构建结果表
    results = []
    for i, pos in enumerate(POCKET_POSITIONS):
        pdb = PDB_LABELS.get(pos, f"Pos{pos}")
        results.append({
            'MSA_Position': pos,
            'PDB_Residue': pdb,
            'Top5_Frequency': top5_freq[i],
            'Top10_Frequency': top10_freq[i],
            'Mean_ABS_SHAP': mean_shap[i],
            'Stability_Score': top5_freq[i] * mean_shap[i]
        })
    df = pd.DataFrame(results)
    df.sort_values('Stability_Score', ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# ======================================================================
# 绘图
# ======================================================================

def plot_shap_summary(shap_values, X, feature_names, output_dir):
    """SHAP 概要图（蜂群图）"""
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_plot.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_shap_importance(shap_df, output_dir):
    """SHAP 重要性条形图"""
    plt.figure(figsize=(8, 6))
    sorted_df = shap_df.sort_values('Mean_ABS_SHAP', ascending=True)
    plt.barh(sorted_df['PDB_Residue'], sorted_df['Mean_ABS_SHAP'])
    plt.xlabel('Mean |SHAP|')
    plt.ylabel('Residue')
    plt.title('SHAP Importance (Aggregated Across 3 Properties)')
    plt.tight_layout()
    plt.savefig(output_dir / "shap_importance_plot.png", dpi=300)
    plt.close()

def plot_stability(stab_df, output_dir):
    """稳定性频率条形图"""
    plt.figure(figsize=(8, 6))
    sorted_df = stab_df.sort_values('Top5_Frequency', ascending=True)
    plt.barh(sorted_df['PDB_Residue'], sorted_df['Top5_Frequency'])
    plt.xlabel('Frequency in Top 5 SHAP (100 Bootstraps)')
    plt.ylabel('Residue')
    plt.title('XGBoost Bootstrap Stability')
    plt.xlim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_dir / "stability_plot.png", dpi=300)
    plt.close()

# ======================================================================
# 加载弹性网络结果（用于对比）
# ======================================================================

def load_en_results():
    en_file = RESULTS_DIR / "step3_pocket" / "elastic_net_coefficients.csv"
    if en_file.exists():
        return pd.read_csv(en_file)
    return None

# ======================================================================
# 主程序
# ======================================================================

def main():
    print("="*70)
    print("STEP 3 - Pocket-Only XGBoost Model")
    print("使用 12 个结构口袋残基 + XGBoost + SHAP")
    print("="*70)

    # 1. 加载数据
    ids, seqs = read_fasta(MSA_FILE)
    if len(ids) != 35:
        print(f"⚠️ 期望 35 条序列，实际 {len(ids)}")
    y = load_energy(ids, ENERGY_FILE)
    print(f"✅ 加载 {len(ids)} 条序列")

    # 2. 编码特征
    X = encode_pocket(seqs, POCKET_POSITIONS)
    feature_names = get_feature_names(POCKET_POSITIONS)
    print(f"✅ 特征矩阵：{X.shape}（{len(POCKET_POSITIONS)} 个位点 × 3 属性）")

    # 3. LOOCV
    print("\n📊 运行 LOOCV...")
    r2, rmse, y_true, y_pred = evaluate_loocv_xgboost(X, y)
    print(f"   R² = {r2:.4f}, RMSE = {rmse:.4f}")

    # 保存 LOOCV
    loocv_df = pd.DataFrame({
        'GST_ID': ids,
        'True_Energy': y_true,
        'Predicted_Energy': y_pred
    })
    loocv_df.to_csv(OUTPUT_DIR / "loocv_predictions.csv", index=False)

    perf_df = pd.DataFrame({
        'Metric': ['R2', 'RMSE'],
        'Value': [r2, rmse]
    })
    perf_df.to_csv(OUTPUT_DIR / "loocv_performance.csv", index=False)

    # 4. SHAP 分析（全数据）
    print("\n🔍 计算 SHAP...")
    shap_df, shap_values, model, scaler = shap_analysis(X, y, feature_names)
    shap_df.to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)

    # SHAP 绘图
    plot_shap_summary(shap_values, X, feature_names, OUTPUT_DIR)
    plot_shap_importance(shap_df, OUTPUT_DIR)

    # 5. Bootstrap 稳定性
    print(f"\n🔄 Bootstrap 稳定性选择（{N_BOOTSTRAP} 次）...")
    stab_df = bootstrap_stability_xgboost(X, y)
    stab_df.to_csv(OUTPUT_DIR / "stability_selection.csv", index=False)
    plot_stability(stab_df, OUTPUT_DIR)

    # 6. 与弹性网络对比
    print("\n📊 与弹性网络结果对比...")
    en_df = load_en_results()
    
    if en_df is not None:
        # 合并对比
        merged = pd.merge(
            shap_df[['MSA_Position', 'PDB_Residue', 'Mean_ABS_SHAP', 'SHAP_Rank']],
            stab_df[['MSA_Position', 'Top5_Frequency', 'Stability_Score']],
            on='MSA_Position'
        )
        merged = pd.merge(
            merged,
            en_df[['MSA_Position', 'Frequency', 'Weighted_Score']],
            on='MSA_Position',
            suffixes=('_XGB', '_EN')
        )
        # 计算共识排名（XGB SHAP 排名 + EN 加权排名）
        merged['EN_Rank'] = merged['Weighted_Score'].rank(ascending=False, method='min')
        merged['Consensus_Rank'] = (merged['SHAP_Rank'] + merged['EN_Rank']) / 2
        merged.sort_values('Consensus_Rank', inplace=True)
        merged.reset_index(drop=True, inplace=True)
        merged.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
        
        print("\n🏆 共识排名（XGBoost + Elastic Net）：")
        print(merged[['PDB_Residue', 'SHAP_Rank', 'EN_Rank', 'Consensus_Rank']].head(10).to_string(index=False))
    else:
        print("⚠️ 未找到弹性网络结果文件，跳过对比")

    # 7. 摘要报告
    summary_lines = []
    summary_lines.append("="*70)
    summary_lines.append("STEP 3 - Pocket-Only XGBoost Summary")
    summary_lines.append("="*70)
    summary_lines.append(f"Sequences: {len(ids)}")
    summary_lines.append(f"Pocket positions: {len(POCKET_POSITIONS)}")
    summary_lines.append(f"Features: {X.shape[1]} (3 properties per residue)")
    summary_lines.append("")
    summary_lines.append(f"LOOCV R² = {r2:.4f}")
    summary_lines.append(f"LOOCV RMSE = {rmse:.4f}")
    summary_lines.append("")
    summary_lines.append("Top 5 SHAP importance (aggregated):")
    for _, row in shap_df.head(5).iterrows():
        summary_lines.append(f"  {row['PDB_Residue']} (MSA {row['MSA_Position']}): mean_SHAP={row['Mean_ABS_SHAP']:.4f}")
    summary_lines.append("")
    summary_lines.append("Top 5 Bootstrap stability (Top5 frequency):")
    for _, row in stab_df.head(5).iterrows():
        summary_lines.append(f"  {row['PDB_Residue']} (MSA {row['MSA_Position']}): freq={row['Top5_Frequency']:.2f}")
    summary_lines.append("")
    summary_lines.append("Interpretation:")
    if r2 > 0.15:
        summary_lines.append("  ✅ XGBoost captures significant signal in the pocket region.")
    elif r2 > 0:
        summary_lines.append("  ⚠️ XGBoost shows weak but positive predictive power.")
    else:
        summary_lines.append("  ⚠️ XGBoost shows no predictive power on this feature set.")
    summary_lines.append("")
    summary_lines.append("Output files:")
    for f in OUTPUT_DIR.iterdir():
        summary_lines.append(f"  {f.name}")

    with open(OUTPUT_DIR / "pocket_xgboost_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))

    print("\n" + "\n".join(summary_lines[-20:]))
    print(f"\n✅ 完成！结果保存在：{OUTPUT_DIR}")

if __name__ == "__main__":
    main()
