#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 3 (Revised): Site Identification
============================================================
Focus: Identify important sites.
Metrics: Effect size, KW improvement, Feature importance, SHAP, Stability.
============================================================
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
import shap

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step3_site_id"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"
ENERGY_FILE = Path("input") / "binding_energy_high_identity.csv"
CANDIDATE_SITES = [173, 109, 12, 180]
RANDOM_STATE = 42
N_BOOTSTRAP = 500
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

HYDROPHOBICITY = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9,
    'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5, 'S': -0.8, 'T': -0.7,
    'V': 4.2, 'W': -0.9, 'Y': -1.3}
VOLUME = {'A': 88.6, 'C': 108.5, 'D': 111.1, 'E': 138.4, 'F': 189.9,
    'G': 60.1, 'H': 153.2, 'I': 166.7, 'K': 168.6, 'L': 166.7,
    'M': 162.9, 'N': 114.1, 'P': 112.7, 'Q': 143.8, 'R': 173.4,
    'S': 89.0, 'T': 116.1, 'V': 140.0, 'W': 227.8, 'Y': 193.6}
CHARGE = {'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.1}

def read_fasta(path):
    ids, seqs, cur_id, cur_seq = [], [], None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith(">"):
                if cur_id is not None:
                    ids.append(cur_id); seqs.append("".join(cur_seq).upper())
                cur_id = line[1:].split()[0]; cur_seq = []
            else: cur_seq.append(line)
    if cur_id is not None:
        ids.append(cur_id); seqs.append("".join(cur_seq).upper())
    return ids, seqs

ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
keep = [i for i, s in enumerate(ids_all) if s not in {"8AGQ", "GST-36"}]
ids = [ids_all[i] for i in keep]
seqs = [seqs_all[i] for i in keep]
matrix = np.array([list(s) for s in seqs])

df_e = pd.read_csv(ENERGY_FILE)[["GST_ID", "Binding_Energy"]].dropna()
energy = df_e.set_index("GST_ID")["Binding_Energy"].reindex(ids).values.astype(float)

print("=" * 70)
print("STEP 3 (Revised): Site Identification, NOT Prediction")
print("=" * 70)

# ============================================================
# Part 1: Single-site effect sizes (already known from Step 2.5)
# ============================================================
print("\n[Part 1] Single-site effect sizes")
print("-" * 70)

site_stats = []
for site in CANDIDATE_SITES:
    col = matrix[:, site - 1]
    valid_aa = sorted(set(col) - {'-'})
    groups = {aa: energy[col == aa] for aa in valid_aa}
    groups_valid = {aa: g for aa, g in groups.items() if len(g) >= 3}

    if len(groups_valid) < 2:
        continue

    means = [g.mean() for g in groups_valid.values()]
    n_total = sum(len(g) for g in groups_valid.values())
    k = len(groups_valid)
    # Pooled SD
    num = sum((len(g)-1) * g.std(ddof=1)**2 for g in groups_valid.values())
    den = sum(len(g)-1 for g in groups_valid.values())
    pooled_sd = np.sqrt(num/den) if den > 0 else np.nan
    max_sep = max(means) - min(means)
    effect = max_sep / pooled_sd if pooled_sd > 0 else np.nan

    # KW p
    try:
        _, kw_p = kruskal(*groups_valid.values())
    except:
        kw_p = np.nan

    # 高低组
    high_aa = max(groups_valid, key=lambda a: groups_valid[a].mean())
    low_aa = min(groups_valid, key=lambda a: groups_valid[a].mean())

    site_stats.append({
        "Site": site,
        "N_Groups": k,
        "Max_Separation": max_sep,
        "Standardized_Separation": effect,
        "KW_p": kw_p,
        "High_Energy_AA": high_aa,
        "Low_Energy_AA": low_aa,
        "High_Group_Mean": groups_valid[high_aa].mean(),
        "Low_Group_Mean": groups_valid[low_aa].mean(),
        "High_Group_N": len(groups_valid[high_aa]),
        "Low_Group_N": len(groups_valid[low_aa]),
    })

site_df = pd.DataFrame(site_stats).sort_values("Standardized_Separation", ascending=False)
site_df.to_csv(OUTPUT_DIR / "single_site_effects.csv", index=False)
print(site_df.to_string(index=False))


# ============================================================
# Part 2: Pairwise combination improvement
# ============================================================
print("\n[Part 2] Pairwise combination KW improvement")
print("-" * 70)

single_kw = {s: site_df[site_df["Site"]==s]["KW_p"].values[0] if s in site_df["Site"].values else np.nan 
             for s in CANDIDATE_SITES}

def combined_kw(si, sj, min_group=3):
    ci = matrix[:, si-1]; cj = matrix[:, sj-1]
    combos = np.array([f"{a}_{b}" for a, b in zip(ci, cj)])
    groups = [energy[combos == c] for c in set(combos) if np.sum(combos == c) >= min_group]
    if len(groups) < 2:
        return np.nan, 0
    try:
        _, p = kruskal(*groups)
        return p, len(groups)
    except:
        return np.nan, 0

kw_rows = []
for si, sj in combinations(CANDIDATE_SITES, 2):
    p_comb, n_comb = combined_kw(si, sj)
    best_single = np.nanmin([single_kw[si], single_kw[sj]])
    improvement = best_single - p_comb if not np.isnan(best_single) and not np.isnan(p_comb) else np.nan
    kw_rows.append({
        "Site_i": si, "Site_j": sj,
        "KW_p_combined": p_comb,
        "N_Combos": n_comb,
        "Best_Single_p": best_single,
        "Improvement": improvement,
    })

kw_df = pd.DataFrame(kw_rows).sort_values("Improvement", ascending=False)
kw_df.to_csv(OUTPUT_DIR / "combination_improvement.csv", index=False)
print(kw_df.to_string(index=False))


# ============================================================
# Part 3: Feature importance and SHAP (NOT prediction)
# ============================================================
print("\n[Part 3] Feature importance and SHAP ranking")
print("-" * 70)

# 特征
feature_names, X_cols = [], []
for site in CANDIDATE_SITES:
    col = matrix[:, site-1]
    valid = [a for a in col if a in STANDARD_AA]
    consensus = Counter(valid).most_common(1)[0][0]
    aa_clean = [a if a in STANDARD_AA else consensus for a in col]
    X_cols.extend([
        np.array([HYDROPHOBICITY[a] for a in aa_clean]),
        np.array([VOLUME[a] for a in aa_clean]),
        np.array([CHARGE.get(a, 0) for a in aa_clean]),
    ])
    feature_names.extend([f"Site{site}_Hyd", f"Site{site}_Vol", f"Site{site}_Chg"])
X = np.column_stack(X_cols)

# XGBoost 训练，只看 importance 和 SHAP，不看 R²
model = xgb.XGBRegressor(
    n_estimators=100, max_depth=3, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=1.0, reg_lambda=2.0,
    random_state=RANDOM_STATE, verbosity=0
)
model.fit(X, energy)

# 特征重要性
imp_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_,
}).sort_values("Importance", ascending=False)

# 位点级别重要性
site_imp = {}
for site in CANDIDATE_SITES:
    idx = [i for i, f in enumerate(feature_names) if f.startswith(f"Site{site}_")]
    site_imp[site] = imp_df[imp_df["Feature"].isin([feature_names[i] for i in idx])]["Importance"].sum()

site_imp_df = pd.DataFrame({
    "Site": list(site_imp.keys()),
    "XGB_Importance": list(site_imp.values()),
}).sort_values("XGB_Importance", ascending=False)
site_imp_df.to_csv(OUTPUT_DIR / "xgb_site_importance.csv", index=False)
print("\nXGBoost site importance (no R²):")
print(site_imp_df.to_string(index=False))

# SHAP values (只看方向，不看预测能力)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

shap_importance = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP_Mean_Abs": shap_importance,
}).sort_values("SHAP_Mean_Abs", ascending=False)

site_shap = {}
for site in CANDIDATE_SITES:
    idx = [i for i, f in enumerate(feature_names) if f.startswith(f"Site{site}_")]
    site_shap[site] = shap_importance[idx].sum()

site_shap_df = pd.DataFrame({
    "Site": list(site_shap.keys()),
    "SHAP_Importance": list(site_shap.values()),
}).sort_values("SHAP_Importance", ascending=False)
site_shap_df.to_csv(OUTPUT_DIR / "shap_site_importance.csv", index=False)
print("\nSHAP site importance:")
print(site_shap_df.to_string(index=False))


# ============================================================
# Part 4: Classification (high vs low binding energy)
# ============================================================
print("\n[Part 4] Classification: high vs low binding energy")
print("-" * 70)

# 二值化
median_e = np.median(energy)
y_binary = (energy > median_e).astype(int)
print(f"Median binding energy: {median_e:.2f}")
print(f"High group: {y_binary.sum()}, Low group: {len(y_binary) - y_binary.sum()}")

# 逻辑回归分类
clf = LogisticRegression(max_iter=1000, C=1.0)
cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
# 注意：用 AUC 而不是准确率，因为样本少
try:
    from sklearn.metrics import roc_auc_score, make_scorer
    auc_scorer = make_scorer(roc_auc_score)
    auc_scores = cross_val_score(clf, StandardScaler().fit_transform(X), y_binary,
                                  cv=cv_clf, scoring=auc_scorer)
    print(f"Logistic Regression AUC: {auc_scores.mean():.3f} ± {auc_scores.std():.3f}")
except Exception as e:
    print(f"Classification failed: {e}")

# XGBoost 分类
clf_xgb = xgb.XGBClassifier(
    n_estimators=50, max_depth=2, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=1.0, reg_lambda=2.0,
    random_state=RANDOM_STATE, verbosity=0, eval_metric='logloss'
)
try:
    auc_scores_xgb = cross_val_score(clf_xgb, X, y_binary, cv=cv_clf, scoring=auc_scorer)
    print(f"XGBoost AUC: {auc_scores_xgb.mean():.3f} ± {auc_scores_xgb.std():.3f}")
except Exception as e:
    print(f"XGBoost classification failed: {e}")


# ============================================================
# Part 5: Bootstrap stability
# ============================================================
print("\n[Part 5] Bootstrap stability (site selection frequency)")
print("-" * 70)

rng = np.random.default_rng(RANDOM_STATE)
site_boot_counts = {s: 0 for s in CANDIDATE_SITES}

for b in range(N_BOOTSTRAP):
    idx = rng.choice(len(energy), len(energy), replace=True)
    X_b = X[idx]
    y_b = energy[idx]

    m = xgb.XGBRegressor(
        n_estimators=50, max_depth=2, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.0,
        random_state=b, verbosity=0
    )
    m.fit(X_b, y_b)

    imp = m.feature_importances_
    # 找出 top 2 位点（按位点聚合后的重要性）
    site_imp_b = {}
    for site in CANDIDATE_SITES:
        idx_site = [i for i, f in enumerate(feature_names) if f.startswith(f"Site{site}_")]
        site_imp_b[site] = imp[idx_site].sum()
    top2 = sorted(site_imp_b, key=site_imp_b.get, reverse=True)[:2]
    for s in top2:
        site_boot_counts[s] += 1

stability_df = pd.DataFrame({
    "Site": list(site_boot_counts.keys()),
    "Top2_Freq": [c / N_BOOTSTRAP for c in site_boot_counts.values()],
}).sort_values("Top2_Freq", ascending=False)
stability_df.to_csv(OUTPUT_DIR / "bootstrap_stability.csv", index=False)
print(stability_df.to_string(index=False))


# ============================================================
# Report
# ============================================================
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 3 (Revised): Site Identification, NOT Prediction\n")
    f.write("=" * 70 + "\n\n")
    f.write("Part 1: Single-site effect sizes\n")
    f.write("-" * 70 + "\n")
    f.write(site_df.to_string(index=False))
    f.write("\n\nPart 2: Pairwise combination improvement\n")
    f.write("-" * 70 + "\n")
    f.write(kw_df.to_string(index=False))
    f.write("\n\nPart 3: XGBoost site importance\n")
    f.write("-" * 70 + "\n")
    f.write(site_imp_df.to_string(index=False))
    f.write("\n\nSHAP site importance:\n")
    f.write(site_shap_df.to_string(index=False))
    f.write("\n\nPart 5: Bootstrap stability\n")
    f.write("-" * 70 + "\n")
    f.write(stability_df.to_string(index=False))

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
