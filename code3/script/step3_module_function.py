#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
STEP 3.3 - Module Functional Analysis
============================================================
验证两个共变模块与结合能的关系。

核心问题:
    1. 模块 1 是否能解释结合能差异？
    2. 模块 2 是否能解释结合能差异？
    3. 两模块联合是否比单独更强？
    4. 模块是否比模块内最强单点解释力更强？

Input:
    results/core_high_identity.fasta
    input/binding_energy_high_identity.csv
    results/step3_module/consensus_modules.csv

Output:
    results/step3_module_function/
        module_features.csv
        module_analysis.csv
        module_vs_single.csv
        permutation_results.csv
        report.txt
        module_score_scatter.png
        module_comparison.png
============================================================
"""

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, make_scorer
from sklearn.pipeline import Pipeline

# ============================================================
# Config
# ============================================================
RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step3_module_function"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"
ENERGY_FILE = Path("input") / "binding_energy_high_identity.csv"
MODULE_FILE = RESULTS_DIR / "step3_module" / "consensus_modules.csv"

RANDOM_STATE = 42
N_PERMUTATION = 1000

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


# ============================================================
# Helpers
# ============================================================
def read_fasta(path):
    ids, seqs, cur_id, cur_seq = [], [], None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append("".join(cur_seq).upper())
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
    if cur_id is not None:
        ids.append(cur_id)
        seqs.append("".join(cur_seq).upper())
    return ids, seqs


def site_3props(col):
    """给定一个位点的氨基酸列，返回 (n, 3) 理化矩阵"""
    valid = [aa for aa in col if aa in STANDARD_AA]
    consensus = Counter(valid).most_common(1)[0][0] if valid else 'A'
    aa_clean = [aa if aa in STANDARD_AA else consensus for aa in col]
    hydro = np.array([HYDROPHOBICITY[a] for a in aa_clean])
    vol = np.array([VOLUME[a] for a in aa_clean])
    charge = np.array([CHARGE.get(a, 0) for a in aa_clean])
    return np.column_stack([hydro, vol, charge])


# ============================================================
# Load data
# ============================================================
print("=" * 70)
print("STEP 3.3 - Module Functional Analysis")
print("=" * 70)

ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
keep = [i for i, s in enumerate(ids_all) if s not in {"8AGQ", "GST-36"}]
ids = [ids_all[i] for i in keep]
seqs = [seqs_all[i] for i in keep]
matrix = np.array([list(s) for s in seqs])
n_seqs = len(ids)

df_e = pd.read_csv(ENERGY_FILE)[["GST_ID", "Binding_Energy"]].dropna()
energy = df_e.set_index("GST_ID")["Binding_Energy"].reindex(ids).values.astype(float)

print(f"Sequences: {n_seqs}")
print(f"Energy range: {energy.min():.2f} – {energy.max():.2f}, mean = {energy.mean():.2f}")

# 加载模块定义
modules = {}
with open(MODULE_FILE) as f:
    f.readline()  # header
    for line in f:
        parts = line.strip().split(",")
        mod_id = int(parts[0])
        size = int(parts[1])
        sites_str = parts[2].strip('"').replace(";", ",")
        sites_list = [int(x) for x in sites_str.split(",")]
        modules[mod_id] = sites_list

print(f"\nLoaded {len(modules)} modules:")
for mid, sites in modules.items():
    print(f"  Module {mid} (size={len(sites)}): {sites}")


# ============================================================
# Build module features (3 strategies)
# ============================================================
print("\n" + "=" * 70)
print("Building module features")
print("=" * 70)

module_features = {}  # {mod_id: {'mean_3d': X, 'pc1': x, 'site_pc1_mean': x}}

for mid, sites in modules.items():
    # ---- 方案 B: 模块内所有位点 3 理化值的平均 ----
    all_props = np.zeros((n_seqs, 3))
    for site in sites:
        col = matrix[:, site - 1]
        props = site_3props(col)  # (n_seqs, 3)
        all_props += props
    mean_3d = all_props / len(sites)  # (n_seqs, 3)

    # ---- 方案 A: 模块内所有位点 3 理化值拼接后 PCA ----
    # 拼接: (n_seqs, n_sites * 3)
    concat = np.zeros((n_seqs, len(sites) * 3))
    for k, site in enumerate(sites):
        col = matrix[:, site - 1]
        props = site_3props(col)
        concat[:, k*3:(k+1)*3] = props

    # 标准化 + PCA
    scaler = StandardScaler()
    concat_scaled = scaler.fit_transform(concat)
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    pca_scores = pca.fit_transform(concat_scaled)  # (n_seqs, 3)
    pc1 = pca_scores[:, 0]

    # ---- 方案 C: 每个位点先 PCA 到 1 维，再平均 ----
    site_pc1_list = []
    for site in sites:
        col = matrix[:, site - 1]
        props = site_3props(col)  # (n_seqs, 3)
        props_scaled = StandardScaler().fit_transform(props)
        site_pca = PCA(n_components=1, random_state=RANDOM_STATE)
        site_pc1 = site_pca.fit_transform(props_scaled).ravel()
        site_pc1_list.append(site_pc1)
    site_pc1_matrix = np.column_stack(site_pc1_list)  # (n_seqs, n_sites)
    site_pc1_mean = site_pc1_matrix.mean(axis=1)

    module_features[mid] = {
        "mean_3d": mean_3d,
        "pc1": pc1,
        "site_pc1_mean": site_pc1_mean,
        "pca_var_explained": pca.explained_variance_ratio_,
        "n_sites": len(sites),
    }
    print(f"  Module {mid}: PC1 explains {pca.explained_variance_ratio_[0]*100:.1f}% variance")

# 保存特征矩阵
feat_df = pd.DataFrame({"GST_ID": ids, "Binding_Energy": energy})
for mid, feat in module_features.items():
    feat_df[f"M{mid}_Hydro"] = feat["mean_3d"][:, 0]
    feat_df[f"M{mid}_Vol"] = feat["mean_3d"][:, 1]
    feat_df[f"M{mid}_Charge"] = feat["mean_3d"][:, 2]
    feat_df[f"M{mid}_PC1"] = feat["pc1"]
    feat_df[f"M{mid}_SitePC1Mean"] = feat["site_pc1_mean"]
feat_df.to_csv(OUTPUT_DIR / "module_features.csv", index=False)


# ============================================================
# Analysis functions
# ============================================================
def analyze_feature(x, y, label):
    """对一个特征向量 x 与结合能 y 做多角度分析"""
    # Pearson + Spearman
    r_p, p_p = pearsonr(x, y)
    r_s, p_s = spearmanr(x, y)

    # 二分类：高/低结合能
    median_y = np.median(y)
    y_binary = (y > median_y).astype(int)

    # AUC
    try:
        auc = roc_auc_score(y_binary, x)
        # 如果 AUC < 0.5，翻转方向
        if auc < 0.5:
            auc = 1 - auc
    except Exception:
        auc = np.nan

    # Mann-Whitney U：x 高低两组之间的 energy 差异
    median_x = np.median(x)
    group_high = y[x > median_x]
    group_low = y[x <= median_x]
    if len(group_high) >= 3 and len(group_low) >= 3:
        try:
            u_stat, p_mw = mannwhitneyu(group_high, group_low, alternative='two-sided')
        except Exception:
            p_mw = np.nan
    else:
        p_mw = np.nan

    return {
        "Feature": label,
        "Pearson_r": r_p,
        "Pearson_p": p_p,
        "Spearman_r": r_s,
        "Spearman_p": p_s,
        "MannWhitney_p": p_mw,
        "AUC": auc,
    }


# ============================================================
# Single module analysis
# ============================================================
print("\n" + "=" * 70)
print("Module-level analysis")
print("=" * 70)

module_results = []

for mid, feat in module_features.items():
    # 三种特征的组合
    # 用 PC1 作为模块的主得分
    results = analyze_feature(feat["pc1"], energy, f"Module{mid}_PC1")
    results["Module"] = mid
    results["Feature_type"] = "PC1"
    module_results.append(results)

    # 3D 均值特征的联合
    # 用简单分类 AUC 评价 3D 联合
    mean_3d = feat["mean_3d"]
    # 3D 特征做 Logistic Regression 分类
    y_binary = (energy > np.median(energy)).astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    try:
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5))
        ])
        auc_scores = cross_val_score(clf, mean_3d, y_binary, cv=cv,
                                       scoring="roc_auc", error_score="raise")
        auc_mean = auc_scores.mean()
        if auc_mean < 0.5:
            auc_mean = 1 - auc_mean
    except Exception:
        auc_mean = np.nan

    # Site-PC1-mean
    results_site = analyze_feature(feat["site_pc1_mean"], energy,
                                     f"Module{mid}_SitePC1Mean")
    results_site["Module"] = mid
    results_site["Feature_type"] = "SitePC1Mean"
    module_results.append(results_site)

    # 3D 联合结果
    module_results.append({
        "Feature": f"Module{mid}_3Djoint",
        "Pearson_r": np.nan,
        "Pearson_p": np.nan,
        "Spearman_r": np.nan,
        "Spearman_p": np.nan,
        "MannWhitney_p": np.nan,
        "AUC": auc_mean,
        "Module": mid,
        "Feature_type": "3Djoint",
    })

module_df = pd.DataFrame(module_results)
module_df.to_csv(OUTPUT_DIR / "module_analysis.csv", index=False)

print(module_df.to_string(index=False))


# ============================================================
# Combined modules analysis
# ============================================================
print("\n" + "=" * 70)
print("Combined analysis (both modules)")
print("=" * 70)

# 两模块 PC1 组合
if len(module_features) >= 2:
    mid_list = sorted(module_features.keys())
    combined_pc1 = np.column_stack([
        module_features[m]["pc1"] for m in mid_list
    ])
    # 组合分类
    y_binary = (energy > np.median(energy)).astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    try:
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5))
        ])
        auc_scores = cross_val_score(clf, combined_pc1, y_binary, cv=cv,
                                       scoring="roc_auc", error_score="raise")
        auc_combined = auc_scores.mean()
        if auc_combined < 0.5:
            auc_combined = 1 - auc_combined
    except Exception:
        auc_combined = np.nan

    print(f"Combined (both modules PC1) AUC: {auc_combined:.3f}")
    print(f"  Module {mid_list[0]} PC1 AUC: {module_df[module_df['Feature']==f'Module{mid_list[0]}_PC1']['AUC'].values[0]:.3f}")
    print(f"  Module {mid_list[1]} PC1 AUC: {module_df[module_df['Feature']==f'Module{mid_list[1]}_PC1']['AUC'].values[0]:.3f}")


# ============================================================
# Module vs Single site comparison
# ============================================================
print("\n" + "=" * 70)
print("Module vs single-site comparison")
print("=" * 70)

# Step 2.5 候选位点
CANDIDATE_SITES = [173, 109, 12, 180]
single_results = []
for site in CANDIDATE_SITES:
    col = matrix[:, site - 1]
    props = site_3props(col)
    # 用疏水性作为代表性特征（Step 2.5 中的主要信号）
    x = props[:, 0]  # hydrophobicity
    results = analyze_feature(x, energy, f"Site{site}_Hydro")
    results["Site"] = site
    single_results.append(results)

single_df = pd.DataFrame(single_results)
single_df.to_csv(OUTPUT_DIR / "single_site_analysis.csv", index=False)
print(single_df.to_string(index=False))

# 对比表
comparison = []
for mid in module_features.keys():
    row = module_df[
        (module_df["Module"] == mid) & (module_df["Feature_type"] == "PC1")
    ].iloc[0]
    # 模块内最强的单点（用 Step 2.5 已知值）
    module_sites = modules[mid]
    # Step 2.5 里 173、109、12、180 的标准化分离度（已知）
    step25_effects = {173: 1.71, 109: 1.66, 12: 1.38, 180: 1.21}
    sites_in_module = [s for s in module_sites if s in step25_effects]
    if sites_in_module:
        best_single_effect = max(step25_effects[s] for s in sites_in_module)
    else:
        best_single_effect = np.nan

    comparison.append({
        "Module": mid,
        "N_Sites": len(module_sites),
        "Module_PC1_AUC": row["AUC"],
        "Module_PC1_Spearman_r": row["Spearman_r"],
        "Module_PC1_p": row["Spearman_p"],
        "Best_Single_Site": sites_in_module if sites_in_module else None,
        "Best_Single_Step25_Effect": best_single_effect,
    })

comparison_df = pd.DataFrame(comparison)
comparison_df.to_csv(OUTPUT_DIR / "module_vs_single.csv", index=False)
print("\nModule vs single-site comparison:")
print(comparison_df.to_string(index=False))


# ============================================================
# Permutation test
# ============================================================
print("\n" + "=" * 70)
print(f"Permutation test ({N_PERMUTATION} iterations)")
print("=" * 70)

rng = np.random.default_rng(RANDOM_STATE)
perm_results = []

for mid, feat in module_features.items():
    # 观察值：模块 PC1 与结合能的 |Spearman r|
    obs_r, _ = spearmanr(feat["pc1"], energy)
    obs_abs = abs(obs_r)

    null_r = []
    for _ in range(N_PERMUTATION):
        y_perm = rng.permutation(energy)
        r_perm, _ = spearmanr(feat["pc1"], y_perm)
        null_r.append(abs(r_perm))
    null_r = np.array(null_r)
    p_emp = (np.sum(null_r >= obs_abs) + 1) / (N_PERMUTATION + 1)

    perm_results.append({
        "Module": mid,
        "Observed_Spearman_r": obs_r,
        "Observed_abs_r": obs_abs,
        "Null_mean_abs_r": null_r.mean(),
        "P_empirical": p_emp,
    })
    print(f"  Module {mid}: observed |r| = {obs_abs:.3f}, "
          f"null mean |r| = {null_r.mean():.3f}, p = {p_emp:.4f}")

perm_df = pd.DataFrame(perm_results)
perm_df.to_csv(OUTPUT_DIR / "permutation_results.csv", index=False)


# ============================================================
# Plots
# ============================================================
print("\nGenerating plots...")

# 模块 PC1 vs 结合能 散点
fig, axes = plt.subplots(1, len(module_features), figsize=(7 * len(module_features), 6))
if len(module_features) == 1:
    axes = [axes]

for ax, (mid, feat) in zip(axes, module_features.items()):
    pc1 = feat["pc1"]
    r, p = spearmanr(pc1, energy)
    ax.scatter(pc1, energy, s=60, alpha=0.7, color="steelblue",
                edgecolor="black", linewidth=0.5)
    # 拟合线
    z = np.polyfit(pc1, energy, 1)
    x_range = np.linspace(pc1.min(), pc1.max(), 100)
    ax.plot(x_range, np.polyval(z, x_range), "r--", alpha=0.5)
    ax.set_xlabel(f"Module {mid} PC1")
    ax.set_ylabel("Binding Energy")
    ax.set_title(f"Module {mid} (n={feat['n_sites']} sites)\n"
                  f"Spearman r = {r:.3f}, p = {p:.4f}")
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "module_score_scatter.png", dpi=300)
plt.close()

# 对比图
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：AUC 对比
ax = axes[0]
labels = []
aucs = []
for mid in module_features.keys():
    row = module_df[
        (module_df["Module"] == mid) & (module_df["Feature_type"] == "PC1")
    ].iloc[0]
    labels.append(f"Module{mid}\nPC1")
    aucs.append(row["AUC"])
# 联合
labels.append("Both\nModules")
aucs.append(auc_combined if len(module_features) >= 2 else np.nan)
# 单点
for _, row in single_df.iterrows():
    labels.append(row["Feature"].replace("_Hydro", ""))
    aucs.append(row["AUC"])

colors = ["red" if a > 0.6 else "steelblue" for a in aucs]
ax.barh(labels, aucs, color=colors, alpha=0.8)
ax.axvline(0.5, color="black", linestyle="--", alpha=0.5,
           label="Random (AUC=0.5)")
ax.axvline(0.7, color="orange", linestyle="--", alpha=0.5,
           label="Good (AUC=0.7)")
ax.set_xlabel("AUC (high/low binding energy classification)")
ax.set_title("Module vs Single-site Classification AUC")
ax.legend()

# 右图：效应量对比（标准化 |Spearman r|）
ax = axes[1]
effect_labels = []
effect_values = []
for mid in module_features.keys():
    row = module_df[
        (module_df["Module"] == mid) & (module_df["Feature_type"] == "PC1")
    ].iloc[0]
    effect_labels.append(f"Module{mid} PC1")
    effect_values.append(abs(row["Spearman_r"]))
for _, row in single_df.iterrows():
    effect_labels.append(row["Feature"].replace("_Hydro", ""))
    effect_values.append(abs(row["Spearman_r"]))

colors = ["red" if v > 0.3 else "steelblue" for v in effect_values]
ax.barh(effect_labels, effect_values, color=colors, alpha=0.8)
ax.set_xlabel("|Spearman r|")
ax.set_title("Module vs Single-site Effect Size")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "module_comparison.png", dpi=300)
plt.close()


# ============================================================
# Report
# ============================================================
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 3.3 - Module Functional Analysis\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Sequences: {n_seqs}\n")
    f.write(f"Modules analyzed: {list(module_features.keys())}\n\n")

    f.write("Module analysis:\n")
    f.write("-" * 70 + "\n")
    f.write(module_df.to_string(index=False))
    f.write("\n\n")

    f.write("Single-site comparison:\n")
    f.write("-" * 70 + "\n")
    f.write(single_df.to_string(index=False))
    f.write("\n\n")

    f.write("Module vs single:\n")
    f.write("-" * 70 + "\n")
    f.write(comparison_df.to_string(index=False))
    f.write("\n\n")

    f.write("Permutation test:\n")
    f.write("-" * 70 + "\n")
    f.write(perm_df.to_string(index=False))

print(f"\nOutput: {OUTPUT_DIR}")
