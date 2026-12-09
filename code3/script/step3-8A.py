#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
STEP 3: Combination Site Analysis
Candidate sites: auto-loaded from STEP 2.5 output (no hardcoding)
Features: Physicochemical (hydrophobicity + volume + charge)
Models: Ridge + ElasticNet + XGBoost
Bootstrap: 500
Permutation: 200
============================================================

Input:
    results/core_high_identity.fasta
    input/binding_energy_high_identity.csv
    STEP 2.5 Pocket 8Å Focused Analysis (Multi-grouping).txt

Output:
    results/step3_combination/
        features_matrix.csv
        model_performance.csv
        permutation_results.csv
        shap_interaction_matrix.csv
        shap_interaction_site_level.csv
        bootstrap_feature_stability.csv
        bootstrap_site_stability.csv
        combination_kw.csv
        candidate_sites.csv
        report.txt
        model_comparison.png
        shap_interaction_heatmap.png
        bootstrap_stability.png
============================================================
"""

from pathlib import Path
from collections import Counter
from itertools import combinations
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal

from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap

# ============================================================
# Configuration
# ============================================================
RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step3_combination"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"
ENERGY_FILE = Path("input") / "binding_energy_high_identity.csv"

# ---- STEP 2.5 结果文件 ----
STEP25_FILE = Path("/home/sqs/beilin-2/code3/results/step2.5_pocket8A/report.txt")
FDR_THRESHOLD = 0.10        # 任一模式下 Permutation_FDR < 此值 → 保留
TOP_RANK_THRESHOLD = 5.0    # AA_identity 模式下 Combined_Rank <= 此值 → 保留

N_BOOTSTRAP = 500
N_PERMUTATION = 200
RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


# ============================================================
# Parse STEP 2.5 output for candidate sites
# ============================================================
def parse_step25_candidates(path,
                            fdr_threshold=FDR_THRESHOLD,
                            top_rank=TOP_RANK_THRESHOLD):
    """
    从 STEP 2.5 结果文件中读取候选位点。

    保留规则（任一命中即保留）：
      1) 任一模式下 Permutation_FDR < fdr_threshold
      2) AA_identity 模式下 Combined_Rank <= top_rank

    返回:
      selected : sorted list of 1-based positions (8AGQ numbering)
      reasons  : dict {pos: [reason strings]}
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"未找到 STEP 2.5 文件: {path}")

    selected = set()
    reasons = {}
    mode = None
    columns = None

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue

            # 检测 Mode 切换
            m = re.match(r"Mode:\s*(\S+)", stripped)
            if m:
                mode = m.group(1)
                columns = None
                continue

            # 检测表头行
            if stripped.startswith("Position_8AGQ"):
                columns = stripped.split()
                continue

            # 无表头 → 跳过
            if columns is None:
                continue

            parts = stripped.split()
            if len(parts) != len(columns):
                continue

            # 数据行第一个字段必须是整数位置号
            try:
                pos = int(parts[0])
            except ValueError:
                continue

            row = dict(zip(columns, parts))

            # 规则 1: 任一模式 FDR < 阈值
            fdr_val = row.get("Permutation_FDR")
            if fdr_val and fdr_val.upper() != "NAN":
                try:
                    if float(fdr_val) < fdr_threshold:
                        selected.add(pos)
                        reasons.setdefault(pos, []).append(
                            f"{mode}:FDR={float(fdr_val):.4f}"
                        )
                except ValueError:
                    pass

            # 规则 2: AA_identity Combined_Rank <= 阈值
            if mode == "AA_identity":
                cr_val = row.get("Combined_Rank")
                if cr_val and cr_val.upper() != "NAN":
                    try:
                        cr = float(cr_val)
                        if cr <= top_rank:
                            selected.add(pos)
                            reasons.setdefault(pos, []).append(
                                f"AA_identity:Rank={cr:.2f}"
                            )
                    except ValueError:
                        pass

    return sorted(selected), reasons


# ============================================================
# Amino acid physicochemical properties
# ============================================================
HYDROPHOBICITY = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
    'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
    'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3,
}

VOLUME = {
    'A': 88.6, 'C': 108.5, 'D': 111.1, 'E': 138.4, 'F': 189.9,
    'G': 60.1, 'H': 153.2, 'I': 166.7, 'K': 168.6, 'L': 166.7,
    'M': 162.9, 'N': 114.1, 'P': 112.7, 'Q': 143.8, 'R': 173.4,
    'S': 89.0, 'T': 116.1, 'V': 140.0, 'W': 227.8, 'Y': 193.6,
}

CHARGE = {
    'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.1,
}


def aa_features(aa):
    """返回单个氨基酸的 (疏水性, 体积, 电荷)"""
    return (
        HYDROPHOBICITY.get(aa, np.nan),
        VOLUME.get(aa, np.nan),
        CHARGE.get(aa, 0),
    )


# ============================================================
# FASTA reader & energy loader
# ============================================================
def read_fasta(path):
    ids, seqs = [], []
    cur_id, cur_seq = None, []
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


def load_energy(path, ids):
    df = pd.read_csv(path)[["GST_ID", "Binding_Energy"]].dropna()
    df["Binding_Energy"] = pd.to_numeric(df["Binding_Energy"], errors="coerce")
    df = df.dropna().set_index("GST_ID")["Binding_Energy"]
    missing = [x for x in ids if x not in df.index]
    if missing:
        raise ValueError(f"Missing energy for: {missing}")
    extra = set(df.index) - set(ids)
    if extra:
        print(f"  WARNING: energy file has {len(extra)} IDs not in FASTA "
              f"(showing first 5): {sorted(extra)[:5]}")
    return df.reindex(ids).values.astype(float)


# ============================================================
# Load data
# ============================================================
print("=" * 70)
print("STEP 3: Combination Site Analysis")
print("=" * 70)

# ---- 1) 自动读取候选位点 ----
print(f"\nReading candidate sites from: {STEP25_FILE}")
CANDIDATE_SITES, SITE_REASONS = parse_step25_candidates(STEP25_FILE)

if len(CANDIDATE_SITES) == 0:
    raise ValueError(
        f"STEP 2.5 文件未解析出任何候选位点: {STEP25_FILE}\n"
        f"请检查文件格式，或放宽 FDR_THRESHOLD (={FDR_THRESHOLD}) / "
        f"TOP_RANK_THRESHOLD (={TOP_RANK_THRESHOLD})。"
    )

print(f"  Auto-selected {len(CANDIDATE_SITES)} candidate sites "
      f"(FDR < {FDR_THRESHOLD} 或 AA_identity Combined_Rank <= {TOP_RANK_THRESHOLD}):")
for s in CANDIDATE_SITES:
    print(f"    Site {s:>4d}  ←  {', '.join(SITE_REASONS.get(s, []))}")

# ---- 2) 保存候选位点溯源表 ----
cand_df = pd.DataFrame({
    "Position_8AGQ": CANDIDATE_SITES,
    "Reason": [", ".join(SITE_REASONS.get(s, [])) for s in CANDIDATE_SITES],
})
cand_df.to_csv(OUTPUT_DIR / "candidate_sites.csv", index=False)

# ---- 3) 读 FASTA / 能量 ----
ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
ref_ids = {"8AGQ", "GST-36"}
keep = [i for i, sid in enumerate(ids_all) if sid not in ref_ids]
ids = [ids_all[i] for i in keep]
seqs = [seqs_all[i] for i in keep]
matrix = np.array([list(s) for s in seqs])
energy = load_energy(ENERGY_FILE, ids)
n_seqs, n_sites = matrix.shape

print(f"\nSequences: {n_seqs}")
print(f"Features per site: 3 (hydrophobicity, volume, charge)")
print(f"Total features: {len(CANDIDATE_SITES) * 3}")
if n_seqs < 10 * len(CANDIDATE_SITES):
    print(f"  WARNING: n_samples ({n_seqs}) < 10 × n_sites ({len(CANDIDATE_SITES)}), "
          f"SHAP interaction / bootstrap may be unstable")


# ============================================================
# Feature engineering with gap/non-standard handling
# ============================================================
feature_names = []
X_list = []

for site in CANDIDATE_SITES:
    col = matrix[:, site - 1]
    aa_list = list(col)

    valid = [aa for aa in aa_list if aa in STANDARD_AA]
    if len(valid) == 0:
        raise ValueError(f"Site {site} has no valid amino acids!")
    consensus = Counter(valid).most_common(1)[0][0]

    aa_clean = []
    n_filled = 0
    for aa in aa_list:
        if aa in STANDARD_AA:
            aa_clean.append(aa)
        else:
            aa_clean.append(consensus)
            n_filled += 1
    if n_filled > 0:
        print(f"  Site {site}: filled {n_filled} gap/non-standard with consensus '{consensus}'")

    hydro = np.array([aa_features(aa)[0] for aa in aa_clean])
    vol = np.array([aa_features(aa)[1] for aa in aa_clean])
    charge = np.array([aa_features(aa)[2] for aa in aa_clean])

    X_list.extend([hydro, vol, charge])
    feature_names.extend([
        f"Site{site}_Hydrophobicity",
        f"Site{site}_Volume",
        f"Site{site}_Charge",
    ])

X = np.column_stack(X_list)
print(f"Feature matrix shape: {X.shape}")

if np.any(np.isnan(X)):
    nan_cols = np.where(np.isnan(X).any(axis=0))[0]
    raise ValueError(f"Feature matrix still contains NaN in columns: {nan_cols}")
else:
    print("  No NaN in feature matrix")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

feat_df = pd.DataFrame(X, columns=feature_names)
feat_df.insert(0, "GST_ID", ids)
feat_df["Binding_Energy"] = energy
feat_df.to_csv(OUTPUT_DIR / "features_matrix.csv", index=False)


# ============================================================
# Model definitions
# ============================================================
outer_cv = KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
inner_cv = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

models = {
    "Ridge": {
        "estimator": Ridge(),
        "param_grid": {"alpha": [0.01, 0.1, 1, 10, 100]},
        "use_scaled": True,
    },
    "ElasticNet": {
        "estimator": ElasticNet(max_iter=10000),
        "param_grid": {
            "alpha": [0.01, 0.1, 1, 10],
            "l1_ratio": [0.1, 0.5, 0.9],
        },
        "use_scaled": True,
    },
    "XGBoost": {
        "estimator": xgb.XGBRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "param_grid": {
            "max_depth": [2, 3],
            "n_estimators": [50, 100],
            "learning_rate": [0.03, 0.05],
        },
        "use_scaled": False,
    },
}


# ============================================================
# Nested CV
# ============================================================
print("\n" + "=" * 70)
print("Nested CV performance")
print("=" * 70)

model_results = {}
for name, cfg in models.items():
    X_use = X_scaled if cfg["use_scaled"] else X
    gs = GridSearchCV(
        cfg["estimator"], cfg["param_grid"],
        cv=inner_cv, scoring="r2", n_jobs=-1, error_score="raise"
    )
    scores = cross_val_score(gs, X_use, energy, cv=outer_cv, scoring="r2")
    model_results[name] = {
        "CV_R2_mean": float(scores.mean()),
        "CV_R2_std": float(scores.std()),
        "CV_R2_folds": scores.tolist(),
    }
    print(f"  {name:12s}: R² = {scores.mean():+.3f} ± {scores.std():.3f}")

perf_df = pd.DataFrame(model_results).T
perf_df.to_csv(OUTPUT_DIR / "model_performance.csv")


# ============================================================
# Permutation test
# ============================================================
print("\n" + "=" * 70)
print(f"Permutation test ({N_PERMUTATION} permutations)")
print("=" * 70)

rng = np.random.default_rng(RANDOM_STATE)
perm_results = {}

for name, cfg in models.items():
    X_use = X_scaled if cfg["use_scaled"] else X
    observed = model_results[name]["CV_R2_mean"]

    null_scores = []
    for i in range(N_PERMUTATION):
        y_perm = rng.permutation(energy)
        gs = GridSearchCV(
            cfg["estimator"], cfg["param_grid"],
            cv=inner_cv, scoring="r2", n_jobs=-1, error_score="raise"
        )
        sc = cross_val_score(gs, X_use, y_perm, cv=outer_cv, scoring="r2")
        null_scores.append(sc.mean())

    null_scores = np.array(null_scores)
    p_emp = (np.sum(null_scores >= observed) + 1) / (N_PERMUTATION + 1)
    perm_results[name] = {
        "Observed_R2": observed,
        "Null_R2_mean": float(null_scores.mean()),
        "Null_R2_std": float(null_scores.std()),
        "Null_R2_95pct": float(np.percentile(null_scores, 95)),
        "P_empirical": float(p_emp),
    }
    print(f"  {name:12s}: obs R² = {observed:+.3f}, "
          f"null R² = {null_scores.mean():+.3f}, p = {p_emp:.4f}")

perm_df = pd.DataFrame(perm_results).T
perm_df.to_csv(OUTPUT_DIR / "permutation_results.csv")


# ============================================================
# SHAP interaction (XGBoost)
# ============================================================
print("\n" + "=" * 70)
print("SHAP interaction analysis (XGBoost)")
print("=" * 70)

xgb_cfg = models["XGBoost"]
gs = GridSearchCV(
    xgb_cfg["estimator"], xgb_cfg["param_grid"],
    cv=inner_cv, scoring="r2", n_jobs=-1, error_score="raise"
)
gs.fit(X, energy)
best_xgb = gs.best_estimator_
print(f"  Best XGBoost params: {gs.best_params_}")

explainer = shap.TreeExplainer(best_xgb)
shap_inter = explainer.shap_interaction_values(X)
interaction_strength = np.abs(shap_inter).mean(axis=0)
interaction_strength = (interaction_strength + interaction_strength.T) / 2
np.fill_diagonal(interaction_strength, 0)

shap_df = pd.DataFrame(
    interaction_strength, index=feature_names, columns=feature_names
)
shap_df.to_csv(OUTPUT_DIR / "shap_interaction_matrix.csv")

site_interaction = np.zeros((len(CANDIDATE_SITES), len(CANDIDATE_SITES)))
for i, si in enumerate(CANDIDATE_SITES):
    for j, sj in enumerate(CANDIDATE_SITES):
        if i == j:
            continue
        idx_i = [k for k, f in enumerate(feature_names) if f.startswith(f"Site{si}_")]
        idx_j = [k for k, f in enumerate(feature_names) if f.startswith(f"Site{sj}_")]
        site_interaction[i, j] = interaction_strength[np.ix_(idx_i, idx_j)].sum()

if site_interaction.max() > 0:
    site_interaction_norm = site_interaction / site_interaction.max()
else:
    site_interaction_norm = site_interaction

site_inter_df = pd.DataFrame(
    site_interaction_norm,
    index=[f"Site{s}" for s in CANDIDATE_SITES],
    columns=[f"Site{s}" for s in CANDIDATE_SITES],
)
site_inter_df.to_csv(OUTPUT_DIR / "shap_interaction_site_level.csv")

print("\n  Site-level SHAP interaction (normalized):")
print(site_inter_df.to_string())


# ============================================================
# Bootstrap stability
# ============================================================
print("\n" + "=" * 70)
print(f"Bootstrap stability ({N_BOOTSTRAP} iterations)")
print("=" * 70)

feature_importance_boot = np.zeros((N_BOOTSTRAP, len(feature_names)))
site_importance_boot = np.zeros((N_BOOTSTRAP, len(CANDIDATE_SITES)))
r2_boot = np.zeros(N_BOOTSTRAP)

for b in range(N_BOOTSTRAP):
    idx = rng.choice(n_seqs, n_seqs, replace=True)
    X_boot = X[idx]
    y_boot = energy[idx]

    model = xgb.XGBRegressor(
        **gs.best_params_,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.0,
        random_state=b, verbosity=0,
    )
    model.fit(X_boot, y_boot)

    imp = model.feature_importances_
    feature_importance_boot[b] = imp

    for k, site in enumerate(CANDIDATE_SITES):
        idx_site = [i for i, f in enumerate(feature_names) if f.startswith(f"Site{site}_")]
        site_importance_boot[b, k] = imp[idx_site].sum()

    oob_mask = np.ones(n_seqs, dtype=bool)
    oob_mask[np.unique(idx)] = False
    if oob_mask.sum() >= 3:
        y_pred = model.predict(X[oob_mask])
        ss_res = np.sum((energy[oob_mask] - y_pred) ** 2)
        ss_tot = np.sum((energy[oob_mask] - energy[oob_mask].mean()) ** 2)
        r2_boot[b] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

feature_stability = pd.DataFrame({
    "Feature": feature_names,
    "Importance_mean": feature_importance_boot.mean(axis=0),
    "Importance_std": feature_importance_boot.std(axis=0),
    "Selection_freq": (feature_importance_boot > 0.01).mean(axis=0),
}).sort_values("Importance_mean", ascending=False)
feature_stability.to_csv(OUTPUT_DIR / "bootstrap_feature_stability.csv", index=False)

site_stability = pd.DataFrame({
    "Site": CANDIDATE_SITES,
    "Importance_mean": site_importance_boot.mean(axis=0),
    "Importance_std": site_importance_boot.std(axis=0),
    "Selection_freq": (site_importance_boot > 0.05).mean(axis=0),
}).sort_values("Importance_mean", ascending=False)
site_stability.to_csv(OUTPUT_DIR / "bootstrap_site_stability.csv", index=False)

print("\n  Site-level bootstrap stability:")
print(site_stability.to_string(index=False))
print(f"\n  Bootstrap OOB R²: mean = {np.nanmean(r2_boot):+.3f}, "
      f"95% CI = [{np.nanpercentile(r2_boot, 2.5):+.3f}, "
      f"{np.nanpercentile(r2_boot, 97.5):+.3f}]")


# ============================================================
# Pairwise combination KW test
# ============================================================
print("\n" + "=" * 70)
print("Pairwise combination KW test")
print("=" * 70)


def single_site_kw(site, matrix, energy, min_group=3):
    col = matrix[:, site - 1]
    groups = [energy[col == aa] for aa in set(col)
              if np.sum(col == aa) >= min_group]
    if len(groups) < 2:
        return np.nan
    try:
        _, p = kruskal(*groups)
        return p
    except Exception:
        return np.nan


def combined_kw(site_i, site_j, matrix, energy, min_group=3):
    col_i = matrix[:, site_i - 1]
    col_j = matrix[:, site_j - 1]
    combos = np.array([f"{a}_{b}" for a, b in zip(col_i, col_j)])
    groups = [energy[combos == c] for c in set(combos)
              if np.sum(combos == c) >= min_group]
    if len(groups) < 2:
        return np.nan, 0
    try:
        _, p = kruskal(*groups)
        return p, len(groups)
    except Exception:
        return np.nan, 0


single_kw = {s: single_site_kw(s, matrix, energy) for s in CANDIDATE_SITES}

kw_rows = []
for si, sj in combinations(CANDIDATE_SITES, 2):
    p_comb, n_groups = combined_kw(si, sj, matrix, energy)
    p_i = single_kw.get(si, np.nan)
    p_j = single_kw.get(sj, np.nan)
    best_single = np.nanmin([p_i, p_j]) if not (np.isnan(p_i) and np.isnan(p_j)) else np.nan
    improvement = best_single - p_comb if not np.isnan(best_single) else np.nan
    kw_rows.append({
        "Site_i": si, "Site_j": sj,
        "KW_p_combined": p_comb,
        "N_Valid_Combos": n_groups,
        "KW_p_site_i": p_i,
        "KW_p_site_j": p_j,
        "Best_Single_p": best_single,
        "Improvement": improvement,
    })

kw_df = pd.DataFrame(kw_rows).sort_values("KW_p_combined").reset_index(drop=True)
kw_df.to_csv(OUTPUT_DIR / "combination_kw.csv", index=False)
print(kw_df.to_string(index=False))


# ============================================================
# Plots
# ============================================================
print("\nGenerating plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

names = list(model_results.keys())
r2_means = [model_results[n]["CV_R2_mean"] for n in names]
r2_stds = [model_results[n]["CV_R2_std"] for n in names]
colors = ["red" if r > 0 else "steelblue" for r in r2_means]
axes[0].barh(names, r2_means, xerr=r2_stds, color=colors, capsize=3)
axes[0].axvline(0, color="black", linestyle="--")
axes[0].set_xlabel("CV R²")
axes[0].set_title("Model performance (nested CV)")

rng_plot = np.random.default_rng(RANDOM_STATE)
null_plot = []
for i in range(N_PERMUTATION):
    y_perm = rng_plot.permutation(energy)
    gs_plot = GridSearchCV(
        models["XGBoost"]["estimator"], models["XGBoost"]["param_grid"],
        cv=inner_cv, scoring="r2", n_jobs=-1, error_score="raise"
    )
    sc = cross_val_score(gs_plot, X, y_perm, cv=outer_cv, scoring="r2")
    null_plot.append(sc.mean())
axes[1].hist(null_plot, bins=30, alpha=0.7, color="steelblue", label="Null (permuted)")
axes[1].axvline(perm_results["XGBoost"]["Observed_R2"], color="red",
                linestyle="--", label=f"Observed ({perm_results['XGBoost']['Observed_R2']:.3f})")
axes[1].set_xlabel("CV R²")
axes[1].set_title("Permutation test (XGBoost)")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(site_inter_df, annot=True, fmt=".2f", cmap="rocket_r",
            ax=axes[0], cbar_kws={"label": "Normalized interaction"})
axes[0].set_title("Site-level SHAP interaction")

ss = site_stability.sort_values("Importance_mean")
axes[1].barh(ss["Site"].astype(str), ss["Importance_mean"],
             xerr=ss["Importance_std"], color="steelblue", capsize=3)
axes[1].set_xlabel("Bootstrap importance")
axes[1].set_title(f"Site importance stability (n={N_BOOTSTRAP})")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_interaction_heatmap.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(8, 6))
x = np.arange(len(CANDIDATE_SITES))
for b in range(min(200, N_BOOTSTRAP)):
    ax.plot(x, site_importance_boot[b], alpha=0.05, color="steelblue")
ax.plot(x, site_importance_boot.mean(axis=0), "o-", color="red",
        linewidth=2, markersize=8, label="Mean")
ax.set_xticks(x)
ax.set_xticklabels([f"Site{s}" for s in CANDIDATE_SITES])
ax.set_ylabel("Importance")
ax.set_title(f"Bootstrap site importance (n={N_BOOTSTRAP})")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "bootstrap_stability.png", dpi=300)
plt.close()


# ============================================================
# Report
# ============================================================
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 3: Combination Site Analysis\n")
    f.write("=" * 70 + "\n\n")

    f.write("Candidate site selection (auto from STEP 2.5):\n")
    f.write("-" * 70 + "\n")
    f.write(f"  Source file     : {STEP25_FILE}\n")
    f.write(f"  FDR threshold   : {FDR_THRESHOLD}\n")
    f.write(f"  Rank threshold  : {TOP_RANK_THRESHOLD} (AA_identity)\n")
    f.write(f"  Selected sites  : {CANDIDATE_SITES}\n")
    f.write("  Per-site reason:\n")
    for s in CANDIDATE_SITES:
        f.write(f"    Site {s:>4d}  ←  {', '.join(SITE_REASONS.get(s, []))}\n")
    f.write("\n")

    f.write(f"Features: {len(feature_names)} "
            f"({len(CANDIDATE_SITES)} sites × 3 properties)\n")
    f.write(f"Samples: {n_seqs}\n\n")

    f.write("Model performance (nested 5-fold CV):\n")
    f.write("-" * 70 + "\n")
    f.write(perf_df.to_string())
    f.write("\n\n")

    f.write(f"Permutation test ({N_PERMUTATION} permutations):\n")
    f.write("-" * 70 + "\n")
    f.write(perm_df.to_string())
    f.write("\n\n")

    f.write("Site-level SHAP interaction (normalized):\n")
    f.write("-" * 70 + "\n")
    f.write(site_inter_df.to_string())
    f.write("\n\n")

    f.write(f"Bootstrap stability ({N_BOOTSTRAP} iterations):\n")
    f.write("-" * 70 + "\n")
    f.write(site_stability.to_string(index=False))
    f.write("\n\n")

    f.write("Pairwise combination KW test:\n")
    f.write("-" * 70 + "\n")
    f.write(kw_df.to_string(index=False))

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
