#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STEP 3 (Fast Version): Quick evaluation without nested CV in permutation
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step3_combination_fast"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"
ENERGY_FILE = Path("input") / "binding_energy_high_identity.csv"
CANDIDATE_SITES = [173, 109, 12, 180]

RANDOM_STATE = 42
N_PERMUTATION = 50  # 从 200 降到 50
N_BOOTSTRAP = 100   # 从 500 降到 100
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
df_e = df_e.set_index("GST_ID")["Binding_Energy"]
energy = df_e.reindex(ids).values.astype(float)

# 特征
feature_names, X_cols = [], []
for site in CANDIDATE_SITES:
    col = matrix[:, site - 1]
    valid = [a for a in col if a in STANDARD_AA]
    consensus = Counter(valid).most_common(1)[0][0]
    aa_clean = [a if a in STANDARD_AA else consensus for a in col]
    hydro = np.array([HYDROPHOBICITY[a] for a in aa_clean])
    vol = np.array([VOLUME[a] for a in aa_clean])
    charge = np.array([CHARGE.get(a, 0) for a in aa_clean])
    X_cols.extend([hydro, vol, charge])
    feature_names.extend([f"Site{site}_Hyd", f"Site{site}_Vol", f"Site{site}_Chg"])
X = np.column_stack(X_cols)
X_scaled = StandardScaler().fit_transform(X)

# 固定超参数，不做 GridSearch
models = {
    "Ridge": (Ridge(alpha=1.0), True),
    "ElasticNet": (ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000), True),
    "XGBoost": (xgb.XGBRegressor(n_estimators=50, max_depth=2, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8,
                                  reg_alpha=1.0, reg_lambda=2.0,
                                  random_state=RANDOM_STATE, verbosity=0), False),
}

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("=" * 70)
print("Fast Step 3: fixed hyperparameters, no nested CV in permutation")
print("=" * 70)

model_results = {}
for name, (m, use_scaled) in models.items():
    X_use = X_scaled if use_scaled else X
    scores = cross_val_score(m, X_use, energy, cv=cv, scoring="r2")
    model_results[name] = {"CV_R2_mean": scores.mean(), "CV_R2_std": scores.std()}
    print(f"  {name:12s}: R² = {scores.mean():+.3f} ± {scores.std():.3f}")

print(f"\nPermutation test ({N_PERMUTATION} permutations, fixed hyperparams)")
print("-" * 70)
rng = np.random.default_rng(RANDOM_STATE)
for name, (m, use_scaled) in models.items():
    X_use = X_scaled if use_scaled else X
    observed = model_results[name]["CV_R2_mean"]
    null = []
    for i in range(N_PERMUTATION):
        y_perm = rng.permutation(energy)
        null.append(cross_val_score(m, X_use, y_perm, cv=cv, scoring="r2").mean())
    null = np.array(null)
    p = (np.sum(null >= observed) + 1) / (N_PERMUTATION + 1)
    print(f"  {name:12s}: obs={observed:+.3f}, null={null.mean():+.3f}, p={p:.4f}")

# 组合 KW 检验
print("\n" + "=" * 70)
print("Pairwise combination KW")
print("=" * 70)
def s_kw(site):
    col = matrix[:, site - 1]
    groups = [energy[col == a] for a in set(col) if np.sum(col == a) >= 3]
    if len(groups) < 2: return np.nan
    try: return kruskal(*groups)[1]
    except: return np.nan

def c_kw(si, sj):
    ci = matrix[:, si - 1]; cj = matrix[:, sj - 1]
    combos = np.array([f"{a}_{b}" for a, b in zip(ci, cj)])
    groups = [energy[combos == c] for c in set(combos) if np.sum(combos == c) >= 3]
    if len(groups) < 2: return np.nan, 0
    try: return kruskal(*groups)[1], len(groups)
    except: return np.nan, 0

single = {s: s_kw(s) for s in CANDIDATE_SITES}
rows = []
for si, sj in combinations(CANDIDATE_SITES, 2):
    pc, ng = c_kw(si, sj)
    bs = np.nanmin([single[si], single[sj]])
    imp = bs - pc if not np.isnan(bs) else np.nan
    rows.append({"Site_i": si, "Site_j": sj, "KW_p_comb": pc, "N_combos": ng,
                 "p_single_i": single[si], "p_single_j": single[sj],
                 "Best_single": bs, "Improvement": imp})
kw_df = pd.DataFrame(rows).sort_values("KW_p_comb")
kw_df.to_csv(OUTPUT_DIR / "combination_kw.csv", index=False)
print(kw_df.to_string(index=False))

print(f"\nSaved: {OUTPUT_DIR}")
