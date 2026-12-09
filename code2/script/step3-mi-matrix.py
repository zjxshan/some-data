#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
STEP 3.1 - Optimized Pairwise MI
============================================================
Vectorized permutation + contingency-table MI.
Outputs Louvain-ready edge list.
"""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# Config
# ============================================================
RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step3_mi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"

# 花青素 8 Å pocket residues（8AGQ numbering）
POCKET_8A = set()
POCKET_8A.update(range(7, 17))
POCKET_8A.update(range(32, 39))
POCKET_8A.update([40, 41])
POCKET_8A.update([53, 54, 55])
POCKET_8A.update([67, 68])
POCKET_8A.update([103, 104])
POCKET_8A.update(range(107, 122))
POCKET_8A.update([123, 124])
POCKET_8A.update([168, 169])
POCKET_8A.update(range(171, 177))
POCKET_8A.update([179, 180])

MIN_NON_GAP_FRACTION = 0.80
MIN_SEQ_DISTANCE = 5
N_PERMUTATIONS = 1000
RANDOM_STATE = 42
FDR_ALPHA = 0.10
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


# ============================================================
# FASTA reader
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


# ============================================================
# Fast MI from contingency table
# ============================================================
def mi_from_counts(counts, n):
    """counts: (K, L) integer table. Returns MI in nats."""
    p_ij = counts / n
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratio = np.log(p_ij / (p_i * p_j))
    log_ratio = np.where(np.isfinite(log_ratio), log_ratio, 0.0)
    return float((p_ij * log_ratio).sum())


def batch_permutation_mi(X_rel, Y_rel, K, L, perm_idx):
    """
    X_rel, Y_rel: (n,) int arrays with codes 0..K-1 and 0..L-1
    perm_idx: (n_perm, n) permutation indices
    Returns: (n_perm,) array of MI values
    """
    n = len(X_rel)
    n_perm = perm_idx.shape[0]

    # Y_perm_all: (n_perm, n)
    Y_perm_all = Y_rel[perm_idx]

    # Joint index: X_rel * L + Y_perm
    joint_all = X_rel[None, :] * L + Y_perm_all  # (n_perm, n)

    # Batch bincount across permutations
    offsets = (np.arange(n_perm) * (K * L))[:, None]
    flat = (joint_all + offsets).ravel()
    counts_all = np.bincount(flat, minlength=n_perm * K * L).reshape(n_perm, K, L)

    # Vectorized MI
    p_ij = counts_all / n
    p_i = p_ij.sum(axis=2, keepdims=True)
    p_j = p_ij.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratio = np.log(p_ij / (p_i * p_j))
    log_ratio = np.where(np.isfinite(log_ratio), log_ratio, 0.0)
    return (p_ij * log_ratio).sum(axis=(1, 2))


# ============================================================
# Main
# ============================================================
print("=" * 70)
print("STEP 3.1 - Optimized Pairwise MI")
print("=" * 70)

ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
keep = [i for i, s in enumerate(ids_all) if s not in {"8AGQ", "GST-36"}]
ids = [ids_all[i] for i in keep]
seqs = [seqs_all[i] for i in keep]
matrix = np.array([list(s) for s in seqs])
n_seqs, n_sites = matrix.shape
print(f"Sequences: {n_seqs}")

# --- Select pocket variable sites ---
pocket_sites = sorted([s for s in POCKET_8A if 1 <= s <= n_sites])
valid_sites = []
for site in pocket_sites:
    col = matrix[:, site - 1]
    non_gap = np.mean(col != "-")
    if non_gap < MIN_NON_GAP_FRACTION:
        continue
    unique = set(col[col != "-"]) & STANDARD_AA
    if len(unique) < 2:
        continue
    valid_sites.append(site)

n_var = len(valid_sites)
print(f"Pocket 8Å sites: {len(pocket_sites)}")
print(f"Valid variable sites: {n_var}")
print(f"Site list: {valid_sites}")

# --- Precompute integer codes for each site ---
# site_codes[k] = (codes (n_seqs,), valid_mask (n_seqs,), K)
site_codes = []
for site in valid_sites:
    col = matrix[:, site - 1]
    valid_mask = np.array([aa in STANDARD_AA for aa in col])
    valid_aa = col[valid_mask]
    unique_vals = np.unique(valid_aa)
    codes = np.full(n_seqs, -1, dtype=int)
    codes[valid_mask] = np.searchsorted(unique_vals, valid_aa)
    site_codes.append((codes, valid_mask, len(unique_vals)))

# --- Pre-generate permutation indices (n_perm × n_seqs) ---
rng = np.random.default_rng(RANDOM_STATE)
print(f"\nPre-generating {N_PERMUTATIONS} permutation indices...")
perm_indices_all = np.array(
    [rng.permutation(n_seqs) for _ in range(N_PERMUTATIONS)]
)

# --- Compute MI for all pairs ---
n_pairs = n_var * (n_var - 1) // 2
print(f"Computing MI for {n_pairs} pairs...")

mi_matrix = np.zeros((n_var, n_var))
p_matrix = np.ones((n_var, n_var))
n_valid_matrix = np.zeros((n_var, n_var), dtype=int)
pairs_list = []

for i in range(n_var):
    X_codes_full, X_valid_full, K = site_codes[i]
    for j in range(i + 1, n_var):
        Y_codes_full, Y_valid_full, L = site_codes[j]

        mask = X_valid_full & Y_valid_full
        n_ok = mask.sum()
        if n_ok < 10:
            continue

        # Subset to valid samples
        X_rel = X_codes_full[mask]
        Y_rel = Y_codes_full[mask]

        if len(np.unique(X_rel)) < 2 or len(np.unique(Y_rel)) < 2:
            continue

        # Observed contingency
        joint = X_rel * L + Y_rel
        counts_obs = np.bincount(joint, minlength=K * L).reshape(K, L)
        mi_obs = mi_from_counts(counts_obs, n_ok)

        # Permutation indices for valid samples: mask out invalid positions
        # Simply restrict perm_indices_all to valid positions
        valid_positions = np.where(mask)[0]
        # 用固定 permutations 作用在 valid_positions 上
        perm_idx = np.argsort(perm_indices_all, axis=1)  # 保证是 0..n_seqs-1 的排列
        # 提取 valid 位置对应的相对索引
        # 更简单：生成对 n_ok 的独立 permutation
        perm_idx = np.array([rng.permutation(n_ok) for _ in range(N_PERMUTATIONS)])

        mi_null = batch_permutation_mi(X_rel, Y_rel, K, L, perm_idx)
        p_emp = (np.sum(mi_null >= mi_obs) + 1) / (N_PERMUTATIONS + 1)

        mi_matrix[i, j] = mi_obs
        mi_matrix[j, i] = mi_obs
        p_matrix[i, j] = p_emp
        p_matrix[j, i] = p_emp
        n_valid_matrix[i, j] = n_ok
        n_valid_matrix[j, i] = n_ok

        pairs_list.append({
            "Site_i": valid_sites[i],
            "Site_j": valid_sites[j],
            "MI": mi_obs,
            "P_empirical": p_emp,
            "N_Valid": n_ok,
            "Seq_Distance": abs(valid_sites[i] - valid_sites[j]),
        })

pairs_df = pd.DataFrame(pairs_list)

# --- FDR on FULL family ---
print(f"\nTotal pairs computed: {len(pairs_df)}")
print("BH-FDR over full family...")
reject, p_adj, _, _ = multipletests(
    pairs_df["P_empirical"], alpha=FDR_ALPHA, method="fdr_bh"
)
pairs_df["P_FDR"] = p_adj
pairs_df["Significant"] = reject
pairs_df = pairs_df.sort_values("MI", ascending=False).reset_index(drop=True)

# --- Network edges (distance filtered) ---
network_edges = pairs_df[pairs_df["Seq_Distance"] >= MIN_SEQ_DISTANCE].copy()
network_edges_sig = network_edges[network_edges["Significant"]].copy()

# --- Save ---
site_labels = [f"Site{s}" for s in valid_sites]
pd.DataFrame(mi_matrix, index=site_labels, columns=site_labels).to_csv(
    OUTPUT_DIR / "mi_matrix.csv"
)
pd.DataFrame(p_matrix, index=site_labels, columns=site_labels).to_csv(
    OUTPUT_DIR / "mi_pvalue_matrix.csv"
)
pairs_df.to_csv(OUTPUT_DIR / "mi_pairs_all.csv", index=False)
network_edges.to_csv(OUTPUT_DIR / "network_edges.csv", index=False)
network_edges_sig.to_csv(OUTPUT_DIR / "network_edges_significant.csv", index=False)

# Louvain edge list
edge_list = network_edges_sig[["Site_i", "Site_j", "MI", "P_FDR"]].copy()
edge_list.columns = ["source", "target", "weight", "q_value"]
edge_list.to_csv(OUTPUT_DIR / "louvain_edge_list.csv", index=False)

# --- Console ---
print(f"\nFDR significant pairs (full family): {pairs_df['Significant'].sum()}")
print(f"Distance-filtered edges (>= {MIN_SEQ_DISTANCE}): {len(network_edges)}")
print(f"Distance-filtered + FDR significant: {len(network_edges_sig)}")

print("\nTop 20 pairs by MI (all):")
print(pairs_df[["Site_i", "Site_j", "MI", "P_empirical", "P_FDR", "Seq_Distance"]].head(20).to_string(index=False))

if len(network_edges_sig) > 0:
    print("\nSignificant distant pairs (network edges):")
    print(network_edges_sig[["Site_i", "Site_j", "MI", "P_FDR", "Seq_Distance"]].to_string(index=False))

# --- Plots ---
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
sns.heatmap(pd.DataFrame(mi_matrix, index=site_labels, columns=site_labels),
            cmap="viridis", square=True, ax=axes[0],
            cbar_kws={"label": "MI (nats)"})
axes[0].set_title(f"Pairwise MI Matrix ({n_var} sites)")

scatter = axes[1].scatter(
    pairs_df["Seq_Distance"], pairs_df["MI"],
    c=-np.log10(pairs_df["P_empirical"] + 1e-10),
    cmap="viridis", s=25, alpha=0.5, edgecolor="black", linewidth=0.3
)
axes[1].axvline(MIN_SEQ_DISTANCE, color="red", linestyle="--", alpha=0.6,
                label=f"Min distance = {MIN_SEQ_DISTANCE}")
plt.colorbar(scatter, ax=axes[1], label="-log10(p)")
axes[1].set_xlabel("Sequence distance")
axes[1].set_ylabel("MI (nats)")
axes[1].set_title("MI vs Sequence Distance")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "mi_overview.png", dpi=300)
plt.close()

# --- Report ---
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 3.1 - Optimized Pairwise MI\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Sequences: {n_seqs}\n")
    f.write(f"Valid variable sites: {n_var}\n")
    f.write(f"Site list: {valid_sites}\n\n")
    f.write(f"Total pairs computed: {len(pairs_df)}\n")
    f.write(f"Permutations per pair: {N_PERMUTATIONS}\n")
    f.write(f"FDR alpha: {FDR_ALPHA}\n")
    f.write(f"FDR significant (full family): {pairs_df['Significant'].sum()}\n")
    f.write(f"Distance filter: Seq_Distance >= {MIN_SEQ_DISTANCE}\n")
    f.write(f"Network edges (distant + significant): {len(network_edges_sig)}\n\n")
    f.write("Top 30 pairs by MI:\n")
    f.write("-" * 70 + "\n")
    f.write(pairs_df[["Site_i", "Site_j", "MI", "P_empirical", "P_FDR", "Seq_Distance"]].head(30).to_string(index=False))

print(f"\nOutput: {OUTPUT_DIR}")
