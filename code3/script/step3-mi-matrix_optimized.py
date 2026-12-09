#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
STEP 3.1 - Optimized Pairwise MI (Long-range only)
============================================================
修正：
  - 距离预过滤在 MI 计算前完成
  - FDR family 只包含长程对
  - 同时保留 full 版本用于诊断对照

Vectorized permutation + contingency-table MI.
Outputs Louvain-ready edge list.
"""

from pathlib import Path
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

    Y_perm_all = Y_rel[perm_idx]                       # (n_perm, n)
    joint_all = X_rel[None, :] * L + Y_perm_all        # (n_perm, n)

    offsets = (np.arange(n_perm) * (K * L))[:, None]
    flat = (joint_all + offsets).ravel()
    counts_all = np.bincount(flat, minlength=n_perm * K * L).reshape(n_perm, K, L)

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
print("STEP 3.1 - Optimized Pairwise MI (Long-range only)")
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

# --- Precompute integer codes ---
site_codes = []
for site in valid_sites:
    col = matrix[:, site - 1]
    valid_mask = np.array([aa in STANDARD_AA for aa in col])
    valid_aa = col[valid_mask]
    unique_vals = np.unique(valid_aa)
    codes = np.full(n_seqs, -1, dtype=int)
    codes[valid_mask] = np.searchsorted(unique_vals, valid_aa)
    site_codes.append((codes, valid_mask, len(unique_vals)))

# --- Pre-generate permutation indices ---
rng = np.random.default_rng(RANDOM_STATE)

# ============================================================
# Step 1: 全配对计算（用于诊断对照）
# ============================================================
print("\n" + "=" * 70)
print("PART A: Full pair calculation (diagnostic)")
print("=" * 70)

all_pairs = [(i, j) for i in range(n_var) for j in range(i + 1, n_var)]
print(f"Total possible pairs: {len(all_pairs)}")

full_records = []
for i, j in all_pairs:
    X_codes_full, X_valid_full, K = site_codes[i]
    Y_codes_full, Y_valid_full, L = site_codes[j]

    mask = X_valid_full & Y_valid_full
    n_ok = mask.sum()
    if n_ok < 10:
        continue

    X_rel = X_codes_full[mask]
    Y_rel = Y_codes_full[mask]
    if len(np.unique(X_rel)) < 2 or len(np.unique(Y_rel)) < 2:
        continue

    joint = X_rel * L + Y_rel
    counts_obs = np.bincount(joint, minlength=K * L).reshape(K, L)
    mi_obs = mi_from_counts(counts_obs, n_ok)

    perm_idx = np.array([rng.permutation(n_ok) for _ in range(N_PERMUTATIONS)])
    mi_null = batch_permutation_mi(X_rel, Y_rel, K, L, perm_idx)
    p_emp = (np.sum(mi_null >= mi_obs) + 1) / (N_PERMUTATIONS + 1)

    full_records.append({
        "Site_i": valid_sites[i],
        "Site_j": valid_sites[j],
        "MI": mi_obs,
        "P_empirical": p_emp,
        "N_Valid": n_ok,
        "Seq_Distance": abs(valid_sites[i] - valid_sites[j]),
    })

full_df = pd.DataFrame(full_records)
reject_full, p_adj_full, _, _ = multipletests(
    full_df["P_empirical"], alpha=FDR_ALPHA, method="fdr_bh"
)
full_df["P_FDR"] = p_adj_full
full_df["Significant"] = reject_full
full_df = full_df.sort_values("MI", ascending=False).reset_index(drop=True)
full_df.to_csv(OUTPUT_DIR / "mi_pairs_full.csv", index=False)

# 诊断：近邻 vs 长程 MI 分布
near_pairs = full_df[full_df["Seq_Distance"] < MIN_SEQ_DISTANCE]
far_pairs = full_df[full_df["Seq_Distance"] >= MIN_SEQ_DISTANCE]

print(f"\nFull pairs computed: {len(full_df)}")
print(f"  Near pairs (dist < {MIN_SEQ_DISTANCE}): {len(near_pairs)}")
print(f"    Median MI: {near_pairs['MI'].median():.4f}")
print(f"    Mean MI:   {near_pairs['MI'].mean():.4f}")
print(f"  Far pairs (dist >= {MIN_SEQ_DISTANCE}): {len(far_pairs)}")
print(f"    Median MI: {far_pairs['MI'].median():.4f}")
print(f"    Mean MI:   {far_pairs['MI'].mean():.4f}")

# 诊断图：近邻 vs 长程 MI 分布
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(near_pairs["MI"], bins=30, alpha=0.6, label=f"Near (dist < {MIN_SEQ_DISTANCE})",
        color="orange", density=True)
ax.hist(far_pairs["MI"], bins=30, alpha=0.6, label=f"Far (dist >= {MIN_SEQ_DISTANCE})",
        color="steelblue", density=True)
ax.set_xlabel("MI (nats)")
ax.set_ylabel("Density")
ax.set_title("MI distribution: Near vs Long-range pairs")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "mi_near_vs_far.png", dpi=300)
plt.close()

# ============================================================
# Step 2: 只对长程对做正式分析
# ============================================================
print("\n" + "=" * 70)
print("PART B: Long-range pairs only (main analysis)")
print("=" * 70)

long_range_pairs = [
    (i, j) for (i, j) in all_pairs
    if abs(valid_sites[i] - valid_sites[j]) >= MIN_SEQ_DISTANCE
]
print(f"Skipped (dist < {MIN_SEQ_DISTANCE}): {len(all_pairs) - len(long_range_pairs)}")
print(f"Computing MI for {len(long_range_pairs)} long-range pairs...")

mi_matrix = np.zeros((n_var, n_var))
p_matrix = np.ones((n_var, n_var))
n_valid_matrix = np.zeros((n_var, n_var), dtype=int)
pairs_list = []

for i, j in long_range_pairs:
    X_codes_full, X_valid_full, K = site_codes[i]
    Y_codes_full, Y_valid_full, L = site_codes[j]

    mask = X_valid_full & Y_valid_full
    n_ok = mask.sum()
    if n_ok < 10:
        continue

    X_rel = X_codes_full[mask]
    Y_rel = Y_codes_full[mask]
    if len(np.unique(X_rel)) < 2 or len(np.unique(Y_rel)) < 2:
        continue

    joint = X_rel * L + Y_rel
    counts_obs = np.bincount(joint, minlength=K * L).reshape(K, L)
    mi_obs = mi_from_counts(counts_obs, n_ok)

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
print(f"\nLong-range pairs computed: {len(pairs_df)}")

# FDR only over long-range family
reject, p_adj, _, _ = multipletests(
    pairs_df["P_empirical"], alpha=FDR_ALPHA, method="fdr_bh"
)
pairs_df["P_FDR"] = p_adj
pairs_df["Significant"] = reject
pairs_df = pairs_df.sort_values("MI", ascending=False).reset_index(drop=True)

# ============================================================
# Save
# ============================================================
site_labels = [f"Site{s}" for s in valid_sites]
pd.DataFrame(mi_matrix, index=site_labels, columns=site_labels).to_csv(
    OUTPUT_DIR / "mi_matrix.csv"
)
pd.DataFrame(p_matrix, index=site_labels, columns=site_labels).to_csv(
    OUTPUT_DIR / "mi_pvalue_matrix.csv"
)
pairs_df.to_csv(OUTPUT_DIR / "mi_pairs_longrange.csv", index=False)

network_edges = pairs_df.copy()
network_edges_sig = pairs_df[pairs_df["Significant"]].copy()
network_edges_sig.to_csv(OUTPUT_DIR / "network_edges_significant.csv", index=False)

# Louvain edge list
edge_list = network_edges_sig[["Site_i", "Site_j", "MI", "P_FDR"]].copy()
edge_list.columns = ["source", "target", "weight", "q_value"]
edge_list.to_csv(OUTPUT_DIR / "louvain_edge_list.csv", index=False)

# ============================================================
# Console summary
# ============================================================
print(f"\nFDR significant (long-range family): {pairs_df['Significant'].sum()}/{len(pairs_df)}")
print(f"Network edges saved: {len(network_edges_sig)}")

print("\nTop 20 long-range pairs by MI:")
cols = ["Site_i", "Site_j", "MI", "P_empirical", "P_FDR", "Seq_Distance"]
print(pairs_df[cols].head(20).to_string(index=False))

if len(network_edges_sig) > 0:
    print(f"\nAll significant long-range edges: {len(network_edges_sig)}")
    print(network_edges_sig[cols].head(30).to_string(index=False))

# ============================================================
# Plots
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

sns.heatmap(pd.DataFrame(mi_matrix, index=site_labels, columns=site_labels),
            cmap="viridis", square=True, ax=axes[0],
            cbar_kws={"label": "MI (nats)"})
axes[0].set_title(f"Pairwise MI Matrix - long-range only ({n_var} sites)")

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
axes[1].set_title("MI vs Sequence Distance (long-range)")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "mi_overview.png", dpi=300)
plt.close()

# ============================================================
# Report
# ============================================================
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 3.1 - Optimized Pairwise MI (Long-range only)\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Sequences: {n_seqs}\n")
    f.write(f"Valid variable sites: {n_var}\n")
    f.write(f"Site list: {valid_sites}\n\n")

    f.write("Diagnostic: near vs far MI distribution\n")
    f.write("-" * 70 + "\n")
    f.write(f"  Near pairs (dist < {MIN_SEQ_DISTANCE}): {len(near_pairs)}\n")
    f.write(f"    Median MI: {near_pairs['MI'].median():.4f}, Mean MI: {near_pairs['MI'].mean():.4f}\n")
    f.write(f"  Far pairs (dist >= {MIN_SEQ_DISTANCE}): {len(far_pairs)}\n")
    f.write(f"    Median MI: {far_pairs['MI'].median():.4f}, Mean MI: {far_pairs['MI'].mean():.4f}\n\n")

    f.write("Main analysis (long-range only)\n")
    f.write("-" * 70 + "\n")
    f.write(f"All possible pairs: {len(all_pairs)}\n")
    f.write(f"Skipped (dist < {MIN_SEQ_DISTANCE}): {len(all_pairs) - len(long_range_pairs)}\n")
    f.write(f"Long-range pairs computed: {len(pairs_df)}\n")
    f.write(f"Permutations per pair: {N_PERMUTATIONS}\n")
    f.write(f"FDR alpha: {FDR_ALPHA}\n")
    f.write(f"FDR significant: {pairs_df['Significant'].sum()} / {len(pairs_df)}\n")
    f.write(f"Network edges saved: {len(network_edges_sig)}\n\n")

    f.write("Top 30 long-range pairs by MI:\n")
    f.write("-" * 70 + "\n")
    f.write(pairs_df[cols].head(30).to_string(index=False))

print(f"\nOutput: {OUTPUT_DIR}")
