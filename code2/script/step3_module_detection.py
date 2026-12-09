#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
STEP 3.2 - Module Detection
============================================================
Framework:
    Significant MI network
              │
      ┌───────┴───────┐
      ↓               ↓
   Louvain      Hierarchical
      │               │
      └───────┬───────┘
              ↓
       Consensus module
              │
              ↓
      Bootstrap stability
              │
              ↓
      Stable consensus module

Input:
    results/step3_mi/louvain_edge_list.csv   (174 significant edges)
    results/step3_mi/mi_matrix.csv           (39x39 MI matrix)
    results/core_high_identity.fasta         (28 sequences)

Output:
    results/step3_module/
        louvain_res0.5.csv, res1.0, res1.5, res2.0
        hierarchical_modules.csv
        bootstrap_pair_freq.csv
        consensus_modules.csv
        consensus_stable_modules.csv
        module_network.png
        report.txt
============================================================
"""

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# Config
# ============================================================
RESULTS_DIR = Path("results")
MI_DIR = RESULTS_DIR / "step3_mi"
OUTPUT_DIR = RESULTS_DIR / "step3_module"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"
EDGE_FILE = MI_DIR / "louvain_edge_list.csv"
MI_MATRIX_FILE = MI_DIR / "mi_matrix.csv"

MIN_NON_GAP_FRACTION = 0.80
MIN_SEQ_DISTANCE = 5
RANDOM_STATE = 42
N_BOOTSTRAP = 500
LOUVAIN_RESOLUTIONS = [0.5, 1.0, 1.5, 2.0]
BOOTSTRAP_STABILITY_THRESHOLD = 0.70
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


# ============================================================
# FASTA reader & encoding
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


def mi_from_counts(counts, n):
    p_ij = counts / n
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratio = np.log(p_ij / (p_i * p_j))
    log_ratio = np.where(np.isfinite(log_ratio), log_ratio, 0.0)
    return float((p_ij * log_ratio).sum())


def encode_site(col):
    """返回 (codes, valid_mask, K)。codes 是 int，valid_mask 标记标准氨基酸位置。"""
    valid_mask = np.array([aa in STANDARD_AA for aa in col])
    valid_aa = col[valid_mask]
    unique_vals = np.unique(valid_aa)
    codes = np.full(len(col), -1, dtype=int)
    codes[valid_mask] = np.searchsorted(unique_vals, valid_aa)
    return codes, valid_mask, len(unique_vals)


def compute_mi_pair(X_codes, X_mask, K, Y_codes, Y_mask, L):
    """在有效样本上计算 MI（点估计，不置换）"""
    mask = X_mask & Y_mask
    if mask.sum() < 10:
        return np.nan
    X_rel = X_codes[mask]
    Y_rel = Y_codes[mask]
    if len(np.unique(X_rel)) < 2 or len(np.unique(Y_rel)) < 2:
        return np.nan
    joint = X_rel * L + Y_rel
    counts = np.bincount(joint, minlength=K * L).reshape(K, L)
    return mi_from_counts(counts, mask.sum())


# ============================================================
# Load
# ============================================================
print("=" * 70)
print("STEP 3.2 - Module Detection")
print("=" * 70)

# Edge list
edges_df = pd.read_csv(EDGE_FILE)
print(f"Loaded {len(edges_df)} significant edges")

# MI matrix
mi_df = pd.read_csv(MI_MATRIX_FILE, index_col=0)
sites = [int(s.replace("Site", "")) for s in mi_df.index]
n_var = len(sites)
print(f"Sites: {n_var}")

# FASTA
ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
keep = [i for i, s in enumerate(ids_all) if s not in {"8AGQ", "GST-36"}]
ids = [ids_all[i] for i in keep]
seqs = [seqs_all[i] for i in keep]
matrix = np.array([list(s) for s in seqs])
n_seqs = len(ids)
print(f"Sequences: {n_seqs}")

# Encode all sites once
site_codes = {}
for site in sites:
    col = matrix[:, site - 1]
    codes, mask, K = encode_site(col)
    site_codes[site] = (codes, mask, K)


# ============================================================
# 1. Louvain multi-resolution
# ============================================================
print("\n" + "=" * 70)
print("[1/4] Louvain community detection")
print("=" * 70)

# 构建 networkx graph
G = nx.Graph()
for _, row in edges_df.iterrows():
    G.add_edge(int(row["source"]), int(row["target"]),
               weight=float(row["weight"]), q=float(row["q_value"]))

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

louvain_results = {}
for res in LOUVAIN_RESOLUTIONS:
    communities = louvain_communities(G, weight="weight", resolution=res,
                                       seed=RANDOM_STATE)
    partition = {}
    for mod_id, comm in enumerate(communities):
        for node in comm:
            partition[node] = mod_id
    mod_q = modularity(G, communities, weight="weight")
    louvain_results[res] = {
        "partition": partition,
        "communities": communities,
        "n_modules": len(communities),
        "modularity": mod_q,
    }
    print(f"  Resolution {res:>4}: {len(communities):>2} modules, "
          f"modularity = {mod_q:.4f}")

# 保存每个分辨率的模块分配
for res, info in louvain_results.items():
    df = pd.DataFrame([
        {"Site": node, "Module": info["partition"][node]}
        for node in sorted(G.nodes())
    ]).sort_values("Module")
    df.to_csv(OUTPUT_DIR / f"louvain_res{res}.csv", index=False)


# ============================================================
# 2. Hierarchical clustering
# ============================================================
print("\n" + "=" * 70)
print("[2/4] Hierarchical clustering")
print("=" * 70)

# 用 MI 矩阵的距离：D = max_MI - MI
mi_values = mi_df.values.copy()
np.fill_diagonal(mi_values, np.nanmax(mi_values))  # 对角线设为最大 MI（即最小距离）
max_mi = np.nanmax(mi_values)
D = max_mi - mi_values
np.fill_diagonal(D, 0)  # 自己到自己的距离为 0

# 对称化
D = (D + D.T) / 2

# condensed
D_cond = squareform(D, checks=False)
Z = linkage(D_cond, method="average")

# 用不同模块数切分
hier_results = {}
# 让层次聚类的模块数与 Louvain res=1.0 对齐，便于对比
target_n = louvain_results[1.0]["n_modules"]
for n_clust in sorted(set([target_n - 1, target_n, target_n + 1, 3, 4, 5])):
    if n_clust < 2:
        continue
    labels = fcluster(Z, t=n_clust, criterion="maxclust")
    hier_results[n_clust] = dict(zip(sites, labels))
    print(f"  n_clusters = {n_clust}: OK")

# 保存对齐的层次聚类结果
hier_target_labels = hier_results[target_n]
pd.DataFrame([
    {"Site": s, "Module": hier_target_labels[s]}
    for s in sorted(hier_target_labels)
]).sort_values("Module").to_csv(
    OUTPUT_DIR / "hierarchical_modules.csv", index=False
)

# 保存 dendrogram
fig, ax = plt.subplots(figsize=(16, 6))
dendrogram(Z, labels=[f"S{s}" for s in sites], ax=ax, leaf_font_size=8)
ax.set_title("Hierarchical Clustering Dendrogram (1 - MI distance)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "hierarchical_dendrogram.png", dpi=300)
plt.close()


# ============================================================
# 3. Bootstrap stability
# ============================================================
print("\n" + "=" * 70)
print(f"[3/4] Bootstrap stability ({N_BOOTSTRAP} iterations)")
print("=" * 70)

edge_pairs = [(int(row["source"]), int(row["target"]))
              for _, row in edges_df.iterrows()]

rng = np.random.default_rng(RANDOM_STATE)

# 记录每对 edge 在 Bootstrap 中是否共现于同一模块
pair_cooccur = {pair: 0 for pair in edge_pairs}
# 也记录每个 pair 的 MI 分布（用于诊断）
pair_mi_boot = {pair: [] for pair in edge_pairs}
# 记录每个位点在所有迭代中的模块 ID（用于后续稳定性）
site_module_boot = {s: [] for s in sites}

for b in range(N_BOOTSTRAP):
    idx = rng.choice(n_seqs, n_seqs, replace=True)

    # 用重采样样本重建 edge MI
    boot_edges = []
    for (si, sj) in edge_pairs:
        Xi, Mi_mask, Ki = site_codes[si]
        Xj, Mj_mask, Kj = site_codes[sj]

        # 用重采样的 idx 取样本
        Xi_b = Xi[idx]
        Xj_b = Xj[idx]
        Mi_b = Mi_mask[idx]
        Mj_b = Mj_mask[idx]

        mi_val = compute_mi_pair(Xi_b, Mi_b, Ki, Xj_b, Mj_b, Kj)
        if np.isfinite(mi_val) and mi_val > 0:
            boot_edges.append((si, sj, mi_val))
            pair_mi_boot[(si, sj)].append(mi_val)

    # 构建 Bootstrap 网络
    G_boot = nx.Graph()
    for si, sj, mi_val in boot_edges:
        G_boot.add_edge(si, sj, weight=mi_val)

    # Louvain（固定分辨率 1.0）
    if G_boot.number_of_edges() < 1:
        continue

    try:
        communities_boot = louvain_communities(
            G_boot, weight="weight", resolution=1.0, seed=RANDOM_STATE + b
        )
    except Exception:
        continue

    partition_boot = {}
    for mod_id, comm in enumerate(communities_boot):
        for node in comm:
            partition_boot[node] = mod_id

    # 记录共现
    for (si, sj) in edge_pairs:
        if si in partition_boot and sj in partition_boot:
            if partition_boot[si] == partition_boot[sj]:
                pair_cooccur[(si, sj)] += 1

    # 记录位点模块 ID（用于统计模块稳定性）
    for s in sites:
        site_module_boot[s].append(partition_boot.get(s, -1))

# 共现频率
pair_freq = pd.DataFrame([
    {"Site_i": si, "Site_j": sj,
     "Bootstrap_Freq": cnt / N_BOOTSTRAP,
     "MI_median": np.median(pair_mi_boot[(si, sj)]) if pair_mi_boot[(si, sj)] else np.nan,
     "MI_std": np.std(pair_mi_boot[(si, sj)]) if pair_mi_boot[(si, sj)] else np.nan}
    for (si, sj), cnt in pair_cooccur.items()
]).sort_values("Bootstrap_Freq", ascending=False).reset_index(drop=True)

pair_freq.to_csv(OUTPUT_DIR / "bootstrap_pair_freq.csv", index=False)

print(f"\nTop 20 stable pairs (Bootstrap freq):")
print(pair_freq.head(20).to_string(index=False))


# ============================================================
# 4. Consensus modules
# ============================================================
print("\n" + "=" * 70)
print("[4/4] Consensus modules")
print("=" * 70)

louvain_part = louvain_results[1.0]["partition"]
hier_part = hier_target_labels

# 对每个 edge，判断三个条件
consensus_records = []
for _, row in pair_freq.iterrows():
    si, sj = int(row["Site_i"]), int(row["Site_j"])
    same_lv = louvain_part.get(si, -1) == louvain_part.get(sj, -2) and si in louvain_part
    same_hc = hier_part.get(si, -1) == hier_part.get(sj, -2) and si in hier_part
    stable = row["Bootstrap_Freq"] >= BOOTSTRAP_STABILITY_THRESHOLD

    consensus_records.append({
        "Site_i": si, "Site_j": sj,
        "Louvain_same": same_lv,
        "Hierarchical_same": same_hc,
        "Bootstrap_stable": stable,
        "MI": row["MI_median"] if np.isfinite(row["MI_median"]) else np.nan,
        "Bootstrap_Freq": row["Bootstrap_Freq"],
        "Consensus": same_lv and same_hc and stable,
    })

consensus_df = pd.DataFrame(consensus_records)
consensus_df.to_csv(OUTPUT_DIR / "consensus_edges.csv", index=False)

# 用共识 edge 构建图，找连通分量作为共识模块
G_consensus = nx.Graph()
for _, row in consensus_df[consensus_df["Consensus"]].iterrows():
    G_consensus.add_edge(int(row["Site_i"]), int(row["Site_j"]),
                          weight=row["MI"])

consensus_modules = list(nx.connected_components(G_consensus))
consensus_modules = [sorted(list(c)) for c in consensus_modules if len(c) >= 2]
consensus_modules.sort(key=len, reverse=True)

print(f"\nConsensus edges: {consensus_df['Consensus'].sum()} / {len(consensus_df)}")
print(f"Consensus modules (size >= 2): {len(consensus_modules)}")
for i, mod in enumerate(consensus_modules):
    print(f"  Module {i+1} (size={len(mod)}): {mod}")

# 保存
with open(OUTPUT_DIR / "consensus_modules.csv", "w") as f:
    f.write("Module_ID,Size,Sites\n")
    for i, mod in enumerate(consensus_modules):
        f.write(f"{i+1},{len(mod)},\"{';'.join(map(str, mod))}\"\n")

# 孤立位点（不属于任何共识模块）
sites_in_modules = set()
for mod in consensus_modules:
    sites_in_modules.update(mod)
isolated_sites = [s for s in sites if s not in sites_in_modules]
print(f"\nIsolated sites (not in any consensus module): {isolated_sites}")


# ============================================================
# Plots
# ============================================================
print("\nGenerating plots...")

# 模块网络图
fig, axes = plt.subplots(1, 2, figsize=(20, 9))

# 左图：原始网络，按 Louvain res=1.0 着色
ax = axes[0]
pos = nx.spring_layout(G, k=1.5, seed=RANDOM_STATE)
node_colors = [louvain_part.get(n, 0) for n in G.nodes()]
nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                       cmap="tab10", node_size=300)
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3,
                       width=[G[u][v]["weight"] * 3 for u, v in G.edges()])
nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
ax.set_title(f"Louvain res=1.0 ({louvain_results[1.0]['n_modules']} modules)")
ax.axis("off")

# 右图：共识网络
ax = axes[1]
if G_consensus.number_of_nodes() > 0:
    pos_c = nx.spring_layout(G_consensus, k=1.5, seed=RANDOM_STATE)
    # 为每个共识模块分配颜色
    node_module = {}
    for i, mod in enumerate(consensus_modules):
        for s in mod:
            node_module[s] = i
    colors_c = [node_module.get(n, -1) for n in G_consensus.nodes()]
    nx.draw_networkx_nodes(G_consensus, pos_c, ax=ax,
                           node_color=colors_c, cmap="tab10", node_size=300)
    nx.draw_networkx_edges(G_consensus, pos_c, ax=ax, alpha=0.5)
    nx.draw_networkx_labels(G_consensus, pos_c, ax=ax, font_size=8)
    ax.set_title(f"Consensus network ({len(consensus_modules)} modules)")
    ax.axis("off")
else:
    ax.text(0.5, 0.5, "No consensus modules found", ha="center")
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "module_network.png", dpi=300)
plt.close()

# Bootstrap 稳定性分布
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(pair_freq["Bootstrap_Freq"], bins=30, color="steelblue", alpha=0.7)
ax.axvline(BOOTSTRAP_STABILITY_THRESHOLD, color="red", linestyle="--",
           label=f"Threshold = {BOOTSTRAP_STABILITY_THRESHOLD}")
ax.set_xlabel("Bootstrap co-occurrence frequency")
ax.set_ylabel("Number of edges")
ax.set_title(f"Edge stability distribution (n={N_BOOTSTRAP})")
ax.legend()

ax = axes[1]
ax.scatter(pair_freq["MI_median"], pair_freq["Bootstrap_Freq"],
           alpha=0.5, s=30, edgecolor="black", linewidth=0.3)
ax.axhline(BOOTSTRAP_STABILITY_THRESHOLD, color="red", linestyle="--", alpha=0.5)
ax.set_xlabel("MI (median over bootstraps)")
ax.set_ylabel("Bootstrap stability")
ax.set_title("MI strength vs Bootstrap stability")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "bootstrap_stability.png", dpi=300)
plt.close()


# ============================================================
# Report
# ============================================================
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 3.2 - Module Detection\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Sites: {n_var}\n")
    f.write(f"Sequences: {n_seqs}\n")
    f.write(f"Significant edges: {len(edges_df)}\n")
    f.write(f"Bootstrap iterations: {N_BOOTSTRAP}\n")
    f.write(f"Stability threshold: {BOOTSTRAP_STABILITY_THRESHOLD}\n\n")

    f.write("Louvain results:\n")
    f.write("-" * 70 + "\n")
    for res, info in louvain_results.items():
        f.write(f"  Res {res}: {info['n_modules']} modules, "
                f"modularity = {info['modularity']:.4f}\n")
    f.write("\n")

    f.write("Hierarchical clustering:\n")
    f.write("-" * 70 + "\n")
    f.write(f"  Target n_clusters: {target_n}\n\n")

    f.write("Top 30 stable pairs (Bootstrap freq):\n")
    f.write("-" * 70 + "\n")
    f.write(pair_freq.head(30).to_string(index=False))
    f.write("\n\n")

    f.write("Consensus edges:\n")
    f.write("-" * 70 + "\n")
    f.write(f"  Total significant edges: {len(consensus_df)}\n")
    f.write(f"  Consensus (all 3 criteria): {consensus_df['Consensus'].sum()}\n\n")

    f.write("Consensus modules:\n")
    f.write("-" * 70 + "\n")
    for i, mod in enumerate(consensus_modules):
        f.write(f"  Module {i+1} (size={len(mod)}): {mod}\n")
    f.write(f"\nIsolated sites: {isolated_sites}\n")

print(f"\nOutput: {OUTPUT_DIR}")
