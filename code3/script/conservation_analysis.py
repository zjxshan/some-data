import numpy as np
import pandas as pd
from collections import Counter
from scipy.stats import entropy, spearmanr, pearsonr
from statsmodels.stats.multitest import multipletests
from Bio import SeqIO
from Bio.Align import substitution_matrices
import matplotlib.pyplot as plt
import seaborn as sns

# ======================== 1. 读取数据 ========================
def read_alignment(fasta_path, ref_id='8AGQ'):
    """读取对齐后的 FASTA，返回 (变体ids, 变体alignment, 参考序列, 参考id)"""
    records = list(SeqIO.parse(fasta_path, "fasta"))
    ids_all = [rec.id for rec in records]
    seqs_all = [str(rec.seq) for rec in records]

    # 检查等长
    lengths = set(len(s) for s in seqs_all)
    if len(lengths) != 1:
        raise ValueError(f"序列长度不一致：{lengths}，请先做多序列比对！")

    # 分离参考序列
    ref_idx = None
    for i, _id in enumerate(ids_all):
        # 兼容 "8AGQ"、"8AGQ|..." 等命名
        if _id.startswith(ref_id) or ref_id in _id:
            ref_idx = i
            break

    if ref_idx is None:
        print(f"警告：未在 FASTA 中找到参考序列 {ref_id}，将全部序列视为变体。")
        ids_var = ids_all
        seqs_var = seqs_all
        ref_seq = None
        ref_id_found = None
    else:
        ids_var = [x for i, x in enumerate(ids_all) if i != ref_idx]
        seqs_var = [x for i, x in enumerate(seqs_all) if i != ref_idx]
        ref_seq = seqs_all[ref_idx]
        ref_id_found = ids_all[ref_idx]
        print(f"已分离参考序列：{ref_id_found}，剩余变体 {len(ids_var)} 条。")

    alignment_var = np.array([list(s) for s in seqs_var])
    return ids_var, alignment_var, ref_seq, ref_id_found


def read_energy(csv_path, ids):
    """读取结合能，按 ids 顺序对齐"""
    energy = pd.read_csv(csv_path, sep=',')
    energy = energy.set_index('GST_ID')['Binding_Energy']
    # 检查 ids 是否都能找到
    missing = [x for x in ids if x not in energy.index]
    if missing:
        raise ValueError(f"以下 ID 在结合能 CSV 中找不到：{missing}")
    energy_aligned = energy.reindex(ids).astype(float)
    return energy_aligned.values


ids, alignment, ref_seq, ref_id = read_alignment('./results/reference_anchored_msa.fasta', ref_id='8AGQ')
binding_energy = read_energy('./input/binding_energy.csv', ids)
n_seqs, n_sites = alignment.shape
print(f"变体序列数：{n_seqs}，位点数：{n_sites}")
print(f"变体 ID 示例：{ids[:3]}")
print(f"结合能前3个：{binding_energy[:3]}")
# ======================== 2. 每个位点的 Shannon 熵 ========================
aa_list = list('ACDEFGHIKLMNPQRSTVWY')  # 20种标准氨基酸

def site_entropy(col):
    """计算单个位点的 Shannon 熵（bits），忽略 gap"""
    col = col[col != '-']
    if len(col) == 0:
        return np.nan
    counts = Counter(col)
    freqs = np.array(list(counts.values())) / len(col)
    return entropy(freqs, base=2)

entropies = np.array([site_entropy(alignment[:, j]) for j in range(n_sites)])

# 保守性分数 = 1 - 归一化熵
max_ent = np.log2(20)
conservation = 1 - entropies / max_ent

# ======================== 3. 基本统计 ========================
# 完全保守位点：熵=0
fully_conserved = np.where(entropies == 0)[0]
# 高变位点：熵 > 1.0（即氨基酸种类 >= 3-4 种）
highly_variable = np.where(entropies > 1.0)[0]
# 变异位点（熵 > 0）
variable = np.where(entropies > 0)[0]

print(f"\n完全保守位点（熵=0）：{len(fully_conserved)} 个")
print(f"  位置：{fully_conserved.tolist()}")
print(f"\n变异位点（熵>0）：{len(variable)} 个")
print(f"高变位点（熵>1.0）：{len(highly_variable)} 个")

# 保存位点级统计
site_stats = pd.DataFrame({
    'Site': range(n_sites),
    'Entropy': entropies,
    'Conservation': conservation,
})
site_stats.to_csv('conservation_site_stats.csv', index=False)
print("\n位点级统计已保存：conservation_site_stats.csv")

# ======================== 4. 每个蛋白在每个位点的保守性得分（BLOSUM62） ========================
blosum = substitution_matrices.load("BLOSUM62")

def per_protein_conservation(alignment):
    """
    对每个位点，找共识氨基酸，计算每个蛋白相对于共识的 BLOSUM62 得分。
    得分越高越保守，得分越低越偏离。
    """
    n_seqs, n_sites = alignment.shape
    scores = np.zeros((n_seqs, n_sites))
    consensus = []
    for j in range(n_sites):
        col = alignment[:, j]
        col_no_gap = col[col != '-']
        if len(col_no_gap) == 0:
            consensus.append('-')
            continue
        consensus_aa = Counter(col_no_gap).most_common(1)[0][0]
        consensus.append(consensus_aa)
        for i in range(n_seqs):
            aa = col[i]
            if aa == '-' or aa == consensus_aa:
                scores[i, j] = 0
            else:
                try:
                    scores[i, j] = blosum[consensus_aa][aa]
                except Exception:
                    scores[i, j] = -4
    return scores, consensus

per_protein_scores, consensus_seq = per_protein_conservation(alignment)
print(f"\n共识序列（前50）：{''.join(consensus_seq[:50])}")

# ======================== 5. 位点保守性 vs 结合能 ========================
# 注意：保守性是位点级标量，结合能是蛋白级标量。
# 这里检验的是：位点的保守性是否与"该位点的变异程度对结合能的影响"相关。
# 更直接的做法：用每个蛋白的 per_protein_scores 与 binding_energy 做相关。

results = []
for j in range(n_sites):
    if entropies[j] == 0:
        continue  # 恒定位点无变异，跳过
    x = per_protein_scores[:, j]
    y = binding_energy
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5 or np.unique(x[mask]).size < 2:
        continue
    r, p = spearmanr(x[mask], y[mask])
    results.append({
        'Site': j,
        'Entropy': entropies[j],
        'Conservation': conservation[j],
        'Consensus_AA': consensus_seq[j],
        'Spearman_r': r,
        'p': p
    })

corr_df = pd.DataFrame(results)
if not corr_df.empty:
    reject, p_adj, _, _ = multipletests(corr_df['p'], alpha=0.1, method='fdr_bh')
    corr_df['p_adj'] = p_adj
    corr_df['significant'] = reject
    corr_df = corr_df.sort_values('p').reset_index(drop=True)

print("\n===== 位点保守性得分 vs 结合能（Spearman）=====")
print(corr_df.head(20).to_string(index=False))

sig = corr_df[corr_df['significant']]
print(f"\nFDR 显著位点数：{len(sig)}")
if not sig.empty:
    print(sig.to_string(index=False))

corr_df.to_csv('conservation_vs_energy.csv', index=False)

# ======================== 6. 可视化 ========================
# 6.1 熵分布
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(entropies, bins=30, color='steelblue', edgecolor='black')
axes[0].set_xlabel('Shannon Entropy (bits)')
axes[0].set_ylabel('Number of Sites')
axes[0].set_title('Distribution of Site Entropy')
axes[0].axvline(x=0, color='red', linestyle='--', label='Fully conserved')
axes[0].legend()

# 6.2 熵 vs 位置
axes[1].scatter(range(n_sites), entropies, s=15, alpha=0.7, c='steelblue')
axes[1].scatter(fully_conserved, entropies[fully_conserved], c='red', s=40, label='Fully conserved')
axes[1].set_xlabel('Site Position')
axes[1].set_ylabel('Shannon Entropy (bits)')
axes[1].set_title('Site Entropy along Sequence')
axes[1].legend()
plt.tight_layout()
plt.savefig('conservation_entropy.png', dpi=300)
plt.show()

# 6.3 保守性 vs 与结合能的相关性（散点图）
if not corr_df.empty:
    plt.figure(figsize=(8, 6))
    plt.scatter(corr_df['Conservation'], corr_df['Spearman_r'],
                c=corr_df['p'], cmap='coolwarm_r', s=40, edgecolor='black')
    plt.colorbar(label='p-value')
    plt.xlabel('Conservation Score')
    plt.ylabel('Spearman r (conservation score vs binding energy)')
    plt.title('Site Conservation vs Functional Association')
    plt.axhline(0, color='gray', linestyle='--')
    plt.tight_layout()
    plt.savefig('conservation_vs_energy_scatter.png', dpi=300)
    plt.show()

# 6.4 Top 显著位点的箱线图（如果存在）
if not sig.empty:
    top_sites = sig.head(6)['Site'].tolist()
    fig, axes = plt.subplots(1, len(top_sites), figsize=(4*len(top_sites), 4))
    if len(top_sites) == 1:
        axes = [axes]
    for ax, site in zip(axes, top_sites):
        aa_at_site = [alignment[i, site] for i in range(n_seqs)]
        df_plot = pd.DataFrame({'AA': aa_at_site, 'Energy': binding_energy})
        # 只保留出现次数 >= 3 的氨基酸
        counts = df_plot['AA'].value_counts()
        keep = counts[counts >= 3].index
        df_plot = df_plot[df_plot['AA'].isin(keep)]
        sns.boxplot(x='AA', y='Energy', data=df_plot, ax=ax, palette='Set2')
        sns.stripplot(x='AA', y='Energy', data=df_plot, ax=ax, color='black', size=4, alpha=0.6)
        ax.set_title(f'Site {site}\nEntropy={entropies[site]:.2f}')
        ax.set_xlabel('Amino Acid')
        ax.set_ylabel('Binding Energy')
    plt.tight_layout()
    plt.savefig('top_sites_boxplot.png', dpi=300)
    plt.show()
