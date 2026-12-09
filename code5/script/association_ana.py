# association_analysis.py
import pandas as pd
import numpy as np
from Bio import SeqIO
from scipy.stats import kruskal
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.preprocessing import OneHotEncoder
from collections import Counter

# ================= 配置 =================
POCKET_8A = sorted(set(
    list(range(7, 17)) + list(range(32, 39)) + [40, 41] +
    [53, 54, 55] + [67, 68] + [103, 104] +
    list(range(107, 122)) + [123, 124] + [168, 169] +
    list(range(171, 177)) + [179, 180]
))

kept = ['GST01', 'GST02', 'GST04', 'GST06', 'GST07', 'GST08', 'GST09',
        'GST10', 'GST11', 'GST12', 'GST13', 'GST14', 'GST15', 'GST16',
        'GST17', 'GST18', 'GST19', 'GST20', 'GST21', 'GST22', 'GST23',
        'GST24', 'GST25', 'GST26', 'GST27', 'GST28', 'GST29', 'GST30']

# ================= 数据加载 =================
# 1. 结合得分
pheno = pd.read_csv('binding_energy.csv').set_index('GST_ID')
scores = pheno.loc[kept, 'Binding_Energy'].to_dict()

# 2. 序列
seq_dict = {rec.id: str(rec.seq) for rec in SeqIO.parse('core_high_identity.fasta', 'fasta')}

# 3. pocket 位点映射
mapping_df = pd.read_csv('pocket_position_mapping.csv', index_col=0)
mapping_df.columns = POCKET_8A  # 保证列名是 pocket 编号

# ================= 提取每个位点的氨基酸 =================
# pocket_aa[name][pos] = 氨基酸字母
pocket_aa = {}
for name in kept:
    seq = seq_dict[name]
    row = mapping_df.loc[name]
    aa_by_pos = {}
    for pos in POCKET_8A:
        mapped_pos = row[pos]
        if pd.isna(mapped_pos):
            aa_by_pos[pos] = '-'
        else:
            # 映射到 GST 序列的位置（1-based -> 0-based）
            aa_by_pos[pos] = seq[int(mapped_pos) - 1]
    pocket_aa[name] = aa_by_pos

print(f'共 {len(kept)} 条序列，{len(POCKET_8A)} 个 pocket 位点')

# ================= 1. Kruskal-Wallis 检验 =================
print('\n' + '=' * 80)
print('Kruskal-Wallis 检验：每个位点的氨基酸类型 vs 结合得分')
print('=' * 80)

kw_results = []
for pos in POCKET_8A:
    # 按氨基酸分组
    groups = {}
    for name in kept:
        aa = pocket_aa[name][pos]
        if aa != '-':
            groups.setdefault(aa, []).append(scores[name])

    # 只保留样本量 ≥ 3 的组
    groups_filtered = {aa: vals for aa, vals in groups.items() if len(vals) >= 3}

    if len(groups_filtered) >= 2:
        group_vals = list(groups_filtered.values())
        try:
            stat, p = kruskal(*group_vals)
        except Exception:
            continue

        # 组间均值
        means = {aa: np.mean(v) for aa, v in groups_filtered.items()}
        max_diff = max(means.values()) - min(means.values())

        # 最优组（得分最高的氨基酸）
        best_aa = max(means, key=means.get)
        worst_aa = min(means, key=means.get)

        kw_results.append({
            'pos': pos,
            'n_groups': len(groups_filtered),
            'n_total': sum(len(v) for v in group_vals),
            'max_mean_diff': max_diff,
            'best_aa': best_aa,
            'best_mean': means[best_aa],
            'worst_aa': worst_aa,
            'worst_mean': means[worst_aa],
            'H_stat': stat,
            'p_value': p,
        })

kw_df = pd.DataFrame(kw_results).sort_values('p_value')
# Bonferroni 校正
kw_df['p_bonferroni'] = kw_df['p_value'] * len(POCKET_8A)
kw_df['significant'] = kw_df['p_bonferroni'] < 0.05

print(f'\n共检验 {len(kw_df)} 个位点（有 ≥2 组且每组 ≥3 样本）')
print(f'Bonferroni 校正阈值: 0.05 / {len(POCKET_8A)} = {0.05/len(POCKET_8A):.6f}')

print('\nTop 15 位点:')
print(kw_df.head(15).to_string(index=False))

# 保存
kw_df.to_csv('kruskal_wallis_results.csv', index=False)
print('\n已保存 kruskal_wallis_results.csv')

# ================= 2. 随机森林特征重要性 =================
print('\n' + '=' * 80)
print('随机森林特征重要性')
print('=' * 80)

# 构建特征矩阵
# 每个 pocket 位点用 21 维 one-hot（20 氨基酸 + gap）
amino_acids = list('ACDEFGHIKLMNPQRSTVWY-')
aa_to_idx = {aa: i for i, aa in enumerate(amino_acids)}

n_samples = len(kept)
n_positions = len(POCKET_8A)

X = np.zeros((n_samples, n_positions * 21))
y = np.zeros(n_samples)

for i, name in enumerate(kept):
    for j, pos in enumerate(POCKET_8A):
        aa = pocket_aa[name][pos]
        idx = aa_to_idx.get(aa, 20)  # gap 用 20
        X[i, j * 21 + idx] = 1
    y[i] = scores[name]

print(f'特征矩阵: {X.shape}（{n_samples} 样本 × {n_positions * 21} 特征）')
print(f'目标变量: 结合得分，范围 {y.min():.2f} - {y.max():.2f}')

# 随机森林 + 留一交叉验证
rf = RandomForestRegressor(
    n_estimators=1000,
    max_depth=None,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# 留一交叉验证评估模型可靠性
loo = LeaveOneOut()
cv_scores = cross_val_score(rf, X, y, cv=loo, scoring='r2')
print(f'\n留一交叉验证 R²:')
print(f'  平均: {cv_scores.mean():.4f}')
print(f'  标准差: {cv_scores.std():.4f}')
print(f'  范围: {cv_scores.min():.4f} - {cv_scores.max():.4f}')

# 全数据训练，取特征重要性
rf.fit(X, y)

# 每个位点的 21 个 one-hot 特征重要性之和
importances = rf.feature_importances_.reshape(n_positions, 21)
pos_importance = importances.sum(axis=1)

# 保存
importance_df = pd.DataFrame({
    'pos': POCKET_8A,
    'importance': pos_importance,
}).sort_values('importance', ascending=False)

# 每个位点最重要的氨基酸
best_aa_per_pos = []
for j, pos in enumerate(POCKET_8A):
    aa_importance = importances[j]
    best_idx = np.argmax(aa_importance)
    best_aa_per_pos.append(amino_acids[best_idx])
importance_df['top_aa'] = importance_df['pos'].map(
    dict(zip(POCKET_8A, best_aa_per_pos))
)

print('\nTop 15 重要位点:')
print(importance_df.head(15).to_string(index=False))

importance_df.to_csv('rf_feature_importance.csv', index=False)
print('\n已保存 rf_feature_importance.csv')

# ================= 3. 综合排名 =================
print('\n' + '=' * 80)
print('综合排名（Kruskal-Wallis + 随机森林）')
print('=' * 80)

# 标准化两个得分
kw_df_sorted = kw_df.sort_values('p_value')
kw_df_sorted['kw_rank'] = range(1, len(kw_df_sorted) + 1)

importance_df_sorted = importance_df.sort_values('importance', ascending=False)
importance_df_sorted['rf_rank'] = range(1, len(importance_df_sorted) + 1)

# 合并
merged = kw_df_sorted.merge(
    importance_df_sorted[['pos', 'importance', 'rf_rank', 'top_aa']],
    on='pos', how='outer'
)
merged['combined_rank'] = (merged['kw_rank'] + merged['rf_rank']) / 2

# 只保留两个排名都在前 30 的位点
top_merged = merged[
    (merged['kw_rank'] <= 30) & (merged['rf_rank'] <= 30)
].sort_values('combined_rank')

print('\n综合排名 Top 15:')
cols = ['pos', 'kw_rank', 'rf_rank', 'combined_rank', 'p_value', 
        'max_mean_diff', 'importance', 'best_aa', 'worst_aa', 'top_aa']
print(top_merged[cols].head(15).to_string(index=False))

top_merged.to_csv('combined_ranking.csv', index=False)
print('\n已保存 combined_ranking.csv')

# ================= 4. 输出候选位点 =================
print('\n' + '=' * 80)
print('推荐候选位点（综合排名前 10）')
print('=' * 80)

top10 = top_merged.head(10)
for _, row in top10.iterrows():
    print(f"\n位点 {int(row['pos'])}:")
    print(f"  Kruskal-Wallis 排名: {int(row['kw_rank'])}, p = {row['p_value']:.4f}")
    print(f"  随机森林排名: {int(row['rf_rank'])}, 重要性 = {row['importance']:.4f}")
    print(f"  最优氨基酸: {row['best_aa']} (均值 {row['best_mean']:.2f})")
    print(f"  最差氨基酸: {row['worst_aa']} (均值 {row['worst_mean']:.2f})")
    print(f"  组间均值差异: {row['max_mean_diff']:.2f}")
    print(f"  随机森林最关注的氨基酸: {row['top_aa']}")
