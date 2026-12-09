import pandas as pd
import numpy as np
from Bio import SeqIO
from itertools import combinations
from collections import Counter

kept = ['GST01', 'GST02', 'GST04', 'GST06', 'GST07', 'GST08', 'GST09',
        'GST10', 'GST11', 'GST12', 'GST13', 'GST14', 'GST15', 'GST16',
        'GST17', 'GST18', 'GST19', 'GST20', 'GST21', 'GST22', 'GST23',
        'GST24', 'GST25', 'GST26', 'GST27', 'GST28', 'GST29', 'GST30']

POCKET_8A = sorted(set(
    list(range(7, 17)) + list(range(32, 39)) + [40, 41] +
    [53, 54, 55] + [67, 68] + [103, 104] +
    list(range(107, 122)) + [123, 124] + [168, 169] +
    list(range(171, 177)) + [179, 180]
))

pheno = pd.read_csv('binding_energy.csv').set_index('GST_ID')
scores = pheno.loc[kept, 'Binding_Energy'].to_dict()

seq_dict = {rec.id: str(rec.seq) for rec in SeqIO.parse('core_high_identity.fasta', 'fasta')}
mapping_df = pd.read_csv('pocket_position_mapping.csv', index_col=0)
mapping_df.columns = [str(p) for p in POCKET_8A]

# 提取 pocket 氨基酸
pocket_aa = {}
for name in kept:
    aa_by_pos = {}
    for pos in POCKET_8A:
        mp = mapping_df.loc[name, str(pos)]
        aa_by_pos[pos] = '-' if pd.isna(mp) else seq_dict[name][int(mp) - 1]
    pocket_aa[name] = aa_by_pos

# ===== 1. 所有配对的差异位点和得分差 =====
print('=' * 90)
print('所有配对的差异分析')
print('=' * 90)

pair_data = []
for g1, g2 in combinations(kept, 2):
    d_score = abs(scores[g1] - scores[g2])
    
    diff_sites = []
    for pos in POCKET_8A:
        aa1, aa2 = pocket_aa[g1][pos], pocket_aa[g2][pos]
        if aa1 != '-' and aa2 != '-' and aa1 != aa2:
            diff_sites.append(pos)
    
    pair_data.append({
        'gst1': g1,
        'gst2': g2,
        'score1': scores[g1],
        'score2': scores[g2],
        'd_score': d_score,
        'n_diff_sites': len(diff_sites),
        'diff_sites': diff_sites,
    })

pair_df = pd.DataFrame(pair_data)
print(f'总配对数: {len(pair_df)}')
# ===== 保存所有配对的差异残基 =====
diff_records = []

for _, row in pair_df.iterrows():
    g1, g2 = row['gst1'], row['gst2']
    for pos in row['diff_sites']:
        aa1 = pocket_aa[g1][pos]
        aa2 = pocket_aa[g2][pos]

        # 标注已知/候选关键位点
        if pos in [12, 108, 111, 112, 115, 116, 120]:
            marker = 'H-site关键'
        elif pos == 173:
            marker = '统计最强候选'
        elif pos == 114:
            marker = '统计次强候选'
        else:
            marker = ''

        diff_records.append({
            'gst1': g1,
            'gst2': g2,
            'score1': row['score1'],
            'score2': row['score2'],
            'd_score': row['d_score'],
            'n_diff_sites': row['n_diff_sites'],
            'pos': pos,
            'aa1': aa1,
            'aa2': aa2,
            'mutation': f'{aa1}{pos}{aa2}',
            'marker': marker,
        })

diff_long_df = pd.DataFrame(diff_records)
diff_long_df.to_csv('all_pairwise_diff_residues.csv', index=False)

print(f'已保存所有配对差异残基: all_pairwise_diff_residues.csv，共 {len(diff_long_df)} 行')

# 可选：再保存一个宽表，每对一行，差异残基合并成字符串
pair_df_out = pair_df.copy()
pair_df_out['diff_residues'] = pair_df_out.apply(
    lambda row: ';'.join(
        f"{pocket_aa[row['gst1']][pos]}{pos}{pocket_aa[row['gst2']][pos]}"
        for pos in row['diff_sites']
    ),
    axis=1
)
pair_df_out.to_csv('all_pairwise_diff_sites_wide.csv', index=False)
# ===== 2. 找"功能差异大但差异位点少"的配对 =====
# 这些配对最有信息量：少数位点驱动大功能差异
print('\n' + '=' * 90)
print('功能差异大 (d_score > 10) 但差异位点少 (n_diff_sites <= 15) 的配对')
print('=' * 90)

informative = pair_df[
    (pair_df['d_score'] > 10) & 
    (pair_df['n_diff_sites'] <= 15)
].sort_values('d_score', ascending=False)

print(f'共 {len(informative)} 对:')
for _, row in informative.iterrows():
    print(f"\n{row['gst1']} ({row['score1']:.2f}) vs {row['gst2']} ({row['score2']:.2f})")
    print(f"  Δscore = {row['d_score']:.2f}, 差异位点数 = {row['n_diff_sites']}")
    print(f"  差异位点: {row['diff_sites']}")

# ===== 3. 统计"高 d_score 配对"中每个位点出现的频率 =====
print('\n' + '=' * 90)
print('位点在"高 d_score 配对"中的出现频率')
print('=' * 90)

# 分两档：d_score > 10 和 d_score > 5
for threshold in [10, 5]:
    high_diff_pairs = pair_df[pair_df['d_score'] > threshold]
    n_pairs = len(high_diff_pairs)
    
    site_counter = Counter()
    for _, row in high_diff_pairs.iterrows():
        for pos in row['diff_sites']:
            site_counter[pos] += 1
    
    print(f'\n阈值 d_score > {threshold} (共 {n_pairs} 对):')
    print(f'{"位点":>6s}  {"出现次数":>8s}  {"频率":>8s}')
    print('-' * 30)
    for pos, count in site_counter.most_common(15):
        freq = count / n_pairs
        print(f'{pos:>6d}  {count:>8d}  {freq:>7.2%}')

# ===== 4. 控制"差异位点总数"的影响 =====
# 如果一个位点在所有配对里都出现（因为它在大多数序列里都变了），
# 那它没有信息量。需要看"富集"而不是"绝对频率"。
print('\n' + '=' * 90)
print('位点富集分析（高 d_score 配对 vs 全体配对）')
print('=' * 90)

all_pairs = pair_df
high_diff_pairs = pair_df[pair_df['d_score'] > 8]

# 每个位点在全体配对中出现的频率
all_site_freq = Counter()
for _, row in all_pairs.iterrows():
    for pos in row['diff_sites']:
        all_site_freq[pos] += 1

n_all = len(all_pairs)
n_high = len(high_diff_pairs)

# 每个位点在高 d_score 配对中出现的频率
high_site_freq = Counter()
for _, row in high_diff_pairs.iterrows():
    for pos in row['diff_sites']:
        high_site_freq[pos] += 1

# 计算富集倍数
enrichment = []
for pos in POCKET_8A:
    f_all = all_site_freq[pos] / n_all if n_all > 0 else 0
    f_high = high_site_freq[pos] / n_high if n_high > 0 else 0
    if f_all > 0:
        enrich = f_high / f_all
        enrichment.append({
            'pos': pos,
            'freq_all': f_all,
            'freq_high': f_high,
            'enrichment': enrich,
            'n_high': high_site_freq[pos],
        })

enrich_df = pd.DataFrame(enrichment).sort_values('enrichment', ascending=False)
print(f'\n高 d_score (>{8}) 配对中富集的位点:')
print(enrich_df.head(20).to_string(index=False))

enrich_df.to_csv('pairwise_site_enrichment.csv', index=False)

# ===== 5. 对关键配对做详细分析 =====
print('\n' + '=' * 90)
print('关键配对详细分析')
print('=' * 90)

# 选几个最有信息量的配对
key_pairs = [
    ('GST18', 'GST20'),   # 都是 VY，差 19 分
    ('GST17', 'GST18'),   # 棉花 F1/F2
    ('GST02', 'GST19'),   # 都是 A，112 不同
    ('GST02', 'GST17'),   # AQ vs AY
]

for g1, g2 in key_pairs:
    print(f'\n{g1} ({scores[g1]:.2f}) vs {g2} ({scores[g2]:.2f})')
    print(f'  Δscore = {abs(scores[g1] - scores[g2]):.2f}')
    
    diffs = []
    for pos in POCKET_8A:
        aa1, aa2 = pocket_aa[g1][pos], pocket_aa[g2][pos]
        if aa1 != '-' and aa2 != '-' and aa1 != aa2:
            diffs.append((pos, aa1, aa2))
    
    print(f'  差异位点数: {len(diffs)}')
    for pos, aa1, aa2 in diffs:
        # 标注是否在已知关键位点
        marker = ''
        if pos in [12, 108, 111, 112, 115, 116, 120]:
            marker = ' [H-site关键]'
        elif pos == 173:
            marker = ' [统计最强候选]'
        elif pos == 114:
            marker = ' [统计次强候选]'
        print(f'    位置 {pos:3d}: {aa1} → {aa2}{marker}')
