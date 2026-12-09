import pandas as pd
import numpy as np
from Bio import SeqIO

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

# 提取每条 GST 在所有 pocket 位点的氨基酸
pocket_aa = {}
for name in kept:
    aa_by_pos = {}
    for pos in POCKET_8A:
        mapped_pos = mapping_df.loc[name, str(pos)]
        if pd.isna(mapped_pos):
            aa_by_pos[pos] = '-'
        else:
            aa_by_pos[pos] = seq_dict[name][int(mapped_pos) - 1]
    pocket_aa[name] = aa_by_pos

# 定义四个比较组
groups = {
    'A_high': ['GST02'],              # A + 高
    'A_low': ['GST17', 'GST19'],      # A + 低
    'V_high': ['GST18'],              # V + 高
    'V_low': ['GST20'],               # V + 低
}

# 找到能区分 A_high 和 A_low 的位点
print('=' * 70)
print('能区分 A_high (GST02) vs A_low (GST17, GST19) 的位点:')
print('=' * 70)

discriminating_sites = []
for pos in POCKET_8A:
    a_high_aas = [pocket_aa[n][pos] for n in groups['A_high']]
    a_low_aas = [pocket_aa[n][pos] for n in groups['A_low']]
    
    # 如果 A_high 的氨基酸与 A_low 完全不同
    if set(a_high_aas).isdisjoint(set(a_low_aas)):
        discriminating_sites.append({
            'pos': pos,
            'A_high': a_high_aas[0],
            'A_low': ','.join(a_low_aas),
        })
        print(f'  位点 {pos:3d}: A_high={a_high_aas[0]}, A_low={",".join(a_low_aas)}')

print(f'\n共找到 {len(discriminating_sites)} 个区分位点')

# 找到能区分 V_high 和 V_low 的位点
print('\n' + '=' * 70)
print('能区分 V_high (GST18) vs V_low (GST20) 的位点:')
print('=' * 70)

v_discriminating = []
for pos in POCKET_8A:
    v_high_aa = pocket_aa['GST18'][pos]
    v_low_aa = pocket_aa['GST20'][pos]
    if v_high_aa != v_low_aa:
        v_discriminating.append({
            'pos': pos,
            'V_high': v_high_aa,
            'V_low': v_low_aa,
        })
        print(f'  位点 {pos:3d}: V_high={v_high_aa}, V_low={v_low_aa}')

print(f'\n共找到 {len(v_discriminating)} 个区分位点')

# 找同时能区分 A 组和 V 组的位点（最强候选伙伴）
print('\n' + '=' * 70)
print('同时能区分 A_high/A_low 和 V_high/V_low 的位点（最强候选）:')
print('=' * 70)

a_sites = set(d['pos'] for d in discriminating_sites)
v_sites = set(d['pos'] for d in v_discriminating)
common_sites = a_sites & v_sites

for pos in sorted(common_sites):
    print(f'\n位点 {pos}:')
    for gname, members in groups.items():
        aas = [pocket_aa[n][pos] for n in members]
        print(f'  {gname}: {",".join(aas)}')
