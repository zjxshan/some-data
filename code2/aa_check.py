import pandas as pd
import numpy as np
from Bio import AlignIO
from collections import Counter

# ====== 配置 ======
POCKET_8A = set()
POCKET_8A.update(range(7, 17))       # 7-16
POCKET_8A.update(range(32, 39))      # 32-38
POCKET_8A.update([40, 41])
POCKET_8A.update([53, 54, 55])
POCKET_8A.update([67, 68])
POCKET_8A.update([103, 104])
POCKET_8A.update(range(107, 122))    # 107-121
POCKET_8A.update([123, 124])
POCKET_8A.update([168, 169])
POCKET_8A.update(range(171, 177))    # 171-176
POCKET_8A.update([179, 180])

POCKET_POSITIONS = sorted(POCKET_8A)
print(f'pocket 位点数: {len(POCKET_POSITIONS)}')

# ====== 读比对 ======
aln = AlignIO.read('reference_anchored_core.fasta', 'fasta')
aln_dict = {rec.id: str(rec.seq) for rec in aln}
order = list(pd.read_csv('D_phylo.csv', index_col=0).index)

aln_len = len(aln[0].seq)
print(f'比对长度: {aln_len}')
print(f'序列数: {len(aln)}')

# 检查位置是否超出比对长度
max_pos = max(POCKET_POSITIONS)
if max_pos > aln_len:
    print(f'\n⚠️  警告: 最大位置 {max_pos} 超过比对长度 {aln_len}')
    print('   这说明 8AGQ 编号不是比对列号，需要重新映射')
    POCKET_POSITIONS = [p for p in POCKET_POSITIONS if p <= aln_len]
    print(f'   已截断到 {len(POCKET_POSITIONS)} 个位点')
else:
    print(f'最大位置 {max_pos} ≤ 比对长度 {aln_len}，编号范围合理\n')

# ====== 变异诊断 ======
print('=' * 75)
print(f'{"位点":>6s}  {"变异数":>6s}  {"主导":>4s}  {"占比":>6s}  氨基酸分布')
print('=' * 75)

n_variable = 0
n_highly_conserved = 0
n_moderately_variable = 0

for pos in POCKET_POSITIONS:
    col = pos - 1
    aas = [aln_dict[n][col] for n in order if aln_dict[n][col] != '-']
    counts = Counter(aas)
    n_total = sum(counts.values())
    n_variants = len(counts)
    dominant, dom_count = max(counts.items(), key=lambda x: x[1])
    dom_frac = dom_count / n_total

    if n_variants >= 2:
        n_variable += 1
    if dom_frac > 0.8:
        n_highly_conserved += 1
    if dom_frac < 0.7 and n_variants >= 2:
        n_moderately_variable += 1

    # 简化显示：只显示出现 ≥2 次的氨基酸
    sig_counts = {aa: c for aa, c in counts.items() if c >= 2}
    print(f'{pos:>6d}  {n_variants:>6d}  {dominant:>4s}  {dom_frac:>5.0%}  {sig_counts}')

print('=' * 75)
print(f'\n总计: {len(POCKET_POSITIONS)} 个位点')
print(f'  有变异 (≥2 种): {n_variable}')
print(f'  高度保守 (主导 >80%): {n_highly_conserved}')
print(f'  中等变异 (主导 <70%): {n_moderately_variable}')

if n_variable >= 20:
    print('\n✅ 变异充分，适合做 PLM 分析')
elif n_variable >= 10:
    print('\n⚠️  变异中等，可以试 PLM，但信号可能弱')
else:
    print('\n❌ 变异太少，53 个位点大部分是保守的，PLM 大概率还是不行')
