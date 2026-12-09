from Bio import AlignIO
import numpy as np
import pandas as pd

# ====== 1. 读比对 ======
aln = AlignIO.read('reference_anchored_core.fasta', 'fasta')
aln_names = [rec.id for rec in aln]
n = len(aln)
print(f'比对中共 {n} 条序列')
print(f'比对长度: {aln.get_alignment_length()}')

# ====== 2. 统一顺序 ======
D_phylo = pd.read_csv('D_phylo.csv', index_col=0)
order = list(D_phylo.index)

# 检查名称一致性
missing = set(order) - set(aln_names)
extra = set(aln_names) - set(order)
if missing:
    raise ValueError(f'aligned.fasta 缺少: {missing}')
if extra:
    print(f'警告: aligned.fasta 中有 D_phylo 里没有的: {extra}')

# 建立名称到序列的映射
seq_dict = {rec.id: str(rec.seq) for rec in aln}

# ====== 3. 计算成对 identity 距离 ======
D_seq = np.zeros((n, n))
for i in range(n):
    s1 = seq_dict[order[i]]
    for j in range(n):
        s2 = seq_dict[order[j]]
        valid = 0
        matches = 0
        for a, b in zip(s1, s2):
            if a != '-' and b != '-':
                valid += 1
                if a == b:
                    matches += 1
        identity = matches / valid if valid > 0 else 0
        D_seq[i, j] = 1 - identity

D_seq = pd.DataFrame(D_seq, index=order, columns=order)
D_seq.to_csv('D_sequence.csv')
print('已保存 D_sequence.csv')

# ====== 4. 快速检查 ======
print(f'\nD_sequence 范围:')
print(f'  最小非零: {D_seq.values[D_seq.values > 0].min():.4f}')
print(f'  最大: {D_seq.values.max():.4f}')
print(f'  平均: {D_seq.values[np.triu_indices(n, k=1)].mean():.4f}')

# ====== 5. Mantel：D_bind ~ D_sequence ======
from skbio import DistanceMatrix
from skbio.stats.distance import mantel

D_bind = pd.read_csv('D_bind.csv', index_col=0)

dm_bind = DistanceMatrix(D_bind.values, ids=order)
dm_seq  = DistanceMatrix(D_seq.values, ids=order)

r, p, _ = mantel(dm_bind, dm_seq, method='pearson', permutations=9999)
print(f'\nMantel D_bind ~ D_sequence:')
print(f'  r = {r:.4f}')
print(f'  p = {p:.4f}')
