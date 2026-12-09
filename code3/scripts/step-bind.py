import pandas as pd
import numpy as np
from scipy.spatial.distance import squareform, pdist
from skbio import DistanceMatrix
from skbio.stats.distance import mantel

# ====== 1. 读 D_phylo，拿到统一的名称顺序 ======
D_phylo = pd.read_csv('D_phylo.csv', index_col=0)
order = list(D_phylo.index)
print(f'D_phylo 中共 {len(order)} 个 GST')

# ====== 2. 读 binding.csv ======
pheno = pd.read_csv('./input/binding_energy_high_identity.csv')
pheno = pheno.set_index('GST_ID')

# 检查名称是否匹配
missing = set(order) - set(pheno.index)
extra = set(pheno.index) - set(order)
if missing:
    raise ValueError(f'binding.csv 缺少以下 GST: {missing}')
if extra:
    print(f'警告: binding.csv 中有 D_phylo 里没有的 GST: {extra}')

pheno = pheno.loc[order]

# ====== 3. 定义 B ======
# 你的数据都是正数，且你定义“Binding_Energy 越大 = 结合越强”，所以直接使用
B = pheno['Binding_Energy'].values

# 如果客户的原始数据实际是“越负越强”（比如某些结合自由能），
# 把上面那行改成：B = -pheno['Binding_Energy'].values

print(f'\nB 的范围: {B.min():.4f} 到 {B.max():.4f}')
print(f'B 的均值: {B.mean():.4f}')

# ====== 4. 计算 D_bind ======
D_bind = squareform(pdist(B.reshape(-1, 1), metric='euclidean'))
D_bind = pd.DataFrame(D_bind, index=order, columns=order)
D_bind.to_csv('D_bind.csv')
print('\n已保存 D_bind.csv')

# ====== 5. Mantel 检验：D_bind ~ D_phylo ======
dm_bind = DistanceMatrix(D_bind.values, ids=order)
dm_phylo = DistanceMatrix(D_phylo.values, ids=order)

r, p, n = mantel(dm_bind, dm_phylo, method='pearson', permutations=9999)
print(f'\nMantel D_bind ~ D_phylo:')
print(f'  r = {r:.4f}')
print(f'  p = {p:.4f}')
print(f'  n = {n}')

if p < 0.05 and r > 0:
    print('  → 结合能有显著的系统发育信号，后续必须控制 D_phylo。')
elif p < 0.05 and r < 0:
    print('  → 结合能与系统发育显著负相关，需检查数据方向或生物学解释。')
else:
    print('  → 结合能没有显著的系统发育信号，说明功能可能更多由选择压力而非共同祖先决定。')
