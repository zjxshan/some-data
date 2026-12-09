import dendropy
import numpy as np
import pandas as pd

# ====== 1. 读树 ======
tree_path = 'gst_tree.treefile'

tree = dendropy.Tree.get(
    path=tree_path,
    schema='newick',
    preserve_underscores=True,   # 保留下划线，防止名称被替换成空格
    rooting='force-unrooted'     # 用无根方式读取，算距离不受根影响
)

# ====== 2. 获取叶节点名称 ======
taxa = tree.taxon_namespace
names = [t.label for t in taxa]
n = len(names)

print(f'叶节点数量: {n}')
print('前 5 个名称:', names[:5])
print('后 5 个名称:', names[-5:])

# 检查是否有重复名称
if len(set(names)) != n:
    from collections import Counter
    dup = [k for k, v in Counter(names).items() if v > 1]
    raise ValueError(f'存在重复的叶节点名称: {dup}')

# ====== 3. 计算成对 patristic distance ======
pdm = tree.phylogenetic_distance_matrix()

D_phylo = np.zeros((n, n))
for i, t1 in enumerate(taxa):
    for j, t2 in enumerate(taxa):
        D_phylo[i, j] = pdm.patristic_distance(t1, t2)

D_phylo = pd.DataFrame(D_phylo, index=names, columns=names)

# ====== 4. 保存 ======
D_phylo.to_csv('D_phylo.csv')
print('已保存 D_phylo.csv')
print('矩阵形状:', D_phylo.shape)

# ====== 5. 快速检查 ======
print('\n对角线是否全为 0:', np.allclose(np.diag(D_phylo.values), 0))
print('矩阵是否对称:', np.allclose(D_phylo.values, D_phylo.values.T))
print('\n距离范围:')
print('最小非零距离:', D_phylo.values[D_phylo.values > 0].min())
print('最大距离:', D_phylo.values.max())
print('平均距离:', D_phylo.values[np.triu_indices(n, k=1)].mean())

# ====== 6. 打印叶节点名称，方便和 binding.csv 核对 ======
print('\n全部叶节点名称:')
for name in names:
    print(name)
