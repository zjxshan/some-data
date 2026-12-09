import numpy as np
import pandas as pd
import statsmodels.api as sm
from skbio import DistanceMatrix
from skbio.stats.distance import mantel
from itertools import combinations

# ====== 1. 读入四个矩阵 ======
D_phylo = pd.read_csv('D_phylo.csv', index_col=0)
D_seq   = pd.read_csv('D_sequence.csv', index_col=0)
D_PLM   = pd.read_csv('D_PLM_pocket8A.csv', index_col=0)
D_bind  = pd.read_csv('D_bind.csv', index_col=0)

order = list(D_phylo.index)
n = len(order)

# 对齐顺序
for D in [D_seq, D_PLM, D_bind]:
    D[:] = D.loc[order, order].values

print(f'n = {n} 个 GST，共 {n*(n-1)//2} 对\n')

# ====== 2. 成对 Mantel 检验 ======
dm_bind = DistanceMatrix(D_bind.values, ids=order)

matrices = {
    'D_phylo': D_phylo,
    'D_sequence': D_seq,
    'D_PLM': D_PLM,
}

print('=' * 55)
print('单变量 Mantel 检验 (vs D_bind)')
print('=' * 55)
for name, D in matrices.items():
    dm = DistanceMatrix(D.values, ids=order)
    r, p, _ = mantel(dm_bind, dm, method='pearson', permutations=9999)
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f'{name:12s}  r = {r:+.4f}  p = {p:.4f}  {sig}')

# ====== 3. 预测变量之间的相关（检查共线性）======
print('\n' + '=' * 55)
print('预测变量之间的 Mantel 相关')
print('=' * 55)
pred_names = ['D_phylo', 'D_sequence', 'D_PLM']
for a, b in combinations(pred_names, 2):
    dm_a = DistanceMatrix(matrices[a].values, ids=order)
    dm_b = DistanceMatrix(matrices[b].values, ids=order)
    r, p, _ = mantel(dm_a, dm_b, method='pearson', permutations=9999)
    print(f'{a:12s} ~ {b:12s}  r = {r:+.4f}  p = {p:.4f}')

# ====== 4. 矩阵回归 D_bind ~ D_phylo + D_sequence + D_PLM ======
# 把上三角拉直
idx = np.triu_indices(n, k=1)

y = D_bind.values[idx]
X_raw = np.column_stack([
    D_phylo.values[idx],
    D_seq.values[idx],
    D_PLM.values[idx],
])

# 标准化
X = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
y_std = (y - y.mean()) / y.std()

model = sm.OLS(y_std, sm.add_constant(X)).fit()
coef = model.params[1:]
r2 = model.rsquared

# 置换检验
n_perm = 9999
perm_coef = np.zeros((n_perm, X.shape[1]))

for k in range(n_perm):
    perm = np.random.permutation(n)
    D_perm = D_bind.values[np.ix_(perm, perm)]
    y_perm = D_perm[idx]
    y_perm = (y_perm - y_perm.mean()) / y_perm.std()
    m = sm.OLS(y_perm, sm.add_constant(X)).fit()
    perm_coef[k] = m.params[1:]

p_values = (np.sum(np.abs(perm_coef) >= np.abs(coef), axis=0) + 1) / (n_perm + 1)

print('\n' + '=' * 55)
print('矩阵回归: D_bind ~ D_phylo + D_sequence + D_PLM')
print('=' * 55)
print(f'R² = {r2:.4f}')
print(f'{"变量":12s}  {"标准化系数":>12s}  {"置换 p":>10s}')
print('-' * 55)
for name, c, p in zip(pred_names, coef, p_values):
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f'{name:12s}  {c:>+12.4f}  {p:>10.4f}  {sig}')

# ====== 5. 额外：只保留显著变量的简约模型 ======
print('\n' + '=' * 55)
print('简约模型对比')
print('=' * 55)

def fit_and_report(y, X_raw, var_names, n_perm=9999):
    X = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
    y_std = (y - y.mean()) / y.std()
    model = sm.OLS(y_std, sm.add_constant(X)).fit()
    coef = model.params[1:]
    r2 = model.rsquared

    perm_coef = np.zeros((n_perm, X.shape[1]))
    for k in range(n_perm):
        perm = np.random.permutation(n)
        D_perm = D_bind.values[np.ix_(perm, perm)]
        y_perm = D_perm[idx]
        y_perm = (y_perm - y_perm.mean()) / y_perm.std()
        m = sm.OLS(y_perm, sm.add_constant(X)).fit()
        perm_coef[k] = m.params[1:]
    p_values = (np.sum(np.abs(perm_coef) >= np.abs(coef), axis=0) + 1) / (n_perm + 1)

    print(f'\n模型: D_bind ~ {" + ".join(var_names)}')
    print(f'R² = {r2:.4f}')
    for name, c, p in zip(var_names, coef, p_values):
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f'  {name:12s}  coef = {c:+.4f}  p = {p:.4f}  {sig}')

# 只含 D_PLM
fit_and_report(y, D_PLM.values[idx].reshape(-1, 1), ['D_PLM'])
# 只含 D_phylo + D_PLM
fit_and_report(y, np.column_stack([D_phylo.values[idx], D_PLM.values[idx]]),
               ['D_phylo', 'D_PLM'])
# 全部
fit_and_report(y, X_raw, pred_names)
