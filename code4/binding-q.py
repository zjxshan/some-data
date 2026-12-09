import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

D_bind = pd.read_csv('D_bind.csv', index_col=0)
n = len(D_bind)
idx = np.triu_indices(n, k=1)
vals = D_bind.values[idx]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(vals, bins=30, edgecolor='black')
plt.xlabel('D_bind')
plt.title('D_bind 分布')

plt.subplot(1, 2, 2)
B = pd.read_csv('./input/binding_energy.csv')['Binding_Energy'].values
plt.hist(B, bins=15, edgecolor='black')
plt.xlabel('Binding_Energy')
plt.title('结合能分布')
plt.tight_layout()
plt.savefig('binding_distribution.png', dpi=150)
plt.show()

print(f'B 的标准差: {B.std():.4f}')
print(f'B 的范围: {B.min():.4f} - {B.max():.4f}')
