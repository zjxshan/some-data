import torch
import esm
import numpy as np
import pandas as pd
from Bio import SeqIO
from scipy.spatial.distance import pdist, squareform

# ====== 1. 读序列，按 D_phylo 顺序重排 ======
D_phylo = pd.read_csv('D_phylo.csv', index_col=0)
order = list(D_phylo.index)

seq_dict = {rec.id: str(rec.seq) for rec in SeqIO.parse('./input/gst_sequences.fasta', 'fasta')}

missing = set(order) - set(seq_dict.keys())
if missing:
    raise ValueError(f'sequences.fasta 缺少: {missing}')

seqs_ordered = [(name, seq_dict[name]) for name in order]
print(f'共 {len(seqs_ordered)} 条序列')
print(f'序列长度范围: {min(len(s) for _, s in seqs_ordered)} - {max(len(s) for _, s in seqs_ordered)}')

# ====== 2. 加载 ESM-2 650M 模型 ======
print('\n加载 ESM-2 650M 模型...')
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f'使用设备: {device}')

# ====== 3. 分批提取 mean 嵌入 ======
batch_size = 8  # 如果显存不够就调小，比如 4 或 2
all_emb = []

for start in range(0, len(seqs_ordered), batch_size):
    batch = seqs_ordered[start:start + batch_size]
    _, _, tokens = batch_converter(batch)
    tokens = tokens.to(device)

    with torch.no_grad():
        results = model(tokens, repr_layers=[33], return_contacts=False)

    reps = results['representations'][33]  # (batch, seq_len+2, 1280)

    for i, (name, seq) in enumerate(batch):
        # 排除 BOS/EOS：reps[i, 1:len(seq)+1]
        emb = reps[i, 1:len(seq) + 1].mean(dim=0).cpu().numpy()
        all_emb.append(emb)

    print(f'  已处理 {min(start + batch_size, len(seqs_ordered))}/{len(seqs_ordered)} 条')

    # 清显存，防止累积
    del tokens, results, reps
    torch.cuda.empty_cache()

mean_emb = np.array(all_emb)
print(f'\n嵌入矩阵形状: {mean_emb.shape}')

# 保存嵌入，方便以后复用（调层数、换 pooling 方式时不用重跑）
np.save('plm_embeddings.npy', mean_emb)
pd.DataFrame(mean_emb, index=order).to_csv('plm_embeddings.csv')

# ====== 4. 计算 D_PLM ======
D_PLM = squareform(pdist(mean_emb, metric='euclidean'))
D_PLM = pd.DataFrame(D_PLM, index=order, columns=order)
D_PLM.to_csv('D_PLM.csv')
print('已保存 D_PLM.csv')

# ====== 5. 快速检查 ======
n = len(order)
print(f'\nD_PLM 范围:')
print(f'  最小非零: {D_PLM.values[D_PLM.values > 0].min():.4f}')
print(f'  最大: {D_PLM.values.max():.4f}')
print(f'  平均: {D_PLM.values[np.triu_indices(n, k=1)].mean():.4f}')
