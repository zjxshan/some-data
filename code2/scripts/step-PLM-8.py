import torch
import esm
import numpy as np
import pandas as pd
from Bio import SeqIO, AlignIO
from scipy.spatial.distance import pdist, squareform

# ====== 配置 ======
POCKET_8A = set()
POCKET_8A.update(range(7, 17))
POCKET_8A.update(range(32, 39))
POCKET_8A.update([40, 41])
POCKET_8A.update([53, 54, 55])
POCKET_8A.update([67, 68])
POCKET_8A.update([103, 104])
POCKET_8A.update(range(107, 122))
POCKET_8A.update([123, 124])
POCKET_8A.update([168, 169])
POCKET_8A.update(range(171, 177))
POCKET_8A.update([179, 180])
POCKET_POSITIONS = sorted(POCKET_8A)

# ====== 读入 ======
D_phylo = pd.read_csv('D_phylo.csv', index_col=0)
order = list(D_phylo.index)

seq_dict = {rec.id: str(rec.seq) for rec in SeqIO.parse('./input/gst_sequences.fasta', 'fasta')}
aln = AlignIO.read('reference_anchored_core.fasta', 'fasta')
aln_dict = {rec.id: str(rec.seq) for rec in aln}

# ====== 比对列号 -> 无 gap 位置 ======
def map_aln_to_ungapped(aln_seq, target_cols):
    target = set(target_cols)
    result = []
    pos = 0
    for col, aa in enumerate(aln_seq):
        if aa == '-':
            continue
        if col in target:
            result.append(pos)
        pos += 1
    return result

pocket_cols_0based = [p - 1 for p in POCKET_POSITIONS]
pocket_positions = {name: map_aln_to_ungapped(aln_dict[name], pocket_cols_0based) 
                    for name in order}

counts = [len(pocket_positions[n]) for n in order]
print(f'每条序列匹配到的 pocket 残基数:')
print(f'  最小: {min(counts)}, 最大: {max(counts)}, 平均: {np.mean(counts):.1f} / {len(POCKET_POSITIONS)}')

# ====== 加载 ESM-2 ======
print('\n加载 ESM-2 650M 模型...')
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f'使用设备: {device}')

# ====== 提取 pocket mean 嵌入 ======
batch_size = 8
all_emb = []

for start in range(0, len(order), batch_size):
    batch_names = order[start:start + batch_size]
    batch_seqs = [(name, seq_dict[name]) for name in batch_names]
    _, _, tokens = batch_converter(batch_seqs)
    tokens = tokens.to(device)

    with torch.no_grad():
        results = model(tokens, repr_layers=[33], return_contacts=False)
    reps = results['representations'][33]

    for i, name in enumerate(batch_names):
        seq_len = len(seq_dict[name])
        seq_reps = reps[i, 1:seq_len + 1]
        pos = pocket_positions[name]
        if len(pos) == 0:
            all_emb.append(np.zeros(seq_reps.shape[1]))
            continue
        emb = seq_reps[pos].mean(dim=0).cpu().numpy()
        all_emb.append(emb)

    del tokens, results, reps
    torch.cuda.empty_cache()

mean_emb = np.array(all_emb)
print(f'\npocket 嵌入矩阵形状: {mean_emb.shape}')

# ====== 保存 ======
np.save('plm_embeddings_pocket8A.npy', mean_emb)
D_PLM = squareform(pdist(mean_emb, metric='euclidean'))
D_PLM = pd.DataFrame(D_PLM, index=order, columns=order)
D_PLM.to_csv('D_PLM_pocket8A.csv')

n = len(order)
print(f'\nD_PLM_pocket8A 范围:')
print(f'  最小非零: {D_PLM.values[D_PLM.values > 0].min():.4f}')
print(f'  最大: {D_PLM.values.max():.4f}')
print(f'  平均: {D_PLM.values[np.triu_indices(n, k=1)].mean():.4f}')
