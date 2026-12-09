import torch
import esm
import numpy as np
import pandas as pd
from Bio import SeqIO, AlignIO
from scipy.spatial.distance import pdist, squareform

# ================= 配置 =================
POCKET_POSITIONS = [11, 12, 13, 35, 108, 111, 112, 115, 116, 120, 172, 175]

# 位置编号方式：
# 'alignment'  = 比对中的列号（1-based）
# 'reference'  = 第一条序列的残基位置（无 gap）
POSITION_TYPE = 'alignment'
# ========================================

# ====== 1. 读入 ======
D_phylo = pd.read_csv('D_phylo.csv', index_col=0)
order = list(D_phylo.index)

seq_dict = {rec.id: str(rec.seq) for rec in SeqIO.parse('./input/gst_sequences.fasta', 'fasta')}
aln = AlignIO.read('reference_anchored_core.fasta', 'fasta')
aln_dict = {rec.id: str(rec.seq) for rec in aln}

missing = set(order) - set(seq_dict.keys())
if missing:
    raise ValueError(f'sequences.fasta 缺少: {missing}')

# ====== 2. 把"比对列号"映射到"无 gap 序列位置" ======
def map_alignment_to_ungapped(aln_seq, target_cols):
    """target_cols 是 0-based 比对列号集合，返回无 gap 序列中的 0-based 位置"""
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

# ====== 3. 计算每条序列的 pocket 残基位置 ======
pocket_positions = {}

if POSITION_TYPE == 'alignment':
    # 直接当作比对列号
    aln_cols = [p - 1 for p in POCKET_POSITIONS]  # 转 0-based
    for name in order:
        pocket_positions[name] = map_alignment_to_ungapped(aln_dict[name], aln_cols)

elif POSITION_TYPE == 'reference':
    # 先找参考序列（第一条），建立"参考位置 -> 比对列号"映射
    ref_name = order[0]
    ref_aln = aln_dict[ref_name]
    ref_pos_to_col = {}
    pos = 0
    for col, aa in enumerate(ref_aln):
        if aa != '-':
            ref_pos_to_col[pos] = col
            pos += 1

    # 把 POCKET_POSITIONS（1-based 参考位置）转成比对列号
    target_cols = [ref_pos_to_col[p - 1] for p in POCKET_POSITIONS]

    # 再映射到每条序列的无 gap 位置
    for name in order:
        pocket_positions[name] = map_alignment_to_ungapped(aln_dict[name], set(target_cols))

# ====== 4. 检查每条序列匹配到几个 pocket 残基 ======
print('每条序列匹配到的 pocket 残基数:')
for name in order:
    print(f'  {name}: {len(pocket_positions[name])} / {len(POCKET_POSITIONS)}')

# ====== 5. 加载 ESM-2 ======
print('\n加载 ESM-2 650M 模型...')
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f'使用设备: {device}')

# ====== 6. 提取 pocket 残基的 mean 嵌入 ======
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
        seq_reps = reps[i, 1:seq_len + 1]     # 去掉 BOS/EOS
        pos = pocket_positions[name]
        if len(pos) == 0:
            print(f'警告: {name} 在 pocket 位点上没有残基')
            all_emb.append(np.zeros(seq_reps.shape[1]))
            continue
        pocket_reps = seq_reps[pos]            # (n_pocket, 1280)
        emb = pocket_reps.mean(dim=0).cpu().numpy()
        all_emb.append(emb)

    del tokens, results, reps
    torch.cuda.empty_cache()

mean_emb = np.array(all_emb)
print(f'\npocket 嵌入矩阵形状: {mean_emb.shape}')

# ====== 7. 保存并计算距离 ======
np.save('plm_embeddings_pocket.npy', mean_emb)

D_PLM_pocket = squareform(pdist(mean_emb, metric='euclidean'))
D_PLM_pocket = pd.DataFrame(D_PLM_pocket, index=order, columns=order)
D_PLM_pocket.to_csv('D_PLM_pocket.csv')
print('已保存 D_PLM_pocket.csv')

n = len(order)
print(f'\nD_PLM_pocket 范围:')
print(f'  最小非零: {D_PLM_pocket.values[D_PLM_pocket.values > 0].min():.4f}')
print(f'  最大: {D_PLM_pocket.values.max():.4f}')
print(f'  平均: {D_PLM_pocket.values[np.triu_indices(n, k=1)].mean():.4f}')
