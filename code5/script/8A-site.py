# generate_mapping.py
from Bio import SeqIO
from Bio.Align import PairwiseAligner
import pandas as pd

# 8AGQ 参考序列
pdb_seq = str(next(SeqIO.parse('pt_ref.fasta', 'fasta')).seq)

POCKET_8A = sorted(set(
    list(range(7, 17)) + list(range(32, 39)) + [40, 41] +
    [53, 54, 55] + [67, 68] + [103, 104] +
    list(range(107, 122)) + [123, 124] + [168, 169] +
    list(range(171, 177)) + [179, 180]
))

kept = ['GST01', 'GST02', 'GST04', 'GST06', 'GST07', 'GST08', 'GST09',
        'GST10', 'GST11', 'GST12', 'GST13', 'GST14', 'GST15', 'GST16',
        'GST17', 'GST18', 'GST19', 'GST20', 'GST21', 'GST22', 'GST23',
        'GST24', 'GST25', 'GST26', 'GST27', 'GST28', 'GST29', 'GST30']

aligner = PairwiseAligner()
aligner.mode = 'global'
aligner.match_score = 1
aligner.mismatch_score = -1
aligner.open_gap_score = -2
aligner.extend_gap_score = -1

mapping = {}
for rec in SeqIO.parse('core_high_identity.fasta', 'fasta'):
    if rec.id not in kept:
        continue
    gst_seq = str(rec.seq)
    best = aligner.align(pdb_seq, gst_seq)[0]

    pos_map = {}
    pdb_pos = gst_pos = 0
    for a, b in zip(best[0], best[1]):
        if a != '-':
            pdb_pos += 1
        if b != '-':
            gst_pos += 1
        if a != '-' and b != '-':
            pos_map[pdb_pos] = gst_pos

    # 53 个 pocket 位点在 GST 中的位置（1-based）
    pocket_in_gst = [pos_map.get(p, None) for p in POCKET_8A]
    mapping[rec.id] = pocket_in_gst

mapping_df = pd.DataFrame(mapping, index=POCKET_8A).T
mapping_df.columns = [f'pocket_{p}' for p in POCKET_8A]
mapping_df.to_csv('pocket_position_mapping.csv')
print('已保存 pocket_position_mapping.csv')
print(mapping_df.head())
