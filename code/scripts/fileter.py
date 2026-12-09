#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
from Bio import AlignIO

BASE_DIR = Path(__file__).resolve().parents[1]
MSA_FILE = BASE_DIR / "results" / "gst_aligned.fasta"
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GAP_THRESHOLD = 0.20
MAJOR_FREQ_THRESHOLD = 0.95
POCKET_POSITIONS = [36, 37, 38, 60, 143, 146, 147, 150, 151, 155, 214, 218]

print("="*70)
print("MSA 列过滤 (使用 Biopython)")
print("="*70)

# 使用 Biopython 读取 MSA
alignment = AlignIO.read(MSA_FILE, "fasta")
n_seq = len(alignment)
n_col = alignment.get_alignment_length()
print(f"原始 MSA：{n_seq} 条序列 × {n_col} 列")

# 提取序列矩阵（字符列表）
seqs = [list(str(rec.seq).upper()) for rec in alignment]

records = []
for col_idx in range(n_col):
    col = [seq[col_idx] for seq in seqs]
    total = len(col)
    gap_count = col.count('-')
    gap_ratio = gap_count / total
    aa_list = [aa for aa in col if aa != '-']
    if not aa_list:
        records.append({
            'MSA_Position': col_idx + 1,
            'Gap_Ratio': gap_ratio,
            'Unique_AA': 0,
            'Major_AA': '-',
            'Major_Freq': 1.0,
            'Is_Pocket': col_idx + 1 in POCKET_POSITIONS,
            'Keep': False,
            'Reason': 'All_gap'
        })
        continue
    counter = Counter(aa_list)
    unique_aa = len(counter)
    major_aa, major_count = counter.most_common(1)[0]
    major_freq = major_count / len(aa_list)
    records.append({
        'MSA_Position': col_idx + 1,
        'Gap_Ratio': gap_ratio,
        'Unique_AA': unique_aa,
        'Major_AA': major_aa,
        'Major_Freq': major_freq,
        'Is_Pocket': col_idx + 1 in POCKET_POSITIONS,
        'Keep': False,
        'Reason': ''
    })

df = pd.DataFrame(records)

def apply_filter(row):
    pos = row['MSA_Position']
    if pos in POCKET_POSITIONS:
        return True, 'Pocket_forced'
    if row['Gap_Ratio'] > GAP_THRESHOLD:
        return False, f'Gap_{row["Gap_Ratio"]:.2f}'
    if row['Unique_AA'] <= 1:
        return False, 'Conservative'
    if row['Major_Freq'] > MAJOR_FREQ_THRESHOLD:
        return False, f'LowVar_major_{row["Major_Freq"]:.2f}'
    return True, 'Pass'

df[['Keep', 'Reason']] = df.apply(
    lambda r: pd.Series(apply_filter(r)), axis=1
)

kept_positions = sorted(df[df['Keep']]['MSA_Position'].tolist())
removed_positions = sorted(df[~df['Keep']]['MSA_Position'].tolist())

print(f"\n过滤后保留列数：{len(kept_positions)}")
print(f"移除列数：{len(removed_positions)}")

pocket_df = df[df['Is_Pocket']]
print("\n🔍 12 个口袋残基过滤状态：")
for _, row in pocket_df.iterrows():
    print(f"  MSA {row['MSA_Position']}: Keep={row['Keep']} ({row['Reason']})")

with open(OUTPUT_DIR / "filtered_positions.txt", 'w') as f:
    f.write('\n'.join(map(str, kept_positions)))

df.to_csv(OUTPUT_DIR / "filtered_msa_stats.csv", index=False)

print(f"\n✅ 保留列号已保存至：{OUTPUT_DIR / 'filtered_positions.txt'}")
print(f"✅ 统计表已保存至：{OUTPUT_DIR / 'filtered_msa_stats.csv'}")
