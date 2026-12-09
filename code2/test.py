import pandas as pd
from Bio import SeqIO

# 检查 CSV
energy = pd.read_csv('./input/binding_energy.csv', sep=',')
print("CSV 总行数：", len(energy))
print("唯一 GST_ID 数：", energy['GST_ID'].nunique())
dup_csv = energy[energy['GST_ID'].duplicated(keep=False)]
if not dup_csv.empty:
    print("\nCSV 中重复的 GST_ID：")
    print(dup_csv.sort_values('GST_ID').to_string(index=False))

# 检查 FASTA
records = list(SeqIO.parse('./results/reference_anchored_msa.fasta', "fasta"))
ids_all = [rec.id for rec in records]
from collections import Counter
dup_fasta = [k for k, v in Counter(ids_all).items() if v > 1]
if dup_fasta:
    print("\nFASTA 中重复的 ID：", dup_fasta)
else:
    print("\nFASTA 无重复 ID。")
