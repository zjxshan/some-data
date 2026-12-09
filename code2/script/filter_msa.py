#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按比对 Identity 筛选高同源序列，重新生成核心 MSA
================================================
输入:
    results/alignment_qc.csv
    results/reference_anchored_core.fasta
    input/binding_energy.csv

输出:
    results/core_high_identity.fasta
    input/binding_energy_high_identity.csv
    results/filter_summary.txt
"""

import os
import pandas as pd
from Bio import SeqIO

# ============================================================
# 配置
# ============================================================
QC_FILE = "results/alignment_qc.csv"
MSA_FILE = "results/reference_anchored_core.fasta"
ENERGY_FILE = "input/binding_energy.csv"

OUTPUT_DIR = "results"
OUTPUT_MSA = os.path.join(OUTPUT_DIR, "core_high_identity.fasta")
OUTPUT_ENERGY = "input/binding_energy_high_identity.csv"
OUTPUT_SUMMARY = os.path.join(OUTPUT_DIR, "filter_summary.txt")

IDENTITY_THRESHOLD = 55.0  # 保留 Identity >= 55% 的序列
REF_ID = "8AGQ"

# ============================================================
# 1. 读取 QC，筛选高 Identity 序列
# ============================================================
qc = pd.read_csv(QC_FILE)
print("原始序列数:", len(qc))

high = qc[qc["Identity_Percent"] >= IDENTITY_THRESHOLD].copy()
high_ids = set(high["GST_ID"].tolist())
print(f"Identity >= {IDENTITY_THRESHOLD}% 的序列数: {len(high_ids)}")

removed = qc[qc["Identity_Percent"] < IDENTITY_THRESHOLD]
print(f"\n剔除的序列 ({len(removed)} 条):")
print(removed[["GST_ID", "Identity_Percent", "Coverage_Percent"]].to_string(index=False))

# ============================================================
# 2. 从核心 MSA 中提取保留序列
# ============================================================
records = list(SeqIO.parse(MSA_FILE, "fasta"))
kept_records = []
ref_record = None

for rec in records:
    if rec.id == REF_ID:
        ref_record = rec
        continue
    if rec.id in high_ids:
        kept_records.append(rec)

print(f"\n核心 MSA 中保留的 GST 序列数: {len(kept_records)}")

# 写入新 FASTA（参考序列在前）
with open(OUTPUT_MSA, "w") as f:
    f.write(f">{ref_record.id}\n{ref_record.seq}\n")
    for rec in kept_records:
        f.write(f">{rec.id}\n{rec.seq}\n")
print(f"新核心 MSA 已保存: {OUTPUT_MSA}")

# ============================================================
# 3. 同步筛选 binding_energy.csv
# ============================================================
energy = pd.read_csv(ENERGY_FILE)
energy = energy[["GST_ID", "Binding_Energy"]].dropna()
energy_high = energy[energy["GST_ID"].isin(high_ids)].copy()

# 检查是否所有保留序列都有结合能
missing = high_ids - set(energy_high["GST_ID"])
if missing:
    print(f"\n警告：以下序列缺少结合能数据: {missing}")

energy_high.to_csv(OUTPUT_ENERGY, index=False)
print(f"新结合能文件已保存: {OUTPUT_ENERGY}")
print(f"  含 {len(energy_high)} 条记录")

# ============================================================
# 4. 输出汇总
# ============================================================
with open(OUTPUT_SUMMARY, "w") as f:
    f.write("Identity-based Filtering Summary\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Identity threshold: >= {IDENTITY_THRESHOLD}%\n")
    f.write(f"Original sequences: {len(qc)}\n")
    f.write(f"Kept sequences: {len(high_ids)}\n")
    f.write(f"Removed sequences: {len(removed)}\n\n")
    f.write("Kept sequences:\n")
    f.write(high[["GST_ID", "Identity_Percent", "Coverage_Percent",
                  "Mismatches", "Insertions", "Deletions"]].to_string(index=False))
    f.write("\n\nRemoved sequences:\n")
    f.write(removed[["GST_ID", "Identity_Percent", "Coverage_Percent"]].to_string(index=False))

print("\n" + "=" * 60)
print("筛选完成")
print("=" * 60)
print(f"保留 {len(high_ids)} 条序列，剔除 {len(removed)} 条")
print(f"\n保留序列的 Identity 范围: {high['Identity_Percent'].min():.1f}% – {high['Identity_Percent'].max():.1f}%")
print(f"平均 Identity: {high['Identity_Percent'].mean():.1f}%")
