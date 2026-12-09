#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reference-anchored homologous-site alignment
=============================================

目的：
    将35条GST分别与8AGQ进行全局成对比对，
    并将每条GST投影到8AGQ的原始残基坐标体系（1-214）。

输出：
1. reference_anchored_core.fasta
   - 长度固定为8AGQ长度（214）
   - 每一列对应8AGQ的一个原始残基编号
   - GST相对于8AGQ的插入不进入该核心矩阵

2. reference_coords_mapping.csv
   - 记录 8AGQ position → GST sequence position 的映射

3. variable_positions.csv
   - 基于新坐标体系的可变位点列表（至少2种氨基酸，gap比例<20%）

4. alignment_qc.csv
   - 每条GST的比对统计（覆盖度、一致性、插入/缺失数）

5. coverage_matrix.csv
   - 每条GST在每个8AGQ位置的覆盖情况（氨基酸或-）

注意：
    该输出是 reference-coordinate projection，
    不是保留所有插入位点的完整MSA。
    插入片段的信息在QC中记录，但不出现在核心MSA中。
"""

import os
import sys
from pathlib import Path
import pandas as pd
from collections import Counter

from Bio import SeqIO
from Bio.Align import PairwiseAligner


# ============================================================
# 1. 配置区域（根据实际情况修改）
# ============================================================

# 输入文件路径
REF_FASTA = "/home/sqs/beilin-2/code3/input/pt_ref.fasta"
SEQ_FASTA = "/home/sqs/beilin-2/code3/input/gst_sequences.fasta"

# 输出目录
OUTPUT_DIR = "/home/sqs/beilin-2/code3/results"

# 比对参数（低同源性下建议使用更宽松的gap penalty）
MATCH_SCORE = 2
MISMATCH_SCORE = -1
OPEN_GAP_SCORE = -5
EXTEND_GAP_SCORE = -0.5

# 可变位点过滤参数
MIN_NON_GAP_FRACTION = 0.80
MIN_UNIQUE_AA = 2

# ============================================================
# 2. 无需修改以下内容
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_MSA = os.path.join(OUTPUT_DIR, "reference_anchored_core.fasta")
OUTPUT_COORDS = os.path.join(OUTPUT_DIR, "reference_coords_mapping.csv")
OUTPUT_QC = os.path.join(OUTPUT_DIR, "alignment_qc.csv")
OUTPUT_VARIABLE = os.path.join(OUTPUT_DIR, "variable_positions.csv")
OUTPUT_COVERAGE = os.path.join(OUTPUT_DIR, "coverage_matrix.csv")

# 标准氨基酸集合
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def check_input_files():
    """检查输入文件是否存在"""
    missing = []
    for path in [REF_FASTA, SEQ_FASTA]:
        if not os.path.exists(path):
            missing.append(path)
    if missing:
        print("错误：以下输入文件不存在：")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)


def read_sequences(fasta_path):
    """读取FASTA文件，返回记录列表"""
    return list(SeqIO.parse(fasta_path, "fasta"))


def setup_aligner():
    """配置PairwiseAligner"""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = MATCH_SCORE
    aligner.mismatch_score = MISMATCH_SCORE
    aligner.open_gap_score = OPEN_GAP_SCORE
    aligner.extend_gap_score = EXTEND_GAP_SCORE
    return aligner


def align_single_sequence(ref_seq, gst_seq, aligner, ref_len):
    """
    对单条序列进行比对，返回：
    - anchored: 投影到参考坐标的序列（长度=ref_len）
    - mapping: ref_position -> gst_position 的字典
    - stats: 比对统计信息
    """
    alignments = aligner.align(ref_seq, gst_seq)
    if len(alignments) == 0:
        return None, None, None

    best = alignments[0]
    coords = best.coordinates
    ref_coords = coords[0]
    gst_coords = coords[1]

    anchored = ["-" for _ in range(ref_len)]
    mapping = {}
    insertion_count = 0
    deletion_count = 0
    matched_positions = 0
    mismatch_count = 0

    for i in range(len(ref_coords) - 1):
        ref_start = int(ref_coords[i])
        ref_end = int(ref_coords[i + 1])
        gst_start = int(gst_coords[i])
        gst_end = int(gst_coords[i + 1])

        ref_block_len = ref_end - ref_start
        gst_block_len = gst_end - gst_start

        # Case 1: Match / mismatch block
        if ref_block_len > 0 and gst_block_len > 0:
            block_len = min(ref_block_len, gst_block_len)
            for j in range(block_len):
                ref_pos0 = ref_start + j
                gst_pos0 = gst_start + j
                ref_aa = ref_seq[ref_pos0]
                gst_aa = gst_seq[gst_pos0]

                anchored[ref_pos0] = gst_aa
                mapping[ref_pos0 + 1] = gst_pos0 + 1

                if ref_aa == gst_aa:
                    matched_positions += 1
                else:
                    mismatch_count += 1

        # Case 2: GST insertion (不进入核心矩阵)
        elif ref_block_len == 0 and gst_block_len > 0:
            insertion_count += gst_block_len

        # Case 3: GST deletion (保持 '-')
        elif ref_block_len > 0 and gst_block_len == 0:
            deletion_count += ref_block_len

    mapped_positions = sum(1 for x in anchored if x != "-")
    coverage = (mapped_positions / ref_len * 100) if ref_len > 0 else 0
    identity = (matched_positions / mapped_positions * 100) if mapped_positions > 0 else 0

    stats = {
        "mapped_positions": mapped_positions,
        "coverage": coverage,
        "identity": identity,
        "matches": matched_positions,
        "mismatches": mismatch_count,
        "deletions": deletion_count,
        "insertions": insertion_count,
        "score": best.score,
        "gst_length": len(gst_seq),
        "ref_len": ref_len,
    }

    return anchored, mapping, stats


def detect_variable_positions(anchored_sequences, ref_seq, ref_len):
    """
    检测可变位点：
    1. gap比例 < MIN_NON_GAP_FRACTION
    2. 至少包含 MIN_UNIQUE_AA 种氨基酸
    """
    variable_positions = []
    position_info = []

    for pos_idx in range(ref_len):
        col = [seq[pos_idx] for seq in anchored_sequences]
        non_gap = [aa for aa in col if aa != "-"]
        n_non_gap = len(non_gap)
        gap_fraction = (len(col) - n_non_gap) / len(col) if len(col) > 0 else 1.0

        # 只考虑标准氨基酸
        valid_aas = [aa for aa in non_gap if aa in STANDARD_AA]
        counter = Counter(valid_aas)
        n_unique = len(counter)

        if n_unique > 0:
            major_aa, major_count = counter.most_common(1)[0]
            major_freq = major_count / len(valid_aas) if len(valid_aas) > 0 else 0
        else:
            major_aa = "-"
            major_freq = 0

        is_variable = (gap_fraction <= (1 - MIN_NON_GAP_FRACTION)) and (n_unique >= MIN_UNIQUE_AA)

        position_info.append({
            "8AGQ_Position": pos_idx + 1,
            "8AGQ_AA": ref_seq[pos_idx],
            "N_NonGap": n_non_gap,
            "Gap_Fraction": gap_fraction,
            "N_Unique_AA": n_unique,
            "Unique_AA": "".join(sorted(counter.keys())),
            "Major_AA": major_aa,
            "Major_Frequency": major_freq,
            "Variable": is_variable,
        })

        if is_variable:
            variable_positions.append(pos_idx + 1)

    return variable_positions, pd.DataFrame(position_info)


def main():
    print("=" * 70)
    print("Reference-Anchored Alignment")
    print("=" * 70)

    # 1. 检查输入文件
    check_input_files()

    # 2. 读取序列
    ref_record = read_sequences(REF_FASTA)[0]
    ref_seq = str(ref_record.seq).upper()
    ref_len = len(ref_seq)
    print(f"\nReference ID: {ref_record.id}")
    print(f"Reference length: {ref_len}")

    gst_records = read_sequences(SEQ_FASTA)
    print(f"GST sequences: {len(gst_records)}")

    # 3. 设置比对器
    aligner = setup_aligner()

    # 4. 逐条比对
    mapping_records = []
    qc_records = []
    anchored_sequences = []
    anchored_seq_dict = {}

    total = len(gst_records)
    for idx, record in enumerate(gst_records, 1):
        gst_id = record.id
        gst_seq = str(record.seq).upper()

        print(f"\n[{idx}/{total}] Processing: {gst_id} (len={len(gst_seq)})")

        anchored, mapping, stats = align_single_sequence(ref_seq, gst_seq, aligner, ref_len)

        if anchored is None:
            print(f"  WARNING: Alignment failed for {gst_id}")
            continue

        anchored_seq = "".join(anchored)
        anchored_sequences.append(anchored_seq)
        anchored_seq_dict[gst_id] = anchored_seq

        # 保存详细映射
        for ref_pos in range(1, ref_len + 1):
            gst_pos = mapping.get(ref_pos, None)
            ref_aa = ref_seq[ref_pos - 1]
            if gst_pos is not None:
                gst_aa = gst_seq[gst_pos - 1]
                status = "mapped"
            else:
                gst_aa = "-"
                status = "gap"
            mapping_records.append({
                "GST_ID": gst_id,
                "8AGQ_Position": ref_pos,
                "8AGQ_AA": ref_aa,
                "GST_Position": gst_pos,
                "GST_AA": gst_aa,
                "Status": status,
            })

        # 保存QC
        qc_records.append({
            "GST_ID": gst_id,
            "GST_Length": stats["gst_length"],
            "Reference_Length": stats["ref_len"],
            "Mapped_Positions": stats["mapped_positions"],
            "Coverage_Percent": round(stats["coverage"], 2),
            "Identity_Percent": round(stats["identity"], 2),
            "Matches": stats["matches"],
            "Mismatches": stats["mismatches"],
            "Deletions": stats["deletions"],
            "Insertions": stats["insertions"],
            "Alignment_Score": round(stats["score"], 3),
        })

        print(f"  Coverage: {stats['coverage']:.2f}%, Identity: {stats['identity']:.2f}%")

    print(f"\n成功对齐: {len(anchored_sequences)}/{total} 条序列")

    # 5. 检测可变位点
    print("\n检测可变位点...")
    variable_positions, pos_info_df = detect_variable_positions(anchored_sequences, ref_seq, ref_len)
    print(f"  找到 {len(variable_positions)} 个可变位点")

    # 6. 保存FASTA
    with open(OUTPUT_MSA, "w") as f:
        f.write(f">8AGQ\n{ref_seq}\n")
        for gst_id, seq in anchored_seq_dict.items():
            f.write(f">{gst_id}\n{seq}\n")
    print(f"\n✅ MSA保存至: {OUTPUT_MSA}")

    # 7. 保存映射表
    mapping_df = pd.DataFrame(mapping_records)
    mapping_df.to_csv(OUTPUT_COORDS, index=False)
    print(f"✅ 坐标映射保存至: {OUTPUT_COORDS}")

    # 8. 保存QC
    qc_df = pd.DataFrame(qc_records)
    qc_df.to_csv(OUTPUT_QC, index=False)
    print(f"✅ QC报告保存至: {OUTPUT_QC}")

    # 9. 保存可变位点
    pos_info_df.to_csv(OUTPUT_VARIABLE, index=False)
    print(f"✅ 可变位点信息保存至: {OUTPUT_VARIABLE}")

    # 10. 保存覆盖矩阵
    coverage_rows = []
    for gst_id, seq in anchored_seq_dict.items():
        row = {"GST_ID": gst_id}
        for pos, aa in enumerate(seq, 1):
            row[f"8AGQ_{pos}"] = aa
        coverage_rows.append(row)
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(OUTPUT_COVERAGE, index=False)
    print(f"✅ 覆盖矩阵保存至: {OUTPUT_COVERAGE}")

    # 11. 打印摘要
    print("\n" + "=" * 70)
    print("对齐完成摘要")
    print("=" * 70)
    print(f"参考序列: {ref_record.id} (长度: {ref_len})")
    print(f"GST序列数: {len(gst_records)}")
    print(f"成功对齐: {len(anchored_sequences)}")
    print(f"可变位点数: {len(variable_positions)}")
    print(f"可变位点比例: {len(variable_positions)/ref_len*100:.2f}%")

    # 打印QC统计
    print("\nQC统计:")
    print(f"  平均覆盖度: {qc_df['Coverage_Percent'].mean():.2f}%")
    print(f"  平均一致性: {qc_df['Identity_Percent'].mean():.2f}%")
    print(f"  总插入数: {qc_df['Insertions'].sum()}")
    print(f"  总缺失数: {qc_df['Deletions'].sum()}")

    # 打印可变位点列表
    if variable_positions:
        print(f"\n可变位点 (8AGQ编号): {variable_positions[:20]}{'...' if len(variable_positions)>20 else ''}")

    print("\n输出文件:")
    print(f"  MSA: {OUTPUT_MSA}")
    print(f"  坐标映射: {OUTPUT_COORDS}")
    print(f"  QC: {OUTPUT_QC}")
    print(f"  可变位点: {OUTPUT_VARIABLE}")
    print(f"  覆盖矩阵: {OUTPUT_COVERAGE}")


if __name__ == "__main__":
    main()
