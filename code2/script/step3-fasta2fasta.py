#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys

# 花青素 8 Å pocket residues（8AGQ numbering, 1-based）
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

# 转为 0-based 索引
POCKET_0 = {p - 1 for p in POCKET_8A}


def read_fasta(path):
    """读取 FASTA，返回 [(header, sequence), ...]"""
    records = []
    header = None
    seq_chunks = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_chunks)))
                header = line[1:].strip()
                seq_chunks = []
            else:
                seq_chunks.append(line)

    if header is not None:
        records.append((header, "".join(seq_chunks)))

    return records


def write_fasta(records, path, width=60):
    """写出 FASTA，每行 60 个字符"""
    with open(path, "w", encoding="utf-8") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), width):
                f.write(seq[i:i + width] + "\n")


def main():
    infile = sys.argv[1] if len(sys.argv) > 1 else "results/core_high_identity.fasta"
    outfile = sys.argv[2] if len(sys.argv) > 2 else "results/8AGQ_nonpocket_mutated.fasta"

    records = read_fasta(infile)

    # 找 8AGQ 参考序列
    ref_header = None
    ref_seq = None

    for header, seq in records:
        if header.split()[0] == "8AGQ":
            ref_header = header
            ref_seq = seq
            break

    if ref_seq is None:
        raise ValueError("未找到 8AGQ 参考序列")

    if "-" in ref_seq:
        raise ValueError("8AGQ 参考序列中含 gap，请确认编号方式。")

    ref_len = len(ref_seq)
    out_records = []

    for header, seq in records:
        # 8AGQ 自身保持不变
        if header == ref_header:
            out_records.append((header, seq))
            continue

        # 必须与 8AGQ 等长，才能按列替换
        if len(seq) != ref_len:
            raise ValueError(
                f"{header} 长度为 {len(seq)}，与 8AGQ 长度 {ref_len} 不一致。\n"
                "请先用 MAFFT / Clustal Omega / MUSCLE 做多序列比对，使所有序列等长并按列对齐。"
            )

        chars = list(seq)

        for i, ref_aa in enumerate(ref_seq):
            # 非 pocket 位点：替换为 8AGQ 的残基
            if i not in POCKET_0:
                chars[i] = ref_aa
            # pocket 位点：保留原残基，不替换

        out_records.append((header, "".join(chars)))

    write_fasta(out_records, outfile)
    print(f"完成：{infile} -> {outfile}")


if __name__ == "__main__":
    main()
