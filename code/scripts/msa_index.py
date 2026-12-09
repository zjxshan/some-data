from Bio import AlignIO

# 读取新MSA
alignment = AlignIO.read("results/gst_aligned_ref.fasta", "fasta")

# 查找PtGSTF8序列（根据您的FASTA头修改）
ref_record = None
for rec in alignment:
    if "GST-36" in rec.id:
        ref_record = rec
        break

if not ref_record:
    print("未找到GST-36参考序列！请检查FASTA头名称。")
else:
    seq = str(ref_record.seq).upper()
    print(f"参考序列长度（含gap）: {len(seq)}")
    
    # 关键残基在PtGSTF8原始序列中的位置（1-based）
    target_positions = [12, 16, 108, 112, 115, 175]
    real_count = 0
    print("\n文献位置 -> MSA列号（1-based）:")
    for idx, aa in enumerate(seq):
        if aa != '-':
            real_count += 1
            if real_count in target_positions:
                msa_col = idx + 1
                print(f"{real_count} ({aa}) -> MSA列: {msa_col}")
