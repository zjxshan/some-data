from Bio import AlignIO

MSA_FILE = "/home/sqs/beilin-2/code/results/gst_aligned_ref.fasta"
alignment = AlignIO.read(MSA_FILE, "fasta")

for rec in alignment:
    if "GST-36" in rec.id or "PtGSTF8" in rec.id:
        seq = str(rec.seq)
        count = 0
        for idx, aa in enumerate(seq):
            if aa != '-':
                count += 1
                if count == 35:
                    print(f"L35 对应的 MSA 列号: {idx+1}")
                    print(f"该列氨基酸: {aa}")
                if count == 12:
                    print(f"V12 对应的 MSA 列号: {idx+1}")
                if count == 16:
                    print(f"R16 对应的 MSA 列号: {idx+1}")
                if count == 108:
                    print(f"N108 对应的 MSA 列号: {idx+1}")
                if count == 112:
                    print(f"F112 对应的 MSA 列号: {idx+1}")
                if count == 115:
                    print(f"V115 对应的 MSA 列号: {idx+1}")
                if count == 175:
                    print(f"Y175 对应的 MSA 列号: {idx+1}")
        break
