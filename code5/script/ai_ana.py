"""
AI 辅助分析 GST 花青素结合能候选位点
三个 stage 独立可跑：
  python ai_analysis.py stage1   # ESM-1v 零样本突变打分
  python ai_analysis.py stage2   # ESM-2 嵌入 + Ridge 回归
  python ai_analysis.py stage3   # 残基物理化学性质
  python ai_analysis.py all      # 全部跑
"""

import os
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from itertools import combinations

# ============================================================
# 配置
# ============================================================
FASTA_FILE = 'core_high_identity.fasta'
ENERGY_FILE = 'binding_energy.csv'
MAPPING_FILE = 'pocket_position_mapping.csv'
STAT_RESULT_DIR = 'explore_out_v2'   # v2 统计结果目录
OUTDIR = 'ai_out'
os.makedirs(OUTDIR, exist_ok=True)

KEPT = ['GST01', 'GST02', 'GST04', 'GST06', 'GST07', 'GST08', 'GST09',
        'GST10', 'GST11', 'GST12', 'GST13', 'GST14', 'GST15', 'GST16',
        'GST17', 'GST18', 'GST19', 'GST20', 'GST21', 'GST22', 'GST23',
        'GST24', 'GST25', 'GST26', 'GST27', 'GST28', 'GST29', 'GST30']

POCKET_8A = sorted(set(
    list(range(7, 17)) + list(range(32, 39)) + [40, 41] +
    [53, 54, 55] + [67, 68] + [103, 104] +
    list(range(107, 122)) + [123, 124] + [168, 169] +
    list(range(171, 177)) + [179, 180]
))

# ============================================================
# 工具函数
# ============================================================
def load_data():
    """加载序列、结合能、位置映射"""
    from Bio import SeqIO
    seqs = {rec.id: str(rec.seq) for rec in SeqIO.parse(FASTA_FILE, 'fasta')}
    seqs = {k: seqs[k] for k in KEPT}
    pheno = pd.read_csv(ENERGY_FILE).set_index('GST_ID')
    scores = pheno.loc[KEPT, 'Binding_Energy'].to_dict()
    mapping = pd.read_csv(MAPPING_FILE, index_col=0)
    mapping.columns = [str(p) for p in POCKET_8A]
    return seqs, scores, mapping


def get_pocket_residues(seqs, mapping, gst_id):
    """返回该 GST 在 POCKET_8A 各位点的氨基酸"""
    res = {}
    for pos in POCKET_8A:
        mp = mapping.loc[gst_id, str(pos)]
        if pd.isna(mp):
            continue
        mp = int(mp)
        if mp - 1 >= len(seqs[gst_id]):
            continue
        res[pos] = seqs[gst_id][mp - 1]
    return res


# ============================================================
# Stage 1: ESM-1v 零样本突变打分
# ============================================================
def stage1_esm1v():
    import torch
    import esm
    print('=' * 70)
    print('[Stage 1] ESM-1v 零样本突变打分（仅使用1个模型：esm1v_t33_650M_UR90S_1）')
    print('=' * 70)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备: {device}')
    seqs, scores, mapping = load_data()
    print(f'加载 {len(seqs)} 条序列，{len(POCKET_8A)} 个口袋位点')

    # ========== 只加载 1 个ESM1v模型 ==========
    print(f'\n--- 加载 ESM-1v 模型 1/1 ---')
    model, alphabet = getattr(esm.pretrained, f'esm1v_t33_650M_UR90S_1')()
    model.eval()
    model = model.to(device)
    batch_converter = alphabet.get_batch_converter()
    lp_dict = {}
    for gst_id, seq in seqs.items():
        data = [(gst_id, seq)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)
        with torch.no_grad():
            logits = model(tokens)['logits']
        # 去掉 BOS 和 EOS，得到 [L, vocab_size] 的 log 概率
        log_probs = torch.log_softmax(
            logits[0, 1:-1, :], dim=-1
        ).cpu().numpy()
        lp_dict[gst_id] = log_probs
    # 单模型，直接存成列表只有一项
    all_logprobs = [lp_dict]
    all_alphabets = [alphabet]

    # 卸载模型，释放显存
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()

    print('\nESM-1v单模型前向完成，开始计算配对评分...')
    # 遍历所有配对，对每个差异位点计算 ESM-1v 评分
    records = []
    for g1, g2 in combinations(KEPT, 2):
        e1, e2 = scores[g1], scores[g2]
        d_score = abs(e1 - e2)
        high_gst = g1 if e1 >= e2 else g2
        low_gst = g2 if e1 >= e2 else g1
        res1 = get_pocket_residues(seqs, mapping, g1)
        res2 = get_pocket_residues(seqs, mapping, g2)
        for pos in POCKET_8A:
            if pos not in res1 or pos not in res2:
                continue
            aa1, aa2 = res1[pos], res2[pos]
            if aa1 == aa2:
                continue
            # 方向性：高分方残基 > 低分方残基
            aa_high = res1[pos] if e1 >= e2 else res2[pos]
            aa_low = res2[pos] if e1 >= e2 else res1[pos]
            # 用 high_gst 全长序列作为 wild-type
            mp_high = mapping.loc[high_gst, str(pos)]
            if pd.isna(mp_high):
                continue
            mp_high = int(mp_high)
            # ========== 只取第0个模型（唯一的模型）==========
            per_model = []
            k = 0
            lp = all_logprobs[k][high_gst]
            alphabet = all_alphabets[k]
            if mp_high - 1 >= lp.shape[0]:
                continue
            idx_high = alphabet.get_idx(aa_high)
            idx_low = alphabet.get_idx(aa_low)
            s = lp[mp_high - 1, idx_low] - lp[mp_high - 1, idx_high]
            per_model.append(s)

            if not per_model:
                continue
            records.append({
                'gst1': g1, 'gst2': g2,
                'score1': e1, 'score2': e2,
                'd_score': d_score,
                'pos': pos,
                'aa_high': aa_high,
                'aa_low': aa_low,
                'high_low_mut': f'{pos}:{aa_high}>{aa_low}',
                'esm1v_mean': float(np.mean(per_model)),
                'esm1v_std': float(np.std(per_model)),
                'esm1v_per_model': ';'.join(f'{x:.3f}' for x in per_model),
            })
    df = pd.DataFrame(records)
    df.to_csv(f'{OUTDIR}/esm1v_per_pair_site.csv', index=False)
    print(f'[输出] {OUTDIR}/esm1v_per_pair_site.csv ({len(df)} 行)')
    # 聚合到突变级别
    agg = df.groupby('high_low_mut').agg(
        n_pairs=('d_score', 'count'),
        mean_d_score=('d_score', 'mean'),
        median_d_score=('d_score', 'median'),
        esm1v_mean=('esm1v_mean', 'mean'),
        esm1v_std=('esm1v_mean', 'std'),
    ).reset_index().sort_values('n_pairs', ascending=False)
    agg.to_csv(f'{OUTDIR}/esm1v_mutation_summary.csv', index=False)
    print(f'[输出] {OUTDIR}/esm1v_mutation_summary.csv ({len(agg)} 个突变)')
    # 与统计结果合并（如果有）
    stat_file = os.path.join(STAT_RESULT_DIR, 'permutation_test_gst_level.csv')
    if os.path.exists(stat_file):
        stat = pd.read_csv(stat_file)
        merged = agg.merge(stat, on='high_low_mut', how='outer')
        merged.to_csv(f'{OUTDIR}/esm1v_vs_stat.csv', index=False)
        print(f'[输出] {OUTDIR}/esm1v_vs_stat.csv (与统计结果合并)')
        print('\n--- 关键突变对照（统计显著 + ESM-1v）---')
        sig = merged.dropna(subset=['p_value', 'esm1v_mean'])
        sig = sig[sig['p_value'] < 0.05].sort_values('p_value')
        print(sig[['high_low_mut', 'n_pairs', 'esm1v_mean',
                   'obs_mean_d', 'p_value']].to_string(index=False))
    print('\n[Stage 1 完成]')
# Stage 2 (修正版): ESM-2 共进化分析
# 用 attention 找协同进化的位点对，不涉及 binding energy
# ============================================================
def stage2_esm2_coevolution():
    import torch
    import esm

    print('=' * 70)
    print('[Stage 2 修正版] ESM-2 共进化分析')
    print('=' * 70)
    print('说明：不做监督回归。用 ESM 的 attention 找 POCKET_8A 内')
    print('协同进化的位点对，与统计组合结果对照。')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备: {device}')

    seqs, scores, mapping = load_data()

    print('加载 ESM-2 (650M)...')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    model = model.to(device)
    batch_converter = alphabet.get_batch_converter()

    # 对每条序列，提取 POCKET_8A 位点的 attention
    # ESM-2 有 33 层，每层 20 个头。取最后一层的平均
    n_layers = 33
    n_heads = 20

    per_gst_attn = {}  # gst_id -> [n_pos, n_pos] 平均 attention

    for gst_id in KEPT:
        seq = seqs[gst_id]
        data = [(gst_id, seq)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)

        with torch.no_grad():
            # 需要 output_attentions=True
            out = model(tokens, repr_layers=[33], need_head_weights=True)

        # out['attentions']: [n_layers, batch, n_heads, L+2, L+2]
        attn = out['attentions'][0]  # 最后一层
        attn = attn.mean(dim=1)  # 对 head 平均 -> [batch, L+2, L+2]
        attn = attn[0].cpu().numpy()  # [L+2, L+2]

        # 提取 POCKET_8A 对应的行/列
        pocket_idx = []
        for pos in POCKET_8A:
            mp = mapping.loc[gst_id, str(pos)]
            if pd.isna(mp):
                continue
            mp = int(mp)
            if mp >= attn.shape[0]:
                continue
            pocket_idx.append((pos, mp))

        n_pos = len(pocket_idx)
        sub_attn = np.zeros((n_pos, n_pos))
        for i, (pi, mi) in enumerate(pocket_idx):
            for j, (pj, mj) in enumerate(pocket_idx):
                # 双向平均
                sub_attn[i, j] = 0.5 * (attn[mi, mj] + attn[mj, mi])

        per_gst_attn[gst_id] = {
            'positions': [p for p, _ in pocket_idx],
            'matrix': sub_attn,
        }

    del model
    if device == 'cuda':
        torch.cuda.empty_cache()

    # 对所有序列平均，构造共进化矩阵
    # 由于不同 GST 的 POCKET_8A 缺失情况不同，需要对齐
    # 用位置索引作 key
    all_positions = sorted(set(
        p for g in KEPT for p in per_gst_attn[g]['positions']
    ))
    pos_to_idx = {p: i for i, p in enumerate(all_positions)}

    n_all = len(all_positions)
    coevo_sum = np.zeros((n_all, n_all))
    coevo_count = np.zeros((n_all, n_all))

    for gst_id, data in per_gst_attn.items():
        positions = data['positions']
        matrix = data['matrix']
        for i, pi in enumerate(positions):
            for j, pj in enumerate(positions):
                ii = pos_to_idx[pi]
                jj = pos_to_idx[pj]
                coevo_sum[ii, jj] += matrix[i, j]
                coevo_count[ii, jj] += 1

    coevo = np.where(coevo_count > 0, coevo_sum / coevo_count, 0)
    coevo_df = pd.DataFrame(
        coevo, index=all_positions, columns=all_positions
    )
    coevo_df.to_csv(f'{OUTDIR}/esm2_coevolution_matrix.csv')
    print(f'[输出] {OUTDIR}/esm2_coevolution_matrix.csv ({n_all}x{n_all})')

    # 找 top 共进化位点对
    pairs = []
    for i, p1 in enumerate(all_positions):
        for j, p2 in enumerate(all_positions):
            if i >= j:
                continue
            pairs.append({
                'pos1': p1,
                'pos2': p2,
                'coevo': coevo[i, j],
                'n_obs': coevo_count[i, j],
            })
    pairs_df = pd.DataFrame(pairs).sort_values('coevo', ascending=False)
    pairs_df.to_csv(f'{OUTDIR}/esm2_top_coevolution_pairs.csv', index=False)
    print(f'\nTop 20 共进化位点对:')
    print(pairs_df.head(20).to_string(index=False))

    # 与统计组合对照
    stat_file = os.path.join(STAT_RESULT_DIR, 'combo_permutation_tests.csv')
    if os.path.exists(stat_file):
        stat = pd.read_csv(stat_file)

        # 解析 combo 里的位点
        def parse_combo(combo_str):
            parts = combo_str.split('+')
            pos_list = []
            for p in parts:
                try:
                    pos_list.append(int(p.split(':')[0]))
                except (ValueError, IndexError):
                    continue
            return pos_list

        stat['pos_list'] = stat['combo'].apply(parse_combo)

        # 对每个组合，找它的共进化值
        rows = []
        for _, row in stat.iterrows():
            ps = row['pos_list']
            if len(ps) != 2:
                continue
            p1, p2 = sorted(ps)
            if p1 in all_positions and p2 in all_positions:
                i, j = pos_to_idx[p1], pos_to_idx[p2]
                coevo_val = coevo[min(i, j), max(i, j)]
            else:
                coevo_val = np.nan
            rows.append({
                'combo': row['combo'],
                'p_combo': row.get('p_combo', np.nan),
                'coevo_score': coevo_val,
            })

        coevo_stat = pd.DataFrame(rows).sort_values(
            'coevo_score', ascending=False
        )
        coevo_stat.to_csv(
            f'{OUTDIR}/esm2_coevolution_vs_combo.csv', index=False
        )
        print(f'[输出] {OUTDIR}/esm2_coevolution_vs_combo.csv')
        print('\n统计显著组合的共进化分数:')
        sig = coevo_stat[coevo_stat['p_combo'] < 0.05]
        print(sig.head(20).to_string(index=False))

    print('\n[Stage 2 修正版 完成]')

# ============================================================
# Stage 3: 残基物理化学性质
# ============================================================
def stage3_residue_props():
    from scipy.stats import spearmanr

    print('=' * 70)
    print('[Stage 3] 残基物理化学性质与统计关联')
    print('=' * 70)

    KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
          'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
          'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
          'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
    VOL = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
           'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
           'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 122.5,
           'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
    CHG = {'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.1}

    # 读入 pair 级差异残基表（含方向）
    long_df = pd.read_csv('all_pairwise_diff_residues.csv')
    if 'high_low_mut' not in long_df.columns:
        print('[信息] 缺少 high_low_mut，根据 score1/score2 重新计算')

        def _canon_directional(row):
            if row['score1'] > row['score2']:
                hi, lo = str(row['aa1']), str(row['aa2'])
            elif row['score2'] > row['score1']:
                hi, lo = str(row['aa2']), str(row['aa1'])
            else:
                hi, lo = sorted([str(row['aa1']), str(row['aa2'])],
                                reverse=True)
            return f"{int(row['pos'])}:{hi}>{lo}"

        # 检查是否有 score1/score2 列
        if 'score1' not in long_df.columns or 'score2' not in long_df.columns:
            # 从 binding_energy.csv 合并
            print('[信息] 从 binding_energy.csv 合并分数')
            pheno = pd.read_csv(ENERGY_FILE).set_index('GST_ID')
            scores = pheno['Binding_Energy'].to_dict()
            long_df['score1'] = long_df['gst1'].map(scores)
            long_df['score2'] = long_df['gst2'].map(scores)

        long_df['high_low_mut'] = long_df.apply(_canon_directional, axis=1)
    records = []
    for _, row in long_df.iterrows():
        hl = row['high_low_mut']
        try:
            pos_str, mut_str = hl.split(':')
            aa_high, aa_low = mut_str.split('>')
        except ValueError:
            continue
        if aa_high not in KD or aa_low not in KD:
            continue

        records.append({
            'pos': int(pos_str),
            'high_low_mut': hl,
            'gst1': row['gst1'], 'gst2': row['gst2'],
            'd_score': row['d_score'],
            'd_kd': KD[aa_high] - KD[aa_low],
            'd_vol': VOL[aa_high] - VOL[aa_low],
            'd_chg': CHG.get(aa_high, 0) - CHG.get(aa_low, 0),
        })

    props_df = pd.DataFrame(records)
    props_df.to_csv(f'{OUTDIR}/residue_props_per_event.csv', index=False)

    # 聚合到突变级别
    agg = props_df.groupby('high_low_mut').agg(
        n=('d_score', 'count'),
        mean_d_score=('d_score', 'mean'),
        d_kd=('d_kd', 'first'),
        d_vol=('d_vol', 'first'),
        d_chg=('d_chg', 'first'),
    ).reset_index().sort_values('n', ascending=False)

    agg.to_csv(f'{OUTDIR}/residue_props_summary.csv', index=False)
    print(f'[输出] {OUTDIR}/residue_props_summary.csv ({len(agg)} 个突变)')

    # 与 mean_d_score 的相关
    print('\n性质与平均 d_score 的秩相关（n>=3 的突变）:')
    sub = agg[agg['n'] >= 3]
    for prop in ['d_kd', 'd_vol', 'd_chg']:
        rho, p = spearmanr(sub[prop], sub['mean_d_score'])
        print(f'  {prop:6s} vs mean_d_score: rho={rho:+.3f}, p={p:.3f}')

    # 与统计 p 值对照
    stat_file = os.path.join(STAT_RESULT_DIR, 'permutation_test_gst_level.csv')
    if os.path.exists(stat_file):
        stat = pd.read_csv(stat_file)
        merged = agg.merge(stat, on='high_low_mut', how='inner')
        merged.to_csv(f'{OUTDIR}/residue_props_vs_stat.csv', index=False)
        print(f'[输出] {OUTDIR}/residue_props_vs_stat.csv')

    print('\n[Stage 3 完成]')


# ============================================================
# 主入口
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['stage1', 'stage2', 'stage3', 'all'],
                        help='跑哪个 stage')
    args = parser.parse_args()

    if args.stage in ['stage1', 'all']:
        stage1_esm1v()
    if args.stage in ['stage2', 'all']:
        stage2_esm2_coevolution()
    if args.stage in ['stage3', 'all']:
        stage3_residue_props()
