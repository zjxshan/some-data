"""
AI 辅助分析 GST 花青素结合能候选位点（v2，对齐 v4 计算逻辑）

三个 stage 独立可跑：
  python ai_analysis_v2.py stage1   # ESM-1v 零样本突变打分
  python ai_analysis_v2.py stage2   # ESM-2 共进化分析（修正注意力层）
  python ai_analysis_v2.py stage3   # 残基物理化学性质
  python ai_analysis_v2.py all      # 全部跑

与 v4 对齐的关键点：
  1. MIN_DELTA = 2.0 阈值过滤
  2. d_score 加权（WEIGHT_POWER = 1.0）
  3. stage2 取最后几层 attention 平均，不再用 attentions[0]
  4. stage2/stage3 读取 v4 输出（candidate_out_v4/）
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

# v4 输出目录（用于 stage2/stage3 对齐）
V4_DIR = 'candidate_out_v4'

# 输出目录
OUTDIR = 'ai_out_v2'
os.makedirs(OUTDIR, exist_ok=True)

# ---------- 与 v4 对齐的参数 ----------
MIN_DELTA = 2.0          # 只保留 |d_score| > MIN_DELTA 的配对
USE_WEIGHT = True        # 是否按 d_score 加权
WEIGHT_POWER = 1.0       # 权重 = d_score ** WEIGHT_POWER

# ---------- stage2 注意力层设置 ----------
# ESM-2 有 33 层。取最后 N 层平均，避免只用第 0 层。
ATTN_LAST_N_LAYERS = 4   # 取最后 4 层平均

KEPT = ['GST01', 'GST02', 'GST04', 'GST06', 'GST07', 'GST08', 'GST09',
        'GST10', 'GST11', 'GST12', 'GST13', 'GST14', 'GST15', 'GST16',
        'GST17', 'GST18', 'GST19', 'GST20', 'GST21', 'GST22', 'GST23',
        'GST24', 'GST25', 'GST26', 'GST27', 'GST28', 'GST29', 'GST30']

POCKET_8A = sorted(set(list(range(11, 14)) + list([35, 108, 111, 112, 115, 116, 120, 172, 175])))

# ---------- 残基性质表（stage3 用） ----------
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
      'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
      'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
      'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
VOL = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
       'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
       'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 122.5,
       'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
CHG = {'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.1}
SIDECHAIN_TYPE = {
    'A': 'aliphatic', 'V': 'aliphatic_branched', 'L': 'aliphatic',
    'I': 'aliphatic_branched', 'P': 'cyclic', 'M': 'thioether',
    'F': 'aromatic', 'W': 'aromatic', 'Y': 'aromatic',
    'S': 'polar', 'T': 'polar', 'N': 'polar', 'Q': 'polar',
    'C': 'polar', 'G': 'minimal',
    'D': 'neg', 'E': 'neg', 'K': 'pos', 'R': 'pos', 'H': 'aromatic_pos',
}
CANDIDATE_POSITIONS = [11, 12, 13, 35, 108, 111, 112, 115, 116, 120, 172, 175]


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


def build_filtered_pair_table(seqs, scores, mapping):
    """
    与 v4 对齐：构建过滤后的配对表 + 加权。
    返回：
      pair_df   : 每个配对一行，含 weight, high_gst, low_gst
      long_df   : 每个差异事件一行，含 high_low_mut, weight
    """
    # 先构建所有配对的差异事件
    pair_records = []
    event_records = []

    for g1, g2 in combinations(KEPT, 2):
        e1, e2 = scores[g1], scores[g2]
        d_score = abs(e1 - e2)

        # 确定高分方
        if e1 >= e2:
            high_gst, low_gst = g1, g2
        else:
            high_gst, low_gst = g2, g1

        res1 = get_pocket_residues(seqs, mapping, g1)
        res2 = get_pocket_residues(seqs, mapping, g2)

        pair_records.append({
            'gst1': g1, 'gst2': g2,
            'score1': e1, 'score2': e2,
            'd_score': d_score,
            'high_gst': high_gst, 'low_gst': low_gst,
        })

        for pos in POCKET_8A:
            if pos not in res1 or pos not in res2:
                continue
            aa1, aa2 = res1[pos], res2[pos]
            if aa1 == aa2:
                continue
            aa_high = res1[pos] if e1 >= e2 else res2[pos]
            aa_low = res2[pos] if e1 >= e2 else res1[pos]
            event_records.append({
                'gst1': g1, 'gst2': g2,
                'score1': e1, 'score2': e2,
                'd_score': d_score,
                'pos': pos,
                'aa1': aa1, 'aa2': aa2,
                'aa_high': aa_high, 'aa_low': aa_low,
                'high_low_mut': f'{pos}:{aa_high}>{aa_low}',
                'high_gst': high_gst, 'low_gst': low_gst,
            })

    pair_df = pd.DataFrame(pair_records)
    long_df = pd.DataFrame(event_records)

    # --- 与 v4 对齐：阈值过滤 ---
    pair_df = pair_df[pair_df['d_score'] > MIN_DELTA].copy()
    long_df = long_df.merge(pair_df[['gst1', 'gst2']], on=['gst1', 'gst2'])

    # --- 与 v4 对齐：加权 ---
    if USE_WEIGHT:
        pair_df['weight'] = pair_df['d_score'] ** WEIGHT_POWER
    else:
        pair_df['weight'] = 1.0

    long_df = long_df.merge(pair_df[['gst1', 'gst2', 'weight']], on=['gst1', 'gst2'])

    print(f'[过滤] MIN_DELTA = {MIN_DELTA}，过滤后配对数 = {len(pair_df)}')
    print(f'[过滤] 过滤后差异事件数 = {len(long_df)}')
    print(f'[加权] USE_WEIGHT = {USE_WEIGHT}, WEIGHT_POWER = {WEIGHT_POWER}')

    return pair_df, long_df


# ============================================================
# Stage 1: ESM-1v 零样本突变打分（对齐 v4）
# ============================================================
def stage1_esm1v():
    import torch
    import esm
    print('=' * 70)
    print('[Stage 1] ESM-1v 零样本突变打分（对齐 v4：阈值 + 加权）')
    print('=' * 70)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备: {device}')

    seqs, scores, mapping = load_data()
    pair_df, long_df = build_filtered_pair_table(seqs, scores, mapping)

    # ---------- 加载 ESM-1v ----------
    print(f'\n--- 加载 ESM-1v 模型 ---')
    model, alphabet = esm.pretrained.esm1v_t33_650M_UR90S_1()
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
        log_probs = torch.log_softmax(logits[0, 1:-1, :], dim=-1).cpu().numpy()
        lp_dict[gst_id] = log_probs

    del model
    if device == 'cuda':
        torch.cuda.empty_cache()

    print('\nESM-1v 前向完成，开始计算配对评分（仅用过滤后的配对）...')

    # ---------- 只对过滤后的配对打分 ----------
    pair_set = set(zip(pair_df['gst1'], pair_df['gst2']))
    records = []
    for _, row in long_df.iterrows():
        g1, g2 = row['gst1'], row['gst2']
        if (g1, g2) not in pair_set:
            continue
        pos = row['pos']
        aa_high = row['aa_high']
        aa_low = row['aa_low']
        high_gst = row['high_gst']

        mp_high = mapping.loc[high_gst, str(pos)]
        if pd.isna(mp_high):
            continue
        mp_high = int(mp_high)
        lp = lp_dict[high_gst]
        if mp_high - 1 >= lp.shape[0]:
            continue

        idx_high = alphabet.get_idx(aa_high)
        idx_low = alphabet.get_idx(aa_low)
        s = lp[mp_high - 1, idx_low] - lp[mp_high - 1, idx_high]

        records.append({
            'gst1': g1, 'gst2': g2,
            'score1': row['score1'], 'score2': row['score2'],
            'd_score': row['d_score'],
            'weight': row['weight'],
            'pos': pos,
            'aa_high': aa_high,
            'aa_low': aa_low,
            'high_low_mut': row['high_low_mut'],
            'esm1v_score': float(s),
        })

    df = pd.DataFrame(records)
    df.to_csv(f'{OUTDIR}/esm1v_per_pair_site.csv', index=False)
    print(f'[输出] {OUTDIR}/esm1v_per_pair_site.csv ({len(df)} 行)')

    # ---------- 加权聚合到突变级别 ----------
    agg_rows = []
    for mut, sub in df.groupby('high_low_mut'):
        if USE_WEIGHT:
            w = sub['weight'].values
            esm_mean = np.average(sub['esm1v_score'].values, weights=w)
        else:
            esm_mean = sub['esm1v_score'].mean()
        agg_rows.append({
            'high_low_mut': mut,
            'n_pairs': len(sub),
            'mean_d_score': sub['d_score'].mean(),
            'weighted_mean_d_score': np.average(sub['d_score'].values,
                                                 weights=sub['weight'].values) if USE_WEIGHT else sub['d_score'].mean(),
            'esm1v_mean': esm_mean,
            'esm1v_std': sub['esm1v_score'].std(),
        })
    agg = pd.DataFrame(agg_rows).sort_values('n_pairs', ascending=False)
    agg.to_csv(f'{OUTDIR}/esm1v_mutation_summary.csv', index=False)
    print(f'[输出] {OUTDIR}/esm1v_mutation_summary.csv ({len(agg)} 个突变)')

    # ---------- 与 v4 的残基-能量依据合并 ----------
    v4_evidence = os.path.join(V4_DIR, 'candidate_mutation_evidence.csv')
    if os.path.exists(v4_evidence):
        ev = pd.read_csv(v4_evidence)
        if 'mutation' in ev.columns and 'high_low_mut' not in ev.columns:
            ev = ev.rename(columns={'mutation':'high_low_mut'})
        merged = agg.merge(ev, on='high_low_mut', how='outer')
        merged.to_csv(f'{OUTDIR}/esm1v_vs_v4_evidence.csv', index=False)
        print(f'[输出] {OUTDIR}/esm1v_vs_v4_evidence.csv (与 v4 残基-能量依据合并)')
        print('\n--- 候选突变对照（v4 方向一致 + ESM-1v）---')
        sig = merged.dropna(subset=['esm1v_mean', 'direction_consistent'])
        sig = sig[sig['direction_consistent'] == True].sort_values('esm1v_mean')
        cols = ['high_low_mut', 'n_pairs', 'esm1v_mean',
                'delta_mean', 'direction_consistent']
        print(sig[cols].to_string(index=False))

    print('\n[Stage 1 完成]')


# ============================================================
# Stage 2: ESM-2 共进化分析（修正注意力层）
# ============================================================
def stage2_esm2_coevolution():
    import torch
    import esm

    print('=' * 70)
    print('[Stage 2] ESM-2 共进化分析（修正注意力层：取最后 N 层平均）')
    print('=' * 70)
    print(f'说明：取最后 {ATTN_LAST_N_LAYERS} 层 attention 平均，不再用第 0 层。')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备: {device}')

    seqs, scores, mapping = load_data()
    pair_df, long_df = build_filtered_pair_table(seqs, scores, mapping)

    print('加载 ESM-2 (650M)...')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    model = model.to(device)
    batch_converter = alphabet.get_batch_converter()

    per_gst_attn = {}

    for gst_id in KEPT:
        seq = seqs[gst_id]
        data = [(gst_id, seq)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)

        with torch.no_grad():
            out = model(tokens, repr_layers=[33], need_head_weights=True)

        # out['attentions']: [n_layers, batch, n_heads, L+2, L+2]
        attentions = out['attentions']  # 不用 [0]
        n_layers = attentions.shape[0]
        # 取最后 ATTN_LAST_N_LAYERS 层平均
        start = max(0, n_layers - ATTN_LAST_N_LAYERS)
        attn = attentions[start:].mean(dim=0)   # 层平均
        attn = attn.mean(dim=1)                 # head 平均 -> [batch, L+2, L+2]
        attn = attn[0].cpu().numpy()            # [L+2, L+2]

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
                sub_attn[i, j] = 0.5 * (attn[mi, mj] + attn[mj, mi])

        per_gst_attn[gst_id] = {
            'positions': [p for p, _ in pocket_idx],
            'matrix': sub_attn,
        }

    del model
    if device == 'cuda':
        torch.cuda.empty_cache()

    # ---------- 构建全局共进化矩阵 ----------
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
                ii, jj = pos_to_idx[pi], pos_to_idx[pj]
                coevo_sum[ii, jj] += matrix[i, j]
                coevo_count[ii, jj] += 1

    coevo = np.where(coevo_count > 0, coevo_sum / coevo_count, 0)
    coevo_df = pd.DataFrame(coevo, index=all_positions, columns=all_positions)
    coevo_df.to_csv(f'{OUTDIR}/esm2_coevolution_matrix.csv')
    print(f'[输出] {OUTDIR}/esm2_coevolution_matrix.csv ({n_all}x{n_all})')

    # ---------- Top 共进化位点对 ----------
    pairs = []
    for i, p1 in enumerate(all_positions):
        for j, p2 in enumerate(all_positions):
            if i >= j:
                continue
            pairs.append({
                'pos1': p1, 'pos2': p2,
                'coevo': coevo[i, j],
                'n_obs': coevo_count[i, j],
            })
    pairs_df = pd.DataFrame(pairs).sort_values('coevo', ascending=False)
    pairs_df.to_csv(f'{OUTDIR}/esm2_top_coevolution_pairs.csv', index=False)
    print('\nTop 20 共进化位点对:')
    print(pairs_df.head(20).to_string(index=False))

    # ---------- 与 v4 的 FDR 校正组合对齐 ----------
    v4_combo = os.path.join(V4_DIR, 'combo_permutation_tests_fdr.csv')
    if os.path.exists(v4_combo):
        stat = pd.read_csv(v4_combo)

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
                'p_combo_adj': row.get('p_combo_adj', np.nan),
                'combo_significant': row.get('combo_significant', np.nan),
                'n_both': row.get('n_both', np.nan),
                'coevo_score': coevo_val,
            })

        coevo_stat = pd.DataFrame(rows).sort_values('coevo_score', ascending=False)
        coevo_stat.to_csv(f'{OUTDIR}/esm2_coevolution_vs_v4_combo.csv', index=False)
        print(f'[输出] {OUTDIR}/esm2_coevolution_vs_v4_combo.csv')
        print('\nFDR 校正后显著组合的共进化分数:')
        sig = coevo_stat[coevo_stat['combo_significant'] == True]
        print(sig.head(20).to_string(index=False))

    print('\n[Stage 2 完成]')


# ============================================================
# Stage 3: 残基物理化学性质（对齐 v4）
# ============================================================
def _build_event_data():
    """从 v4 的过滤后配对表构建事件表（含 aa_high/aa_low）。"""
    seqs, scores, mapping = load_data()
    pair_df, long_df = build_filtered_pair_table(seqs, scores, mapping)

    records = []
    for _, row in long_df.iterrows():
        aa_high, aa_low = row['aa_high'], row['aa_low']
        if aa_high not in KD or aa_low not in KD:
            continue
        records.append({
            'pos': int(row['pos']),
            'high_low_mut': row['high_low_mut'],
            'gst1': row['gst1'], 'gst2': row['gst2'],
            'd_score': row['d_score'],
            'weight': row['weight'],
            'aa_high': aa_high,
            'aa_low': aa_low,
            'd_kd': KD[aa_high] - KD[aa_low],
            'd_vol': VOL[aa_high] - VOL[aa_low],
            'd_chg': CHG.get(aa_high, 0) - CHG.get(aa_low, 0),
        })

    df = pd.DataFrame(records)
    df.to_csv(f'{OUTDIR}/residue_props_per_event.csv', index=False)
    print(f'[输出] {OUTDIR}/residue_props_per_event.csv '
          f'({len(df)} 行，含 aa_high/aa_low)')
    return df


def _stratified_correlation(event_df, min_mutations=2):
    """按位点分层：每个位点内性质差异与 mean_d_score 的 Spearman 相关。"""
    from scipy.stats import spearmanr
    rows = []
    for pos, sub in event_df.groupby('pos'):
        agg = sub.groupby('high_low_mut').agg(
            mean_d_score=('d_score', 'mean'),
            n_events=('d_score', 'count'),
            aa_high=('aa_high', 'first'),
            aa_low=('aa_low', 'first'),
            d_kd=('d_kd', 'first'),
            d_vol=('d_vol', 'first'),
            d_chg=('d_chg', 'first'),
        ).reset_index()

        if len(agg) < min_mutations:
            continue

        row = {
            'pos': int(pos),
            'n_mutation_directions': len(agg),
            'n_events': int(len(sub)),
            'mean_d_score': float(sub['d_score'].mean()),
            'std_d_score': float(sub['d_score'].std()),
        }
        for prop in ['d_kd', 'd_vol', 'd_chg']:
            if agg[prop].nunique() < 2:
                row[f'{prop}_rho'] = np.nan
                row[f'{prop}_p'] = np.nan
            else:
                rho, p = spearmanr(agg[prop], agg['mean_d_score'])
                row[f'{prop}_rho'] = rho
                row[f'{prop}_p'] = p
        rows.append(row)

    result = pd.DataFrame(rows)
    if len(result) == 0:
        return result
    result = result.sort_values('d_kd_p', na_position='last')
    result.to_csv(f'{OUTDIR}/stage3_stratified_by_pos.csv', index=False)
    return result


def _detail_candidate_positions(event_df, positions):
    """候选位点：按突变方向的详细分解。"""
    detail_rows = []
    for pos in positions:
        sub = event_df[event_df['pos'] == pos]
        if len(sub) == 0:
            continue
        agg = sub.groupby('high_low_mut').agg(
            mean_d_score=('d_score', 'mean'),
            median_d_score=('d_score', 'median'),
            max_d_score=('d_score', 'max'),
            n_events=('d_score', 'count'),
            aa_high=('aa_high', 'first'),
            aa_low=('aa_low', 'first'),
            d_kd=('d_kd', 'first'),
            d_vol=('d_vol', 'first'),
            d_chg=('d_chg', 'first'),
        ).reset_index().sort_values('mean_d_score', ascending=False)

        for _, r in agg.iterrows():
            detail_rows.append({
                'pos': pos,
                'mutation': r['high_low_mut'],
                'aa_high': r['aa_high'],
                'aa_low': r['aa_low'],
                'n_events': int(r['n_events']),
                'mean_d_score': r['mean_d_score'],
                'median_d_score': r['median_d_score'],
                'max_d_score': r['max_d_score'],
                'd_kd': r['d_kd'],
                'd_vol': r['d_vol'],
                'd_chg': r['d_chg'],
                'high_sidechain': SIDECHAIN_TYPE.get(r['aa_high'], '?'),
                'low_sidechain': SIDECHAIN_TYPE.get(r['aa_low'], '?'),
            })
    return pd.DataFrame(detail_rows)


def stage3_residue_props():
    from scipy.stats import spearmanr

    print('=' * 70)
    print('[Stage 3] 残基物理化学性质（对齐 v4：阈值 + 加权）')
    print('=' * 70)

    # ---------- 1. 事件级数据（已过滤 + 加权） ----------
    event_df = _build_event_data()
    print(f'  {len(event_df)} 个事件，'
          f'{event_df["high_low_mut"].nunique()} 个突变方向，'
          f'{event_df["pos"].nunique()} 个位点')

    # ---------- 2. 全局相关（加权） ----------
    print('\n--- [2a] 全局相关（加权） ---')
    agg_rows = []
    for mut, sub in event_df.groupby('high_low_mut'):
        w = sub['weight'].values
        agg_rows.append({
            'high_low_mut': mut,
            'n': len(sub),
            'mean_d_score': sub['d_score'].mean(),
            'weighted_mean_d_score': np.average(sub['d_score'].values, weights=w),
            'd_kd': sub['d_kd'].iloc[0],
            'd_vol': sub['d_vol'].iloc[0],
            'd_chg': sub['d_chg'].iloc[0],
        })
    agg = pd.DataFrame(agg_rows).sort_values('n', ascending=False)
    agg.to_csv(f'{OUTDIR}/residue_props_summary.csv', index=False)
    print(f'[输出] {OUTDIR}/residue_props_summary.csv ({len(agg)} 个突变)')

    sub = agg[agg['n'] >= 3]
    print('\n性质与加权平均 d_score 的秩相关（n>=3 的突变）:')
    for prop in ['d_kd', 'd_vol', 'd_chg']:
        if sub[prop].nunique() < 2:
            continue
        rho, p = spearmanr(sub[prop], sub['weighted_mean_d_score'])
        print(f'  {prop:6s} vs weighted_mean_d_score: rho={rho:+.3f}, p={p:.3f}')

    # ---------- 与 v4 残基-能量依据合并 ----------
    v4_evidence = os.path.join(V4_DIR, 'candidate_mutation_evidence.csv')
    if os.path.exists(v4_evidence):
        ev = pd.read_csv(v4_evidence)
        if 'mutation' in ev.columns and 'high_low_mut' not in ev.columns:
            ev = ev.rename(columns={'mutation': 'high_low_mut'})
        merged = agg.merge(ev, on='high_low_mut', how='inner')
        merged.to_csv(f'{OUTDIR}/residue_props_vs_v4_evidence.csv', index=False)
        print(f'[输出] {OUTDIR}/residue_props_vs_v4_evidence.csv')

    # ---------- 3. 按位点分层相关 ----------
    print('\n--- [2b] 按位点分层相关 ---')
    strat_df = _stratified_correlation(event_df, min_mutations=2)
    print(f'[输出] {OUTDIR}/stage3_stratified_by_pos.csv '
          f'({len(strat_df)} 个位点可做分层相关)')

    if len(strat_df) > 0:
        strat_df = strat_df.copy()
        strat_df['min_p'] = strat_df[
            ['d_kd_p', 'd_vol_p', 'd_chg_p']
        ].min(axis=1)
        sig = strat_df[strat_df['min_p'] < 0.10]
        print(f'\n分层相关（{len(sig)}/{len(strat_df)} 个 min_p < 0.10）:')
        cols = ['pos', 'n_mutation_directions', 'n_events',
                'mean_d_score', 'd_kd_rho', 'd_kd_p',
                'd_vol_rho', 'd_vol_p', 'd_chg_rho', 'd_chg_p']
        print(strat_df[cols].head(25).to_string(index=False))

    # ---------- 4. 候选位点详细分解 ----------
    print('\n--- [2c] 候选位点详细分解 ---')
    detail_df = _detail_candidate_positions(event_df, CANDIDATE_POSITIONS)
    detail_df.to_csv(f'{OUTDIR}/stage3_candidate_detail.csv', index=False)
    print(f'[输出] {OUTDIR}/stage3_candidate_detail.csv '
          f'({len(detail_df)} 行)')

    for pos in CANDIDATE_POSITIONS:
        sub = detail_df[detail_df['pos'] == pos]
        if len(sub) == 0:
            continue
        print(f'\n--- 位点 {pos} ---')
        cols_show = ['mutation', 'n_events', 'mean_d_score',
                     'd_kd', 'd_vol', 'd_chg',
                     'high_sidechain', 'low_sidechain']
        print(sub[cols_show].to_string(index=False))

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
