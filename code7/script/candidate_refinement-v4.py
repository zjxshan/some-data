# ============================================================
# candidate_refinement_v4.py
# 在 v3 输出基础上补充：
#   1) 双突组合 FDR 校正
#   2) 每个候选突变的残基-能量依据
#   3) 背景检查（哪些 GST 主导信号）
# ============================================================

import os
import numpy as np
import pandas as pd
from collections import defaultdict
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------
# 参数
# ------------------------------------------------------------
V3_DIR = 'explore_out_v3'
OUTDIR = 'candidate_out_v4'
os.makedirs(OUTDIR, exist_ok=True)

# 棉花高 / 棉花低的 GST ID（请按实际情况修改）
# 如果暂时不知道，留空则不做背景比对，只输出“信号由哪些 GST 主导”
COTTON_HIGH = None   # 例如 'GST18'
COTTON_LOW  = None   # 例如 'GST20'

# 候选突变方向（来自 v3 残基-能量汇总表的结论）
# 高分残基 -> 低分残基
CANDIDATE_MUTS = [
    '12:A>V', '12:G>V',
    '112:H>F', '112:Q>F',
    '116:M>F',
]

# ============================================================
# 0. 读入 v3 输出
# ============================================================
print('=' * 90)
print('0. 读入 v3 输出')
print('=' * 90)

pair_df = pd.read_csv(f'{V3_DIR}/pair_level_base.csv')
long_df = pd.read_csv('all_pairwise_diff_residues.csv')

# 重新规范化方向（和 v3 一致）
def _canon_directional(row):
    if row['score1'] > row['score2']:
        hi, lo = str(row['aa1']), str(row['aa2'])
    elif row['score2'] > row['score1']:
        hi, lo = str(row['aa2']), str(row['aa1'])
    else:
        hi, lo = sorted([str(row['aa1']), str(row['aa2'])], reverse=True)
    return f"{int(row['pos'])}:{hi}>{lo}"

long_df['high_low_mut'] = long_df.apply(_canon_directional, axis=1)
long_df['pos_only'] = long_df['pos'].astype(int)

# 只保留通过阈值的配对
MIN_DELTA = 2.0
pair_df = pair_df[pair_df['d_score'] > MIN_DELTA].copy()
long_df = long_df.merge(pair_df[['gst1', 'gst2']], on=['gst1', 'gst2'])

print(f'过滤后配对数: {len(pair_df)}')
print(f'过滤后差异事件数: {len(long_df)}')

# ============================================================
# 1. 双突组合 FDR 校正
# ============================================================
print('\n' + '=' * 90)
print('1. 双突组合 FDR 校正')
print('=' * 90)

combo_file = f'{V3_DIR}/combo_permutation_tests.csv'
if os.path.exists(combo_file):
    ct = pd.read_csv(combo_file)
    print(f'原始组合数: {len(ct)}')

    # --- 1.1 组合事件 p_combo 的 FDR 校正 ---
    if 'p_combo' in ct.columns:
        sub = ct.dropna(subset=['p_combo']).copy()
        reject, p_adj, _, _ = multipletests(sub['p_combo'], method='fdr_bh')
        sub['p_combo_adj'] = p_adj
        sub['combo_significant'] = reject

        # 回填到原始表
        ct = ct.merge(
            sub[['combo', 'p_combo_adj', 'combo_significant']],
            on='combo', how='left'
        )

        print(f'\n组合事件 FDR 校正后显著 (p_adj < 0.05) 且 n_both >= 10:')
        sig = ct[(ct['combo_significant'] == True) & (ct['n_both'] >= 10)]
        sig = sig.sort_values('p_combo_adj')
        print(sig[['combo', 'obs_combo', 'p_combo', 'p_combo_adj',
                   'n_both']].to_string(index=False))

    # --- 1.2 增量效应 p 值的 FDR 校正 ---
    inc_cols = [c for c in ct.columns if c.startswith('inc_') and c.endswith('_p')]
    for col in inc_cols:
        adj_col = col.replace('_p', '_p_adj')
        sig_col = col.replace('_p', '_sig')
        sub = ct.dropna(subset=[col]).copy()
        if len(sub) == 0:
            continue
        reject, p_adj, _, _ = multipletests(sub[col], method='fdr_bh')
        sub[adj_col] = p_adj
        sub[sig_col] = reject
        ct = ct.merge(sub[['combo', adj_col, sig_col]],
                      on='combo', how='left')

        sig = ct[(ct[sig_col] == True)]
        if len(sig) > 0:
            print(f'\n增量效应 {col} FDR 校正后显著 (p_adj < 0.05):')
            print(sig[['combo', col, adj_col]].to_string(index=False))

    ct.to_csv(f'{OUTDIR}/combo_permutation_tests_fdr.csv', index=False)
    print(f'\n[输出] {OUTDIR}/combo_permutation_tests_fdr.csv')
else:
    print(f'[警告] 未找到 {combo_file}')
    ct = pd.DataFrame()

# ============================================================
# 2. 每个候选突变的残基-能量依据
# ============================================================
print('\n' + '=' * 90)
print('2. 候选突变的残基-能量依据')
print('=' * 90)

# 读入 v3 的残基汇总表
res_summary = pd.read_csv(f'{V3_DIR}/residue_energy_summary.csv')

evidence_rows = []
for mut in CANDIDATE_MUTS:
    try:
        pos_str, mut_str = mut.split(':')
        aa_high, aa_low = mut_str.split('>')
        pos = int(pos_str)
    except ValueError:
        continue

    sub = res_summary[res_summary['pos'] == pos]
    row_high = sub[sub['aa'] == aa_high]
    row_low = sub[sub['aa'] == aa_low]

    if len(row_high) == 0 or len(row_low) == 0:
        evidence_rows.append({
            'mutation': mut,
            'pos': pos,
            'aa_high': aa_high,
            'aa_low': aa_low,
            'high_n': np.nan,
            'high_mean': np.nan,
            'high_win_rate': np.nan,
            'low_n': np.nan,
            'low_mean': np.nan,
            'low_win_rate': np.nan,
            'delta_mean': np.nan,
            'direction_consistent': np.nan,
            'note': '残基缺失',
        })
        continue

    h = row_high.iloc[0]
    l = row_low.iloc[0]
    delta_mean = h['mean_energy'] - l['mean_energy']
    direction_consistent = (delta_mean > 0)  # 高分残基均值应高于低分残基

    evidence_rows.append({
        'mutation': mut,
        'pos': pos,
        'aa_high': aa_high,
        'aa_low': aa_low,
        'high_n': int(h['n']),
        'high_mean': round(h['mean_energy'], 2),
        'high_median': round(h['median_energy'], 2),
        'high_win_rate': round(h['win_rate'], 3),
        'low_n': int(l['n']),
        'low_mean': round(l['mean_energy'], 2),
        'low_median': round(l['median_energy'], 2),
        'low_win_rate': round(l['win_rate'], 3),
        'delta_mean': round(delta_mean, 2),
        'direction_consistent': direction_consistent,
        'note': '',
    })

evidence_df = pd.DataFrame(evidence_rows)
evidence_df.to_csv(f'{OUTDIR}/candidate_mutation_evidence.csv', index=False)

print('\n候选突变的残基-能量依据:')
print(evidence_df.to_string(index=False))
print(f'\n[输出] {OUTDIR}/candidate_mutation_evidence.csv')

# ============================================================
# 3. 背景检查：哪些 GST 主导了信号
# ============================================================
print('\n' + '=' * 90)
print('3. 背景检查：每个候选突变由哪些 GST 配对主导')
print('=' * 90)

# 构建配对 -> 突变集合
pair_muts = long_df.groupby(['gst1', 'gst2'])['high_low_mut'].apply(set).to_dict()
pair_dscore = pair_df.set_index(['gst1', 'gst2'])['d_score'].to_dict()

# 每个 GST 的得分
score_map = {}
for _, r in pair_df.iterrows():
    score_map[r['gst1']] = r['score1']
    score_map[r['gst2']] = r['score2']

background_rows = []
for mut in CANDIDATE_MUTS:
    pairs_with_mut = [k for k, muts in pair_muts.items() if mut in muts]
    if len(pairs_with_mut) == 0:
        continue

    # 统计每个 GST 出现的次数（作为高分方或低分方）
    gst_high_count = defaultdict(int)
    gst_low_count = defaultdict(int)
    for (g1, g2) in pairs_with_mut:
        if score_map[g1] >= score_map[g2]:
            gst_high_count[g1] += 1
            gst_low_count[g2] += 1
        else:
            gst_high_count[g2] += 1
            gst_low_count[g1] += 1

    # 找主导 GST
    top_high = sorted(gst_high_count.items(), key=lambda x: -x[1])[:3]
    top_low = sorted(gst_low_count.items(), key=lambda x: -x[1])[:3]

    # 检查是否与棉花背景一致
    cotton_consistent = 'NA'
    if COTTON_HIGH and COTTON_LOW:
        high_ok = COTTON_HIGH in gst_high_count
        low_ok = COTTON_LOW in gst_low_count
        if high_ok and low_ok:
            cotton_consistent = 'YES'
        elif high_ok or low_ok:
            cotton_consistent = 'PARTIAL'
        else:
            cotton_consistent = 'NO'

    background_rows.append({
        'mutation': mut,
        'n_pairs': len(pairs_with_mut),
        'top_high_gst': ';'.join(f'{g}({c})' for g, c in top_high),
        'top_low_gst': ';'.join(f'{g}({c})' for g, c in top_low),
        'cotton_consistent': cotton_consistent,
        'cotton_high': COTTON_HIGH or 'NA',
        'cotton_low': COTTON_LOW or 'NA',
    })

bg_df = pd.DataFrame(background_rows)
bg_df.to_csv(f'{OUTDIR}/candidate_mutation_background.csv', index=False)

print('\n候选突变的背景检查:')
print(bg_df.to_string(index=False))
print(f'\n[输出] {OUTDIR}/candidate_mutation_background.csv')

# ============================================================
# 4. 组合级别的背景检查
# ============================================================
print('\n' + '=' * 90)
print('4. 双突组合的背景检查')
print('=' * 90)

if len(ct) > 0 and 'combo_significant' in ct.columns:
    # 优先看校正后显著且 n_both 较大的组合
    sig_combos = ct[(ct['combo_significant'] == True) & (ct['n_both'] >= 10)]
    sig_combos = sig_combos.sort_values('p_combo_adj')

    combo_bg_rows = []
    for _, row in sig_combos.iterrows():
        combo = row['combo']
        m1, m2 = combo.split('+')
        pairs_both = [k for k, muts in pair_muts.items()
                      if m1 in muts and m2 in muts]
        if len(pairs_both) == 0:
            continue

        gst_high_count = defaultdict(int)
        gst_low_count = defaultdict(int)
        for (g1, g2) in pairs_both:
            if score_map[g1] >= score_map[g2]:
                gst_high_count[g1] += 1
                gst_low_count[g2] += 1
            else:
                gst_high_count[g2] += 1
                gst_low_count[g1] += 1

        top_high = sorted(gst_high_count.items(), key=lambda x: -x[1])[:3]
        top_low = sorted(gst_low_count.items(), key=lambda x: -x[1])[:3]

        combo_bg_rows.append({
            'combo': combo,
            'n_both': len(pairs_both),
            'p_combo_adj': row['p_combo_adj'],
            'top_high_gst': ';'.join(f'{g}({c})' for g, c in top_high),
            'top_low_gst': ';'.join(f'{g}({c})' for g, c in top_low),
        })

    combo_bg_df = pd.DataFrame(combo_bg_rows)
    combo_bg_df.to_csv(f'{OUTDIR}/combo_background.csv', index=False)
    print('\n双突组合背景检查:')
    print(combo_bg_df.to_string(index=False))
    print(f'\n[输出] {OUTDIR}/combo_background.csv')
else:
    print('无校正后显著的组合，跳过')

# ============================================================
# 5. 最终候选列表
# ============================================================
print('\n' + '=' * 90)
print('5. 最终候选突变列表')
print('=' * 90)

print('\n--- 单突候选 ---')
print(evidence_df[['mutation', 'high_n', 'low_n',
                   'delta_mean', 'direction_consistent']].to_string(index=False))

print('\n--- 双突候选（FDR 校正后显著，n_both >= 10）---')
if len(ct) > 0 and 'combo_significant' in ct.columns:
    sig = ct[(ct['combo_significant'] == True) & (ct['n_both'] >= 10)]
    sig = sig.sort_values('p_combo_adj')
    print(sig[['combo', 'obs_combo', 'p_combo_adj',
               'n_both']].to_string(index=False))
else:
    print('（无）')

print(f'\n所有结果已保存到 ./{OUTDIR}/')
