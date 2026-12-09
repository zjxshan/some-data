# ============================================================
# diff-aa-ana_v3.py
# 修复 v2 的问题：
#   1) 加入 Δ 阈值，去掉弱配对噪声
#   2) 加入 Δ 加权，让强信号主导
#   3) 生成残基-能量汇总表，验证方向
#   4) 保留置换检验、交互回归、组合检验
# ============================================================

import pandas as pd
import numpy as np
from itertools import combinations
from collections import Counter, defaultdict
import os
import statsmodels.formula.api as smf

RNG = np.random.default_rng(42)
OUTDIR = 'explore_out_v3'
os.makedirs(OUTDIR, exist_ok=True)

# ------------------------------------------------------------
# 关键参数
# ------------------------------------------------------------
MIN_DELTA = 2.0          # 只保留 |Δscore| > MIN_DELTA 的配对
USE_WEIGHT = True        # 是否按 d_score 加权
WEIGHT_POWER = 1.0       # 权重 = d_score ** WEIGHT_POWER

# ============================================================
# 0. 读入 & 规范化（含方向 + 阈值 + 加权）
# ============================================================
long_df = pd.read_csv('all_pairwise_diff_residues.csv')

# --- 0.1 先做阈值过滤（在配对级别） ---
pair_df_all = (long_df.drop_duplicates(['gst1', 'gst2'])
               [['gst1', 'gst2', 'score1', 'score2', 'd_score', 'n_diff_sites']]
               .reset_index(drop=True))
print(f'原始配对数: {len(pair_df_all)}')

pair_df = pair_df_all[pair_df_all['d_score'] > MIN_DELTA].copy()
print(f'阈值 d_score > {MIN_DELTA} 后配对数: {len(pair_df)}')

# 只保留通过阈值的配对的差异事件
long_df = long_df.merge(pair_df[['gst1', 'gst2']], on=['gst1', 'gst2'])
print(f'阈值后差异残基事件数: {len(long_df)}')

# --- 0.2 加入权重 ---
if USE_WEIGHT:
    pair_df['weight'] = pair_df['d_score'] ** WEIGHT_POWER
else:
    pair_df['weight'] = 1.0

long_df = long_df.merge(pair_df[['gst1', 'gst2', 'weight']], on=['gst1', 'gst2'])

# --- 0.3 方向性规范化 ---
def _canon(row):
    a, b = sorted([str(row['aa1']), str(row['aa2'])])
    return f"{int(row['pos'])}:{a}/{b}"

def _canon_directional(row):
    if row['score1'] > row['score2']:
        hi, lo = str(row['aa1']), str(row['aa2'])
    elif row['score2'] > row['score1']:
        hi, lo = str(row['aa2']), str(row['aa1'])
    else:
        hi, lo = sorted([str(row['aa1']), str(row['aa2'])], reverse=True)
    return f"{int(row['pos'])}:{hi}>{lo}"

long_df['mut_canon'] = long_df.apply(_canon, axis=1)
long_df['high_low_mut'] = long_df.apply(_canon_directional, axis=1)
long_df['pos_only'] = long_df['pos'].astype(int)

# ============================================================
# 0.4 score_map 一致性检查
# ============================================================
score_map = {}
conflicts = []
for _, r in pair_df.iterrows():
    for gst, score in [(r['gst1'], r['score1']), (r['gst2'], r['score2'])]:
        if gst in score_map:
            if abs(score_map[gst] - score) > 1e-6:
                conflicts.append((gst, score_map[gst], score))
        else:
            score_map[gst] = score

if conflicts:
    print('[警告] 以下 GST 的分数在不同配对中不一致：')
    for gst, s1, s2 in conflicts:
        print(f'  {gst}: {s1} vs {s2}')
else:
    print(f'[检查通过] {len(score_map)} 个 GST 的分数一致')

gst_ids = sorted(score_map.keys())
gst_scores = np.array([score_map[g] for g in gst_ids])

# ============================================================
# 0.5 残基-能量汇总表（新增，用于验证方向）
# ============================================================
print('\n' + '=' * 90)
print('0.5 残基-能量汇总表（验证高分/低分方向）')
print('=' * 90)

from Bio import SeqIO

FASTA_FILE = 'core_high_identity.fasta'
MAPPING_FILE = 'pocket_position_mapping.csv'
POCKET_ALL = sorted(set(list(range(11, 14)) + [35, 108, 111, 112, 115, 116, 120, 172, 175]))

seqs = {rec.id: str(rec.seq) for rec in SeqIO.parse(FASTA_FILE, 'fasta')}
mapping = pd.read_csv(MAPPING_FILE, index_col=0)
mapping.columns = [str(p) for p in POCKET_ALL]

residue_rows = []
for gst in gst_ids:
    for pos in POCKET_ALL:
        mp = mapping.loc[gst, str(pos)]
        if pd.isna(mp):
            continue
        aa = seqs[gst][int(mp) - 1]
        residue_rows.append({
            'GST': gst, 'pos': pos, 'aa': aa,
            'energy': score_map[gst],
        })

residue_df = pd.DataFrame(residue_rows)

# 每个位点每种残基的统计
summary_rows = []
for pos in POCKET_ALL:
    sub = residue_df[residue_df['pos'] == pos]
    if len(sub) == 0:
        continue
    for aa, grp in sub.groupby('aa'):
        # 配对胜率：该残基与其他残基配对时，能量更高的比例
        wins = 0
        total = 0
        for _, r1 in grp.iterrows():
            for _, r2 in sub[sub['aa'] != aa].iterrows():
                total += 1
                if r1['energy'] > r2['energy']:
                    wins += 1
        summary_rows.append({
            'pos': pos,
            'aa': aa,
            'n': len(grp),
            'mean_energy': grp['energy'].mean(),
            'median_energy': grp['energy'].median(),
            'min_energy': grp['energy'].min(),
            'max_energy': grp['energy'].max(),
            'win_rate': wins / total if total > 0 else np.nan,
        })

residue_summary = (pd.DataFrame(summary_rows)
                   .sort_values(['pos', 'mean_energy'], ascending=[True, False])
                   .reset_index(drop=True))
residue_summary.to_csv(f'{OUTDIR}/residue_energy_summary.csv', index=False)
print(f'[输出] {OUTDIR}/residue_energy_summary.csv')
print('\n各位点残基-能量汇总（按均值降序）:')
for pos in [12, 112, 116]:
    sub = residue_summary[residue_summary['pos'] == pos]
    if len(sub) == 0:
        continue
    print(f'\n--- 位点 {pos} ---')
    print(sub[['aa', 'n', 'mean_energy', 'median_energy',
               'min_energy', 'max_energy', 'win_rate']].to_string(index=False))

# ============================================================
# 1. d_score 与 n_diff_sites 关系
# ============================================================
print('\n' + '=' * 90)
print('1. d_score 与 n_diff_sites 关系')
print('=' * 90)

corr = pair_df[['d_score', 'n_diff_sites']].corr().iloc[0, 1]
print(f'Pearson 相关: {corr:.3f}')

coef = np.polyfit(pair_df['n_diff_sites'], pair_df['d_score'], 1)
pair_df['d_score_fit'] = np.polyval(coef, pair_df['n_diff_sites'])
pair_df['d_score_resid'] = pair_df['d_score'] - pair_df['d_score_fit']
print(f'拟合: d_score ≈ {coef[0]:.3f} * n_diff_sites + {coef[1]:.3f}')

pair_df.to_csv(f'{OUTDIR}/pair_level_base.csv', index=False)

# ============================================================
# 2. 单位点富集（加权版）
# ============================================================
print('\n' + '=' * 90)
print('2. 单位点富集（高 d_score 配对 vs 全体，加权）')
print('=' * 90)

def site_enrichment_weighted(df, pair_df_base, score_col='d_score',
                             threshold=10, use_resid=False):
    if use_resid:
        high_pair_ids = pair_df_base[pair_df_base['d_score_resid'] > threshold][['gst1', 'gst2']]
    else:
        high_pair_ids = pair_df_base[pair_df_base[score_col] > threshold][['gst1', 'gst2']]
    high = df.merge(high_pair_ids, on=['gst1', 'gst2'])
    n_high = len(high_pair_ids)
    n_all = len(pair_df_base)

    high_pairs = high.drop_duplicates(['gst1', 'gst2'])
    all_pairs = df.drop_duplicates(['gst1', 'gst2'])

    if USE_WEIGHT:
        f_high = high_pairs.groupby('pos_only')['weight'].sum() / max(n_high, 1)
        f_all = all_pairs.groupby('pos_only')['weight'].sum() / max(n_all, 1)
    else:
        f_high = high_pairs['pos_only'].value_counts() / max(n_high, 1)
        f_all = all_pairs['pos_only'].value_counts() / max(n_all, 1)

    out = pd.DataFrame({'freq_all': f_all, 'freq_high': f_high}).fillna(0)
    out['enrichment'] = out['freq_high'] / out['freq_all'].replace(0, np.nan)
    out['n_high'] = high_pairs['pos_only'].value_counts().reindex(out.index).fillna(0).astype(int)
    out['n_all'] = all_pairs['pos_only'].value_counts().reindex(out.index).fillna(0).astype(int)
    out = out.sort_values('enrichment', ascending=False)
    out.index.name = 'pos'
    return out.reset_index()

enr_raw = site_enrichment_weighted(long_df, pair_df, 'd_score', 10, use_resid=False)
enr_res = site_enrichment_weighted(long_df, pair_df, 'd_score_resid', 3.0, use_resid=True)

print('\n[原始 d_score > 10] 富集位点 top15:')
print(enr_raw.head(15).to_string(index=False))
print('\n[残差 d_score_resid > 3] 富集位点 top15:')
print(enr_res.head(15).to_string(index=False))

enr_raw.to_csv(f'{OUTDIR}/site_enrichment_raw.csv', index=False)
enr_res.to_csv(f'{OUTDIR}/site_enrichment_resid.csv', index=False)

merged = enr_raw.merge(enr_res, on='pos', suffixes=('_raw', '_res'))
both = merged[(merged['enrichment_raw'] > 1.2) & (merged['enrichment_res'] > 1.2)]
both = both.sort_values('enrichment_res', ascending=False)
both.to_csv(f'{OUTDIR}/site_enrichment_both.csv', index=False)

# ============================================================
# 3. 方向性突变富集（加权版）
# ============================================================
print('\n' + '=' * 90)
print('3. 方向性突变富集（high_low_mut = 高分残基>低分残基，加权）')
print('=' * 90)

def mut_enrichment_weighted(df, pair_df_base, mut_col='high_low_mut',
                            score_col='d_score', threshold=10, min_count=3):
    n_all = len(pair_df_base)
    high_pair_ids = pair_df_base[pair_df_base[score_col] > threshold][['gst1', 'gst2']]
    high = df.merge(high_pair_ids, on=['gst1', 'gst2'])
    n_high = len(high_pair_ids)

    high_pairs = high.drop_duplicates(['gst1', 'gst2'])
    all_pairs = df.drop_duplicates(['gst1', 'gst2'])

    if USE_WEIGHT:
        f_high = high_pairs.groupby(mut_col)['weight'].sum() / max(n_high, 1)
        f_all = all_pairs.groupby(mut_col)['weight'].sum() / max(n_all, 1)
    else:
        f_high = high_pairs[mut_col].value_counts() / max(n_high, 1)
        f_all = all_pairs[mut_col].value_counts() / max(n_all, 1)

    out = pd.DataFrame({'freq_all': f_all, 'freq_high': f_high}).fillna(0)
    out['enrichment'] = out['freq_high'] / out['freq_all'].replace(0, np.nan)
    out['n_high'] = high_pairs[mut_col].value_counts().reindex(out.index).fillna(0).astype(int)
    out['n_all'] = all_pairs[mut_col].value_counts().reindex(out.index).fillna(0).astype(int)
    out = out[out['n_high'] >= min_count]
    return (out.sort_values('enrichment', ascending=False)
            .reset_index().rename(columns={'index': mut_col}))

mut_enr_dir = mut_enrichment_weighted(long_df, pair_df, 'high_low_mut', 'd_score', 10, min_count=3)
print('\n方向性突变富集（高 d_score > 10，按 high_low_mut，加权）top20:')
print(mut_enr_dir.head(20).to_string(index=False))
mut_enr_dir.to_csv(f'{OUTDIR}/mut_enrichment_directional.csv', index=False)

mut_enr_nd = mut_enrichment_weighted(long_df, pair_df, 'mut_canon', 'd_score', 10, min_count=3)
mut_enr_nd.to_csv(f'{OUTDIR}/mut_enrichment_nondirectional.csv', index=False)

# ============================================================
# 4. 高分特有突变（加权版）
# ============================================================
print('\n' + '=' * 90)
print('4. 高分特有方向性突变（高分配对有，低分配对几乎没有）')
print('=' * 90)

high_ids = pair_df[pair_df['d_score'] > 10][['gst1', 'gst2']]
low_ids = pair_df[pair_df['d_score'] < 3][['gst1', 'gst2']]

high_sub = long_df.merge(high_ids, on=['gst1', 'gst2'])
low_sub = long_df.merge(low_ids, on=['gst1', 'gst2'])

if USE_WEIGHT:
    high_mut_count = high_sub.drop_duplicates(['gst1', 'gst2']).groupby('high_low_mut')['weight'].sum()
    low_mut_count = low_sub.drop_duplicates(['gst1', 'gst2']).groupby('high_low_mut')['weight'].sum()
else:
    high_mut_count = high_sub.drop_duplicates(['gst1', 'gst2'])['high_low_mut'].value_counts()
    low_mut_count = low_sub.drop_duplicates(['gst1', 'gst2'])['high_low_mut'].value_counts()

high_specific = []
for m, c_high in high_mut_count.items():
    c_low = low_mut_count.get(m, 0)
    if c_high >= 3 and c_low <= 1:
        high_specific.append({
            'high_low_mut': m,
            'n_high': float(c_high),
            'n_low': float(c_low),
            'ratio': c_high / max(c_low, 0.5),
        })

high_specific_df = (pd.DataFrame(high_specific)
                    .sort_values(['n_high', 'ratio'], ascending=False)
                    .reset_index(drop=True))
print(high_specific_df.head(20).to_string(index=False))
high_specific_df.to_csv(f'{OUTDIR}/high_specific_muts_directional.csv', index=False)

# ============================================================
# 5. 双突变组合（加权版 + 共线过滤）
# ============================================================
print('\n' + '=' * 90)
print('5. 双突变组合统计（方向版，支持度 >= 5，去共线）')
print('=' * 90)

pair_muts = long_df.groupby(['gst1', 'gst2'])['high_low_mut'].apply(set).to_dict()
pair_dscore = pair_df.set_index(['gst1', 'gst2'])['d_score'].to_dict()
pair_dresid = pair_df.set_index(['gst1', 'gst2'])['d_score_resid'].to_dict()
pair_weight = pair_df.set_index(['gst1', 'gst2'])['weight'].to_dict() if USE_WEIGHT else None

combo_stats = defaultdict(list)
for (g1, g2), muts in pair_muts.items():
    for combo in combinations(sorted(muts), 2):
        w = pair_weight[(g1, g2)] if USE_WEIGHT else 1.0
        combo_stats[combo].append((pair_dscore[(g1, g2)],
                                   pair_dresid[(g1, g2)],
                                   (g1, g2), w))

rows = []
for combo, vals in combo_stats.items():
    if len(vals) >= 5:
        d = np.array([v[0] for v in vals])
        r = np.array([v[1] for v in vals])
        w = np.array([v[3] for v in vals])
        pair_set = frozenset(v[2] for v in vals)
        rows.append({
            'combo': '+'.join(combo),
            'n_pairs': len(vals),
            'mean_d': d.mean(),
            'weighted_mean_d': np.average(d, weights=w) if USE_WEIGHT else d.mean(),
            'median_d': np.median(d),
            'max_d': d.max(),
            'mean_resid': r.mean(),
            '_pair_set': pair_set,
        })

combo_df_raw = pd.DataFrame(rows)
combo_df_raw['_n_mut'] = combo_df_raw['combo'].str.count(r'\+') + 1
combo_df_raw = combo_df_raw.sort_values(['n_pairs', '_n_mut'], ascending=[False, True])

kept_rows = []
kept_pair_sets = []
for _, r in combo_df_raw.iterrows():
    ps = r['_pair_set']
    if any(ps == kps for kps in kept_pair_sets):
        continue
    kept_rows.append(r)
    kept_pair_sets.append(ps)

combo_df = pd.DataFrame(kept_rows).drop(columns=['_pair_set', '_n_mut'])
combo_df = combo_df.sort_values('weighted_mean_d', ascending=False).reset_index(drop=True)
print(combo_df.head(20).to_string(index=False))
combo_df.to_csv(f'{OUTDIR}/combo_double_stats_directional.csv', index=False)

# ============================================================
# 6. 少差异位点 + 高 d_score 配对
# ============================================================
print('\n' + '=' * 90)
print('6. 少差异位点 + 高 d_score 配对（方向版）')
print('=' * 90)

few_diff = pair_df[(pair_df['n_diff_sites'] <= 5) &
                   (pair_df['d_score'] > 5)].sort_values('d_score', ascending=False)

print(f'共 {len(few_diff)} 对:')
print(few_diff[['gst1', 'gst2', 'score1', 'score2', 'd_score', 'n_diff_sites']].to_string(index=False))

few_diff_rows = []
for _, r in few_diff.iterrows():
    g1, g2 = r['gst1'], r['gst2']
    sub = long_df[(long_df['gst1'] == g1) & (long_df['gst2'] == g2)].sort_values('pos_only')
    if r['score1'] >= r['score2']:
        hi_gst, lo_gst = g1, g2
    else:
        hi_gst, lo_gst = g2, g1
    print(f"\n{g1} ({r['score1']:.2f}) vs {g2} ({r['score2']:.2f}), "
          f"Δscore = {r['d_score']:.2f}, 差异位点 = {r['n_diff_sites']}")
    print(f"  高分方: {hi_gst}，低分方: {lo_gst}")
    for _, m in sub.iterrows():
        print(f"    {m['high_low_mut']:>10s}  ({m['aa1']} -> {m['aa2']})")
        few_diff_rows.append({
            'gst1': g1, 'gst2': g2,
            'd_score': r['d_score'],
            'pos': int(m['pos']),
            'high_low_mut': m['high_low_mut'],
        })

if few_diff_rows:
    few_df_long = pd.DataFrame(few_diff_rows)
    few_df_long.to_csv(f'{OUTDIR}/few_diff_pairs_detail.csv', index=False)
    print('\n这些配对中最常出现的方向性突变:')
    print(few_df_long['high_low_mut'].value_counts().to_string())
else:
    few_df_long = pd.DataFrame(columns=['high_low_mut'])

few_diff.to_csv(f'{OUTDIR}/few_diff_high_dscore_pairs.csv', index=False)

# ============================================================
# 7. 置换检验（GST 层级，加权版）
# ============================================================
print('\n' + '=' * 90)
print('7. 置换检验（GST 层级）：候选方向性突变的平均 d_score')
print('=' * 90)

mut_to_pairs = defaultdict(list)
for (g1, g2), muts in pair_muts.items():
    for m in muts:
        mut_to_pairs[m].append((g1, g2))

def perm_test_gst_level(target_mut, n_perm=1000):
    pairs_with_mut = mut_to_pairs.get(target_mut, [])
    if len(pairs_with_mut) == 0:
        return None

    if USE_WEIGHT:
        obs = np.average([pair_dscore[k] for k in pairs_with_mut],
                         weights=[pair_weight[k] for k in pairs_with_mut])
    else:
        obs = np.mean([pair_dscore[k] for k in pairs_with_mut])

    perm_means = np.empty(n_perm)
    for i in range(n_perm):
        shuffled_ids = RNG.permutation(gst_ids)
        remap = dict(zip(gst_ids, shuffled_ids))
        vals = []
        ws = []
        for g1, g2 in pairs_with_mut:
            new_g1, new_g2 = remap[g1], remap[g2]
            vals.append(abs(score_map[new_g1] - score_map[new_g2]))
            if USE_WEIGHT:
                ws.append(abs(score_map[new_g1] - score_map[new_g2]))
        if USE_WEIGHT:
            perm_means[i] = np.average(vals, weights=ws)
        else:
            perm_means[i] = np.mean(vals)

    p = (perm_means >= obs).mean()
    return obs, p, perm_means.mean(), perm_means.std()

candidates = mut_enr_dir.head(15)['high_low_mut'].tolist()
perm_rows = []
for m in candidates:
    res = perm_test_gst_level(m, n_perm=1000)
    if res is None:
        continue
    obs, p, mu, sd = res
    perm_rows.append({
        'high_low_mut': m,
        'n_pairs_with_mut': len(mut_to_pairs[m]),
        'obs_mean_d': obs,
        'perm_mean_d': mu,
        'perm_sd_d': sd,
        'p_value': p,
    })

if perm_rows:
    perm_df = pd.DataFrame(perm_rows).sort_values('p_value').reset_index(drop=True)
    print('\n方向性突变的 GST 层级置换检验:')
    print(perm_df.to_string(index=False))
    perm_df.to_csv(f'{OUTDIR}/permutation_test_gst_level.csv', index=False)
else:
    print('\n无有效检验结果')
    perm_df = pd.DataFrame()

# ============================================================
# 8. 交互项回归
# ============================================================
print('\n' + '=' * 90)
print('8. 交互项回归：组合效应是否超出单效应之和')
print('=' * 90)

muts_in_combos = set()
for combo in combo_df['combo']:
    for m in combo.split('+'):
        muts_in_combos.add(m)
for m in mut_enr_dir.head(10)['high_low_mut']:
    muts_in_combos.add(m)

all_mut_support = (long_df.drop_duplicates(['gst1', 'gst2'])
                   ['high_low_mut'].value_counts())
top_muts_reg = sorted([m for m in muts_in_combos
                       if all_mut_support.get(m, 0) >= 5])
print(f'参与回归的突变数: {len(top_muts_reg)}')

def safe_name(m):
    return 'has_' + m.replace(':', '_').replace('>', '_to_')

feat_rows = []
for (g1, g2), muts in pair_muts.items():
    row = {'gst1': g1, 'gst2': g2, 'd_score': pair_dscore[(g1, g2)]}
    for m in top_muts_reg:
        row[safe_name(m)] = int(m in muts)
    feat_rows.append(row)
feat_df = pd.DataFrame(feat_rows)

inter_rows = []
for _, row in combo_df.iterrows():
    m1, m2 = row['combo'].split('+')
    if m1 not in top_muts_reg or m2 not in top_muts_reg:
        continue
    n1, n2 = safe_name(m1), safe_name(m2)
    n_both = int((feat_df[n1] & feat_df[n2]).sum())
    if n_both < 3:
        continue
    formula = f"d_score ~ {n1} + {n2} + {n1}:{n2}"
    try:
        model = smf.ols(formula, data=feat_df).fit()
    except Exception:
        continue
    inter_rows.append({
        'combo': row['combo'],
        'n_pairs_with_both': n_both,
        'coef_m1': model.params[n1],
        'coef_m2': model.params[n2],
        'coef_interaction': model.params[f'{n1}:{n2}'],
        'p_interaction': model.pvalues[f'{n1}:{n2}'],
    })

if inter_rows:
    inter_df = pd.DataFrame(inter_rows).sort_values('p_interaction').reset_index(drop=True)
    print('\n交互项回归结果（按 p 排序）:')
    print(inter_df.to_string(index=False))
    inter_df.to_csv(f'{OUTDIR}/interaction_regression.csv', index=False)
else:
    print('\n无有效交互项回归结果')
    inter_df = pd.DataFrame()

# ============================================================
# 8.5 双位点组合置换检验
# ============================================================
print('\n' + '=' * 90)
print('8.5 双位点组合置换检验')
print('=' * 90)

def perm_test_combo_event(m1, m2, n_perm=1000):
    pairs_both = [k for k, muts in pair_muts.items()
                  if m1 in muts and m2 in muts]
    if len(pairs_both) < 3:
        return None
    if USE_WEIGHT:
        obs = np.average([pair_dscore[k] for k in pairs_both],
                         weights=[pair_weight[k] for k in pairs_both])
    else:
        obs = np.mean([pair_dscore[k] for k in pairs_both])
    perm_means = np.empty(n_perm)
    for i in range(n_perm):
        shuffled_ids = RNG.permutation(gst_ids)
        remap = dict(zip(gst_ids, shuffled_ids))
        vals = [abs(score_map[remap[g1]] - score_map[remap[g2]])
                for g1, g2 in pairs_both]
        perm_means[i] = np.mean(vals)
    p = (perm_means >= obs).mean()
    return obs, p, perm_means.mean(), perm_means.std(), len(pairs_both)

def perm_test_increment(m1, m2, n_perm=1000):
    pairs_with_m1 = [k for k, muts in pair_muts.items() if m1 in muts]
    pairs_m1_m2 = [k for k in pairs_with_m1 if m2 in pair_muts[k]]
    pairs_m1_only = [k for k in pairs_with_m1 if m2 not in pair_muts[k]]
    if len(pairs_m1_m2) < 3 or len(pairs_m1_only) < 3:
        return None
    obs_diff = (np.mean([pair_dscore[k] for k in pairs_m1_m2]) -
                np.mean([pair_dscore[k] for k in pairs_m1_only]))
    n_with = len(pairs_m1_m2)
    perm_diffs = np.empty(n_perm)
    for i in range(n_perm):
        indices = RNG.permutation(len(pairs_with_m1))
        with_idx = set(indices[:n_with].tolist())
        with_d = np.mean([pair_dscore[pairs_with_m1[i]] for i in with_idx])
        without_d = np.mean([pair_dscore[pairs_with_m1[i]]
                             for i in range(len(pairs_with_m1))
                             if i not in with_idx])
        perm_diffs[i] = with_d - without_d
    p = (perm_diffs >= obs_diff).mean()
    return (obs_diff, p, perm_diffs.mean(), perm_diffs.std(),
            len(pairs_m1_m2), len(pairs_m1_only))

combo_test_rows = []
for _, row in combo_df.iterrows():
    combo = row['combo']
    m1, m2 = combo.split('+')
    record = {'combo': combo, 'n_pairs': row['n_pairs'],
              'weighted_mean_d': row['weighted_mean_d']}

    res_a = perm_test_combo_event(m1, m2, n_perm=1000)
    if res_a:
        obs, p, mu, sd, n = res_a
        record.update({
            'n_both': n,
            'obs_combo': obs,
            'perm_combo_mean': mu,
            'p_combo': p,
        })

    res_b1 = perm_test_increment(m1, m2, n_perm=1000)
    if res_b1:
        obs_d, p, mu, sd, n_with, n_without = res_b1
        record.update({
            'inc_m2|m1_obs': obs_d,
            'inc_m2|m1_p': p,
            'inc_m2|m1_n_with': n_with,
            'inc_m2|m1_n_without': n_without,
        })

    res_b2 = perm_test_increment(m2, m1, n_perm=1000)
    if res_b2:
        obs_d, p, mu, sd, n_with, n_without = res_b2
        record.update({
            'inc_m1|m2_obs': obs_d,
            'inc_m1|m2_p': p,
        })

    combo_test_rows.append(record)

if combo_test_rows:
    combo_test_df = pd.DataFrame(combo_test_rows)
    print('\n双位点组合检验结果:')
    print(combo_test_df.to_string(index=False))
    combo_test_df.to_csv(f'{OUTDIR}/combo_permutation_tests.csv', index=False)

# ============================================================
# 9. 汇总候选
# ============================================================
print('\n' + '=' * 90)
print('9. 汇总候选')
print('=' * 90)

summary_lines = []
summary_lines.append(f'=== 参数 ===')
summary_lines.append(f'MIN_DELTA = {MIN_DELTA}')
summary_lines.append(f'USE_WEIGHT = {USE_WEIGHT}')
summary_lines.append(f'WEIGHT_POWER = {WEIGHT_POWER}')
summary_lines.append(f'过滤后配对数 = {len(pair_df)}')
summary_lines.append(f'过滤后差异事件数 = {len(long_df)}')

summary_lines.append('\n=== 残基-能量汇总（关键位点）===')
for pos in [12, 112, 116]:
    sub = residue_summary[residue_summary['pos'] == pos]
    if len(sub) == 0:
        continue
    summary_lines.append(f'\n  位点 {pos}:')
    for _, r in sub.iterrows():
        summary_lines.append(
            f"    {r['aa']}: n={r['n']}, mean={r['mean_energy']:.2f}, "
            f"win_rate={r['win_rate']:.2%}")

summary_lines.append('\n=== 单位点候选（raw & resid 都富集）===')
if len(both) > 0:
    for _, r in both.iterrows():
        summary_lines.append(
            f"  pos {int(r['pos'])}: enrich_raw={r['enrichment_raw']:.2f}, "
            f"enrich_resid={r['enrichment_res']:.2f}")
else:
    summary_lines.append('  （无）')

summary_lines.append('\n=== 方向性突变候选（高 d_score 富集，n_high >= 3，加权）===')
for _, r in mut_enr_dir.head(10).iterrows():
    summary_lines.append(
        f"  {r['high_low_mut']}: n_high={int(r['n_high'])}, "
        f"n_all={int(r['n_all'])}, enrich={r['enrichment']:.2f}")

summary_lines.append('\n=== GST 层级置换 p<0.05（方向性突变）===')
if len(perm_df) > 0:
    sig = perm_df[perm_df['p_value'] < 0.05]
    for _, r in sig.iterrows():
        summary_lines.append(
            f"  {r['high_low_mut']}: obs={r['obs_mean_d']:.2f}, "
            f"perm={r['perm_mean_d']:.2f}, p={r['p_value']:.3f}")
else:
    summary_lines.append('  （无）')

summary_lines.append('\n=== 交互项显著组合（p<0.05）===')
if len(inter_df) > 0:
    sig_int = inter_df[inter_df['p_interaction'] < 0.05]
    if len(sig_int) > 0:
        for _, r in sig_int.iterrows():
            summary_lines.append(
                f"  {r['combo']}: interaction={r['coef_interaction']:.3f}, "
                f"p={r['p_interaction']:.3f}")
    else:
        summary_lines.append('  （无显著交互）')
else:
    summary_lines.append('  （无有效结果）')

summary_lines.append('\n=== 双位点组合置换（p<0.05）===')
if combo_test_rows:
    ct = pd.DataFrame(combo_test_rows)
    if 'p_combo' in ct.columns:
        sig_ct = ct[ct['p_combo'] < 0.05]
        if len(sig_ct) > 0:
            summary_lines.append('  组合事件:')
            for _, r in sig_ct.iterrows():
                summary_lines.append(
                    f"    {r['combo']}: obs={r['obs_combo']:.2f}, "
                    f"p={r['p_combo']:.3f}, n={r['n_both']}")
    inc_cols = [c for c in ct.columns if c.startswith('inc_') and c.endswith('_p')]
    for col in inc_cols:
        sig_inc = ct[ct[col] < 0.05]
        if len(sig_inc) > 0:
            summary_lines.append(f'  增量效应 ({col}):')
            for _, r in sig_inc.iterrows():
                summary_lines.append(f"    {r['combo']}: p={r[col]:.3f}")

summary_text = '\n'.join(summary_lines)
print(summary_text)
with open(f'{OUTDIR}/summary.txt', 'w', encoding='utf-8') as f:
    f.write(summary_text)

print(f'\n所有结果已保存到 ./{OUTDIR}/')
