"""
Stage 3 按位点分层的残基物理化学性质分析

分析逻辑：
  全局相关（已做）→ 混了不同位点，信号互相抵消
  按位点分层 → 每个位点单独看，物理意义明确

输出：
  - 每个位点内，ΔKD / Δvol / Δchg 与 mean_d_score 的 Spearman 相关
  - 候选位点（8、114、32、111 等）的详细分解
  - 位点内突变方向表（每个突变方向的性质差异 + 平均 d_score）
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUTDIR = 'ai_out'
os.makedirs(OUTDIR, exist_ok=True)

# 候选位点（来自统计结果）
CANDIDATE_POSITIONS = [8, 9, 10, 11, 12, 32, 33, 34, 36, 37, 38, 40,
                       104, 110, 111, 113, 114, 115, 118, 119,
                       120, 121, 173, 175, 179]

# ============================================================
# 残基性质表
# ============================================================
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
      'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
      'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
      'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}

VOL = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
       'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
       'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 122.5,
       'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}

CHG = {'D': -1, 'E': -1, 'K': 1, 'R': 1, 'H': 0.1}

# 侧链类型（可选，用于后续机制讨论）
SIDECHAIN_TYPE = {
    'A': 'aliphatic', 'V': 'aliphatic_branched', 'L': 'aliphatic',
    'I': 'aliphatic_branched', 'P': 'cyclic', 'M': 'thioether',
    'F': 'aromatic', 'W': 'aromatic', 'Y': 'aromatic',
    'S': 'polar', 'T': 'polar', 'N': 'polar', 'Q': 'polar',
    'C': 'polar', 'G': 'minimal',
    'D': 'neg', 'E': 'neg', 'K': 'pos', 'R': 'pos', 'H': 'aromatic_pos',
}


# ============================================================
# 1. 载入事件级数据（per pair, per site, per mutation direction）
# ============================================================
# ============================================================
# 1. 载入事件级数据
# ============================================================
def load_event_data():
    """
    从 residue_props_per_event.csv 载入。
    如果缺 aa_high/aa_low，从 high_low_mut 现场解析。
    """
    path = f'{OUTDIR}/residue_props_per_event.csv'
    if not os.path.exists(path):
        print(f'[信息] {path} 不存在，从 all_pairwise_diff_residues.csv 重建')
        return rebuild_event_data()

    print(f'[载入] {path}')
    df = pd.read_csv(path)

    # 关键修复：如果没有 aa_high / aa_low，从 high_low_mut 解析
    if 'aa_high' not in df.columns or 'aa_low' not in df.columns:
        print('[修复] 缺 aa_high/aa_low 列，从 high_low_mut 现场解析')

        def parse_mut(s):
            try:
                # 格式：pos:aa_high>aa_low
                _, mut_part = s.split(':')
                aa_high, aa_low = mut_part.split('>')
                return aa_high, aa_low
            except (ValueError, AttributeError):
                return None, None

        parsed = df['high_low_mut'].apply(parse_mut)
        df['aa_high'] = [p[0] for p in parsed]
        df['aa_low'] = [p[1] for p in parsed]

        # 顺便补齐可能缺失的 d_kd / d_vol / d_chg
        if 'd_kd' not in df.columns:
            df['d_kd'] = df.apply(
                lambda r: KD.get(r['aa_high'], 0) - KD.get(r['aa_low'], 0),
                axis=1
            )
        if 'd_vol' not in df.columns:
            df['d_vol'] = df.apply(
                lambda r: VOL.get(r['aa_high'], 0) - VOL.get(r['aa_low'], 0),
                axis=1
            )
        if 'd_chg' not in df.columns:
            df['d_chg'] = df.apply(
                lambda r: CHG.get(r['aa_high'], 0) - CHG.get(r['aa_low'], 0),
                axis=1
            )

        # 保存修复后的版本，下次直接用
        df.to_csv(path, index=False)
        print(f'[修复] 已更新 {path}')

    return df

def rebuild_event_data():
    """从 all_pairwise_diff_residues.csv 重建带方向的事件表"""
    long_df = pd.read_csv('all_pairwise_diff_residues.csv')

    # 如果缺 score1/score2，从 binding_energy.csv 合并
    if 'score1' not in long_df.columns or 'score2' not in long_df.columns:
        pheno = pd.read_csv('binding_energy.csv').set_index('GST_ID')
        scores = pheno['Binding_Energy'].to_dict()
        long_df['score1'] = long_df['gst1'].map(scores)
        long_df['score2'] = long_df['gst2'].map(scores)

    def _canon(row):
        if row['score1'] > row['score2']:
            hi, lo = str(row['aa1']), str(row['aa2'])
        elif row['score2'] > row['score1']:
            hi, lo = str(row['aa2']), str(row['aa1'])
        else:
            hi, lo = sorted([str(row['aa1']), str(row['aa2'])], reverse=True)
        return f"{int(row['pos'])}:{hi}>{lo}"

    long_df['high_low_mut'] = long_df.apply(_canon, axis=1)

    records = []
    for _, row in long_df.iterrows():
        try:
            pos_str, mut_str = row['high_low_mut'].split(':')
            aa_high, aa_low = mut_str.split('>')
        except ValueError:
            continue
        if aa_high not in KD or aa_low not in KD:
            continue

        records.append({
            'pos': int(pos_str),
            'high_low_mut': row['high_low_mut'],
            'gst1': row['gst1'],
            'gst2': row['gst2'],
            'd_score': row['d_score'],
            'aa_high': aa_high,      # 确保有
            'aa_low': aa_low,        # 确保有
            'd_kd': KD[aa_high] - KD[aa_low],
            'd_vol': VOL[aa_high] - VOL[aa_low],
            'd_chg': CHG.get(aa_high, 0) - CHG.get(aa_low, 0),
        })

    df = pd.DataFrame(records)
    df.to_csv(f'{OUTDIR}/residue_props_per_event.csv', index=False)
    print(f'[输出] {OUTDIR}/residue_props_per_event.csv ({len(df)} 行，含 aa_high/aa_low)')
    return df

# ============================================================
# 2. 按位点分层：计算每个位点内性质与 d_score 的相关
# ============================================================
def stratified_correlation(event_df, min_mutations=2):
    """
    对每个位点，聚合到突变方向，计算性质差异与 d_score 的 Spearman 相关。
    只保留有 >= min_mutations 个不同突变方向的位点。
    """
    rows = []

    for pos, sub in event_df.groupby('pos'):
        # 聚合到突变方向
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

        # 每个性质独立做相关（要求至少两个不同的性质值）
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

    # 按 d_kd_p 升序（最显著在前）
    result = result.sort_values('d_kd_p', na_position='last')
    result.to_csv(f'{OUTDIR}/stage3_stratified_by_pos.csv', index=False)
    return result


# ============================================================
# 3. 候选位点详细分解
# ============================================================
def detail_candidate_positions(event_df, positions):
    """
    对每个候选位点，输出：
      - 所有突变方向及其性质差异、平均 d_score
    """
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


# ============================================================
# 4. 打印报告
# ============================================================
def print_report(strat_df, detail_df, candidate_positions):
    print('=' * 90)
    print('[Stage 3 分层版] 各位点内残基性质与 d_score 的相关')
    print('=' * 90)

    if len(strat_df) == 0:
        print('无足够位点做分层相关（需 >= 2 个突变方向）')
        return

    # 筛选有统计意义的
    strat_df = strat_df.copy()
    strat_df['min_p'] = strat_df[['d_kd_p', 'd_vol_p', 'd_chg_p']].min(axis=1)
    sig = strat_df[strat_df['min_p'] < 0.10]

    print(f'\n共 {len(strat_df)} 个位点可做分层相关，其中 {len(sig)} 个 min_p < 0.10')
    print('\n--- 位点内相关性（按最强性质 p 值排序）---')
    cols = ['pos', 'n_mutation_directions', 'n_events', 'mean_d_score',
            'd_kd_rho', 'd_kd_p', 'd_vol_rho', 'd_vol_p',
            'd_chg_rho', 'd_chg_p']
    print(strat_df[cols].head(25).to_string(index=False))

    # ============================================================
    # 候选位点详细
    # ============================================================
    print('\n' + '=' * 90)
    print('[候选位点详细分解]')
    print('=' * 90)

    for pos in candidate_positions:
        sub = detail_df[detail_df['pos'] == pos]
        if len(sub) == 0:
            continue

        print(f'\n--- 位点 {pos} ---')
        cols_show = ['mutation', 'n_events', 'mean_d_score',
                     'd_kd', 'd_vol', 'd_chg',
                     'high_sidechain', 'low_sidechain']
        print(sub[cols_show].to_string(index=False))


# ============================================================
# 5. 主入口
# ============================================================
def main():
    print('[载入事件级数据]')
    event_df = load_event_data()
    print(f'  {len(event_df)} 个事件，{event_df["high_low_mut"].nunique()} 个突变方向')
    print(f'  {event_df["pos"].nunique()} 个位点')

    # 分层相关
    print('\n[分层相关计算]')
    strat_df = stratified_correlation(event_df, min_mutations=2)
    print(f'  {len(strat_df)} 个位点可做相关（>= 2 个突变方向）')

    # 候选位点详细
    print('\n[候选位点详细分解]')
    detail_df = detail_candidate_positions(event_df, CANDIDATE_POSITIONS)
    detail_df.to_csv(f'{OUTDIR}/stage3_candidate_detail.csv', index=False)
    print(f'  [输出] {OUTDIR}/stage3_candidate_detail.csv')

    # 打印报告
    print_report(strat_df, detail_df, CANDIDATE_POSITIONS)

    print('\n[完成]')
    print(f'  [输出] {OUTDIR}/stage3_stratified_by_pos.csv')
    print(f'  [输出] {OUTDIR}/stage3_candidate_detail.csv')


if __name__ == '__main__':
    main()
