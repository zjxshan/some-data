import pandas as pd
import numpy as np
from itertools import combinations
from collections import Counter

df = pd.read_csv('keyaa.csv')
df = df[df['GST_ID'] != '8AGQ'].set_index('GST_ID')

# 所有口袋位点（含 32、111、114、173）
all_sites = ['8AGQ_12', '8AGQ_40', '8AGQ_112', '8AGQ_115', '8AGQ_116', '8AGQ_120', '8AGQ_175']

# 找信息量大的配对
informative_pairs = []
for g1, g2 in combinations(df.index, 2):
    d_score = abs(df.loc[g1, 'Binding_Energy'] - df.loc[g2, 'Binding_Energy'])
    
    diff_sites = []
    for site in all_sites:
        if pd.notna(df.loc[g1, site]) and pd.notna(df.loc[g2, site]):
            if df.loc[g1, site] != df.loc[g2, site]:
                diff_sites.append(site)
    
    # 信息量 = Δscore / 差异位点数（每个位点的"功能贡献"）
    if len(diff_sites) > 0:
        info_per_site = d_score / len(diff_sites)
        informative_pairs.append({
            'gst1': g1, 'gst2': g2,
            'd_score': d_score,
            'n_diff': len(diff_sites),
            'info_per_site': info_per_site,
            'diff_sites': diff_sites,
        })

pairs_df = pd.DataFrame(informative_pairs)

# 按"每个位点的功能贡献"排序
top_pairs = pairs_df.sort_values('info_per_site', ascending=False).head(20)
print('信息量最大的配对（每个差异位点贡献的功能差异）:')
print(top_pairs[['gst1', 'gst2', 'd_score', 'n_diff', 'info_per_site']].to_string(index=False))

# 统计位点在这些配对里的出现频率
site_counter = Counter()
for _, row in top_pairs.iterrows():
    for site in row['diff_sites']:
        site_counter[site] += 1

print('\n高频差异位点:')
for site, count in site_counter.most_common():
    print(f'  {site}: {count} 次')
