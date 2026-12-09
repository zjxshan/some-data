#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# ============================================================
# 加载 Step 3 保存的数据
# ============================================================
X = np.load("/home/sqs/beilin-2/code/results/step3/X.npy")
y = np.load("/home/sqs/beilin-2/code/results/step3/y.npy")

print(f"X shape: {X.shape}")   # 应为 (35, 723)
print(f"y shape: {y.shape}")   # 应为 (35,)

# ============================================================
# 单变量相关性分析（每个特征 vs 结合能）
# ============================================================
n_features = X.shape[1]
results = []

for col in range(n_features):
    x_col = X[:, col]
    # 跳过常数特征（标准差为0）
    if np.std(x_col) == 0:
        continue
    r, p = pearsonr(x_col, y)
    results.append((col, r, p))

# 排序（按相关系数绝对值从大到小）
results.sort(key=lambda x: abs(x[1]), reverse=True)

# ============================================================
# 输出 Top 20 最强相关特征
# ============================================================
print("\n" + "="*70)
print("Top 20 特征与结合能的单变量相关系数（绝对值）")
print("="*70)
print(f"{'特征索引':<10} {'相关系数 r':<12} {'p值':<10}")
print("-"*70)
for col, r, p in results[:20]:
    print(f"{col:<10} {r:<12.4f} {p:<10.4f}")

# ============================================================
# 统计：|r| > 0.3 的特征有多少？
# ============================================================
strong_count = sum(1 for _, r, _ in results if abs(r) > 0.3)
moderate_count = sum(1 for _, r, _ in results if 0.2 < abs(r) <= 0.3)

print("\n" + "="*70)
print("信号强度统计")
print("="*70)
print(f"特征总数: {len(results)}")
print(f"|r| > 0.3 (强相关): {strong_count} 个")
print(f"0.2 < |r| <= 0.3 (中等相关): {moderate_count} 个")
print(f"|r| <= 0.2 (弱相关): {len(results) - strong_count - moderate_count} 个")

# ============================================================
# 检查最相关的特征是否对应特定残基
# ============================================================
# 特征索引 = 残基索引 * 3 + 属性偏移
# 属性偏移: 0=疏水性, 1=体积, 2=电荷
print("\n" + "="*70)
print("Top 10 强相关特征的残基位置（如果可映射）")
print("="*70)

for col, r, p in results[:10]:
    residue_idx = col // 3   # 0-based 残基索引
    prop_idx = col % 3       # 0=疏水, 1=体积, 2=电荷
    prop_name = ['疏水性', '体积', '电荷'][prop_idx]
    # 注意：这里需要您的 variable_positions 列表才能映射到 MSA 列号
    # 如果您知道 variable_positions 的长度是 241，但具体映射需要读取
    print(f"特征 {col}: 残基索引 {residue_idx}, 属性 {prop_name}, r={r:.4f}, p={p:.4f}")
