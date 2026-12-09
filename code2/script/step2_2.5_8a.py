#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
STEP 2.5 (Pocket 8Å Focused, Multi-grouping)
Phenotype Separation Analysis within Anthocyanin Binding Pocket
============================================================

Input:
    results/core_high_identity.fasta
    input/binding_energy_high_identity.csv

Output:
    results/step2.5_pocket8A/
        step2_5_pocket8A_AA_identity.csv
        step2_5_pocket8A_PhysChem_6class.csv
        step2_5_pocket8A_PhysChem_3class.csv
        step2_5_pocket8A_mode_comparison.csv
        report.txt
        pocket8A_top_effects.png
============================================================
"""

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal

# ============================================================
# Configuration
# ============================================================
RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "step2.5_pocket8A"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALIGNED_FASTA = RESULTS_DIR / "core_high_identity.fasta"
ENERGY_FILE = Path("input") / "binding_energy_high_identity.csv"

# 花青素 8 Å 范围内残基（1-based，8AGQ 编号）
POCKET_8A = set()
POCKET_8A.update(range(7, 17))       # 7-16
POCKET_8A.update(range(32, 39))      # 32-38
POCKET_8A.update([40, 41])
POCKET_8A.update([53, 54, 55])
POCKET_8A.update([67, 68])
POCKET_8A.update([103, 104])
POCKET_8A.update(range(107, 122))    # 107-121
POCKET_8A.update([123, 124])
POCKET_8A.update([168, 169])
POCKET_8A.update(range(171, 177))    # 171-176
POCKET_8A.update([179, 180])

MIN_NON_GAP_FRACTION = 0.80
MIN_GROUP_SIZE = 3
N_PERMUTATIONS = 10000
N_BOOTSTRAP = 5000
RANDOM_STATE = 42
CI = 0.95
TOP_N = 20

print(f"Pocket 8Å residues: {len(POCKET_8A)}")


# ============================================================
# FASTA reader & energy loader
# ============================================================
def read_fasta(path):
    ids, seqs = [], []
    cur_id, cur_seq = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append("".join(cur_seq).upper())
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
    if cur_id is not None:
        ids.append(cur_id)
        seqs.append("".join(cur_seq).upper())
    return ids, seqs


def load_energy(path, ids):
    df = pd.read_csv(path)[["GST_ID", "Binding_Energy"]].dropna()
    df["Binding_Energy"] = pd.to_numeric(df["Binding_Energy"], errors="coerce")
    df = df.dropna().set_index("GST_ID")["Binding_Energy"]
    return df.reindex(ids).values.astype(float)


# ============================================================
# Load data
# ============================================================
ids_all, seqs_all = read_fasta(ALIGNED_FASTA)
ref_ids = {"8AGQ", "GST-36"}
keep = [i for i, sid in enumerate(ids_all) if sid not in ref_ids]
ids = [ids_all[i] for i in keep]
seqs = [seqs_all[i] for i in keep]
matrix = np.array([list(s) for s in seqs])
energy = load_energy(ENERGY_FILE, ids)
n_seqs, n_sites = matrix.shape
print(f"Sequences: {n_seqs}, Sites: {n_sites}")


# ============================================================
# Grouping functions
# ============================================================
def classify_aa_6class(aa):
    """6 类理化分类"""
    if aa in 'AVLIMG':    return 'Hydrophobic'
    elif aa in 'FYWH':    return 'Aromatic'
    elif aa in 'STNQ':    return 'Polar'
    elif aa in 'KRH':     return 'Positive'
    elif aa in 'DE':      return 'Negative'
    elif aa in 'CP':      return 'Special'
    else:                  return 'Other'


def classify_aa_3class(aa):
    """3 类粗分类"""
    if aa in 'AVLIMGFYWHCP':  return 'Hydrophobic_Aromatic'
    elif aa in 'STNQ':         return 'Polar'
    elif aa in 'KRHDE':        return 'Charged'
    else:                       return 'Other'


GROUPING_MODES = {
    "AA_identity":     None,                   # 按氨基酸身份
    "PhysChem_6class": classify_aa_6class,     # 6类理化
    "PhysChem_3class": classify_aa_3class,     # 3类粗分
}


# ============================================================
# Statistics helpers
# ============================================================
def group_stats_from_arrays(groups_raw):
    """groups_raw: dict {group_name: np.array of energies}"""
    groups = {}
    for r, vals in groups_raw.items():
        if len(vals) == 0:
            continue
        groups[r] = {
            "n": int(len(vals)),
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
        }
    return groups


def calc_max_separation(groups):
    valid = {r: d for r, d in groups.items() if d["n"] >= MIN_GROUP_SIZE}
    if len(valid) < 2:
        return np.nan, None, None
    max_diff = -np.inf
    high, low = None, None
    keys = list(valid.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = abs(valid[keys[i]]["mean"] - valid[keys[j]]["mean"])
            if d > max_diff:
                max_diff = d
                if valid[keys[i]]["mean"] > valid[keys[j]]["mean"]:
                    high, low = keys[i], keys[j]
                else:
                    high, low = keys[j], keys[i]
    return float(max_diff), high, low


def calc_pooled_sd(groups):
    valid = [d for d in groups.values() if d["n"] >= MIN_GROUP_SIZE and not np.isnan(d["sd"])]
    if len(valid) < 2:
        return np.nan
    num, den = 0.0, 0
    for d in valid:
        num += (d["n"] - 1) * d["sd"] ** 2
        den += d["n"] - 1
    return float(np.sqrt(num / den)) if den > 0 else np.nan


def permutation_test(aa_grouped, energy_valid, observed, rng, n_perm=N_PERMUTATIONS):
    if np.isnan(observed):
        return np.nan
    unique = sorted(set(aa_grouped))
    valid = [r for r in unique if np.sum(aa_grouped == r) >= MIN_GROUP_SIZE]
    if len(valid) < 2:
        return np.nan
    mask = np.isin(aa_grouped, valid)
    aa_v = aa_grouped[mask]
    e_v = energy_valid[mask]
    idx = {r: np.where(aa_v == r)[0] for r in valid}
    stats = np.zeros(n_perm)
    for i in range(n_perm):
        sh = rng.permutation(e_v)
        means = [np.mean(sh[idx[r]]) for r in valid]
        stats[i] = np.max(means) - np.min(means)
    return float((np.sum(stats >= observed) + 1) / (n_perm + 1))


def bootstrap_ci(aa_grouped, energy_valid, rng, n_boot=N_BOOTSTRAP):
    valid = [r for r in sorted(set(aa_grouped)) if np.sum(aa_grouped == r) >= MIN_GROUP_SIZE]
    if len(valid) < 2:
        return np.nan, np.nan
    boot = []
    for _ in range(n_boot):
        means = []
        for r in valid:
            vals = energy_valid[aa_grouped == r]
            sampled = rng.choice(vals, size=len(vals), replace=True)
            means.append(np.mean(sampled))
        boot.append(np.max(means) - np.min(means))
    boot = np.array(boot)
    alpha = 1 - CI
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def bh_fdr(p_values):
    p = np.array(p_values, dtype=float)
    q = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = p[valid]
    order = np.argsort(pv)
    sorted_p = pv[order]
    m = len(sorted_p)
    sorted_q = sorted_p * m / np.arange(1, m + 1)
    sorted_q = np.minimum.accumulate(sorted_q[::-1])[::-1]
    sorted_q = np.clip(sorted_q, 0, 1)
    q_valid = np.empty_like(sorted_q)
    q_valid[order] = sorted_q
    q[valid] = q_valid
    return q


# ============================================================
# Core analysis function for one position + one grouping mode
# ============================================================
def analyze_position(column, energy, grouping_func, rng):
    mask = column != "-"
    aa = column[mask]
    y = energy[mask]
    n = len(aa)

    # 分组
    if grouping_func is None:
        aa_grouped = aa
    else:
        aa_grouped = np.array([grouping_func(a) for a in aa])

    # 构建原始分组
    groups_raw = {}
    for r in set(aa_grouped):
        groups_raw[r] = y[aa_grouped == r]

    groups = group_stats_from_arrays(groups_raw)
    valid_groups = {r: d for r, d in groups.items() if d["n"] >= MIN_GROUP_SIZE}
    n_groups = len(valid_groups)
    if n_groups < 2:
        return None

    max_sep, high_aa, low_aa = calc_max_separation(groups)
    pooled_sd = calc_pooled_sd(groups)
    effect = max_sep / pooled_sd if (pooled_sd and pooled_sd > 0 and not np.isnan(max_sep)) else np.nan

    # KW 检验
    kw_groups = [groups_raw[r] for r in valid_groups.keys()]
    try:
        kw_H, kw_p = kruskal(*kw_groups)
        kw_H, kw_p = float(kw_H), float(kw_p)
    except Exception:
        kw_H, kw_p = np.nan, np.nan

    perm_p = permutation_test(aa_grouped, y, max_sep, rng)
    ci_low, ci_high = bootstrap_ci(aa_grouped, y, rng)

    # 熵
    counts = Counter(aa_grouped)
    probs = np.array(list(counts.values())) / n
    ent = -np.sum(probs * np.log2(probs))

    return {
        "N_Valid_Groups": n_groups,
        "Unique_Groups": "".join(sorted(valid_groups.keys())),
        "Shannon_Entropy": ent,
        "Max_Mean_Separation": max_sep,
        "High_Energy_Group": high_aa,
        "Low_Energy_Group": low_aa,
        "Pooled_SD": pooled_sd,
        "Standardized_Separation": effect,
        "Kruskal_H": kw_H,
        "Kruskal_P": kw_p,
        "Permutation_P": perm_p,
        "Bootstrap_CI_Lower": ci_low,
        "Bootstrap_CI_Upper": ci_high,
        "Min_Group_N": min([d["n"] for d in valid_groups.values()]),
        "Max_Group_N": max([d["n"] for d in valid_groups.values()]),
    }


# ============================================================
# Run all three modes
# ============================================================
pocket_sites_0based = [s - 1 for s in sorted(POCKET_8A) if 1 <= s <= n_sites]
print(f"Pocket sites within alignment: {len(pocket_sites_0based)}")

all_results = {}

for mode_name, grouping_func in GROUPING_MODES.items():
    print(f"\n{'=' * 70}")
    print(f"Mode: {mode_name}")
    print(f"{'=' * 70}")

    rng = np.random.default_rng(RANDOM_STATE)
    results = []

    for pos0 in pocket_sites_0based:
        pos1 = pos0 + 1
        column = matrix[:, pos0]

        non_gap_frac = np.mean(column != "-")
        if non_gap_frac < MIN_NON_GAP_FRACTION:
            continue
        unique = set(column[column != "-"])
        if len(unique) < 2:
            continue

        res = analyze_position(column, energy, grouping_func, rng)
        if res is None:
            continue

        res["Position_8AGQ"] = pos1
        res["Mode"] = mode_name
        results.append(res)

    df_mode = pd.DataFrame(results)
    if df_mode.empty:
        print(f"  No valid positions for {mode_name}")
        continue

    df_mode["Permutation_FDR"] = bh_fdr(df_mode["Permutation_P"])
    df_mode["Kruskal_FDR"] = bh_fdr(df_mode["Kruskal_P"])

    df_mode["Rank_Effect"] = df_mode["Standardized_Separation"].rank(ascending=False, method="min")
    df_mode["Rank_Separation"] = df_mode["Max_Mean_Separation"].rank(ascending=False, method="min")
    df_mode["Rank_Permutation"] = df_mode["Permutation_P"].rank(ascending=True, method="min")
    df_mode["Combined_Rank"] = df_mode[["Rank_Effect", "Rank_Separation", "Rank_Permutation"]].mean(axis=1)
    df_mode = df_mode.sort_values("Combined_Rank").reset_index(drop=True)

    df_mode["Strong_Effect"] = df_mode["Standardized_Separation"] >= 0.8
    df_mode["Large_Separation"] = df_mode["Max_Mean_Separation"] >= 3.0
    df_mode["Well_Supported"] = (
        df_mode["Strong_Effect"] &
        df_mode["Large_Separation"] &
        (df_mode["Permutation_P"] < 0.05)
    )

    df_mode.to_csv(OUTPUT_DIR / f"step2_5_pocket8A_{mode_name}.csv", index=False)
    all_results[mode_name] = df_mode

    print(f"  Analyzed positions: {len(df_mode)}")
    print(f"  Permutation FDR < 0.10: {np.sum(df_mode['Permutation_FDR'] < 0.10)}")
    print(f"  Strong effect: {np.sum(df_mode['Strong_Effect'])}")
    print(f"  Well-supported: {np.sum(df_mode['Well_Supported'])}")

    cols = ["Position_8AGQ", "N_Valid_Groups", "Max_Mean_Separation",
            "High_Energy_Group", "Low_Energy_Group",
            "Standardized_Separation", "Permutation_P", "Permutation_FDR",
            "Min_Group_N", "Combined_Rank"]
    print(f"\n  Top 10 ({mode_name}):")
    print(df_mode[cols].head(10).to_string(index=False))


# ============================================================
# Mode comparison
# ============================================================
print("\n" + "=" * 70)
print("Comparison across modes")
print("=" * 70)

comparison = None
for mode_name, df_mode in all_results.items():
    sub = df_mode[["Position_8AGQ", "Standardized_Separation", "Permutation_P"]].copy()
    sub = sub.rename(columns={
        "Standardized_Separation": f"Effect_{mode_name}",
        "Permutation_P": f"P_{mode_name}",
    })
    if comparison is None:
        comparison = sub
    else:
        comparison = comparison.merge(sub, on="Position_8AGQ", how="outer")

comparison = comparison.fillna(np.nan)
# 按 6 类理化的效应量排序
if "Effect_PhysChem_6class" in comparison.columns:
    comparison = comparison.sort_values("Effect_PhysChem_6class", ascending=False)
comparison.to_csv(OUTPUT_DIR / "step2_5_pocket8A_mode_comparison.csv", index=False)

print("\nTop 15 positions (sorted by PhysChem_6class effect):")
print(comparison.head(15).to_string(index=False))


# ============================================================
# Plots
# ============================================================
print("\nGenerating plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (mode_name, df_mode) in zip(axes, all_results.items()):
    plot_df = df_mode.dropna(subset=["Standardized_Separation"]).head(TOP_N)
    plot_df = plot_df.sort_values("Standardized_Separation")
    colors = ["red" if p < 0.05 else "steelblue" for p in plot_df["Permutation_P"]]
    ax.barh(plot_df["Position_8AGQ"].astype(str), plot_df["Standardized_Separation"],
            color=colors, alpha=0.8)
    ax.axvline(0.8, color="gray", linestyle="--", alpha=0.6)
    ax.set_xlabel("Standardized Separation")
    ax.set_title(f"{mode_name}\n(Red: permutation p<0.05)")
    ax.set_ylabel("8AGQ Position")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pocket8A_top_effects.png", dpi=300)
plt.close()


# ============================================================
# Report
# ============================================================
with open(OUTPUT_DIR / "report.txt", "w") as f:
    f.write("STEP 2.5: Pocket 8Å Focused Analysis (Multi-grouping)\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Pocket 8Å residues: {len(POCKET_8A)}\n")
    f.write(f"Variable pocket sites: {len(pocket_sites_0based)}\n\n")

    for mode_name, df_mode in all_results.items():
        f.write(f"\n{'=' * 70}\n")
        f.write(f"Mode: {mode_name}\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"Analyzed positions: {len(df_mode)}\n")
        f.write(f"Permutation FDR < 0.05: {np.sum(df_mode['Permutation_FDR'] < 0.05)}\n")
        f.write(f"Permutation FDR < 0.10: {np.sum(df_mode['Permutation_FDR'] < 0.10)}\n")
        f.write(f"Strong effect: {np.sum(df_mode['Strong_Effect'])}\n")
        f.write(f"Large separation: {np.sum(df_mode['Large_Separation'])}\n")
        f.write(f"Well-supported: {np.sum(df_mode['Well_Supported'])}\n\n")
        f.write("Top 10:\n")
        cols = ["Position_8AGQ", "Unique_Groups", "N_Valid_Groups",
                "Max_Mean_Separation", "High_Energy_Group", "Low_Energy_Group",
                "Standardized_Separation", "Kruskal_P", "Permutation_P",
                "Permutation_FDR", "Min_Group_N", "Combined_Rank"]
        f.write(df_mode[cols].head(10).to_string(index=False))
        f.write("\n")

    f.write("\n\nMode comparison (top 20):\n")
    f.write("=" * 70 + "\n")
    f.write(comparison.head(20).to_string(index=False))

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
