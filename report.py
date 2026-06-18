"""
dataset_quality_report.py

数据集质量评估模块，三个维度：
  1. 覆盖度        —— 每个场景有多少司机参与、样本是否均衡
  2. 司机内波动性   —— CV 分布（主指标）、ICC（参考）
  3. 司机间差异性   —— 显著特征比例、效应量分布、std_ratio

输入：
  output/intra_summary.json
  output/inter_summary.json

输出：
  output/dataset_quality.json
  output/dataset_quality_report.txt
  output/dataset_quality_plots/*.png  （每个场景一套图）
"""

import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from collections import defaultdict

# ── 中文字体（Windows 环境）──
plt.rcParams["font.family"]      = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

# ══════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════

def safe_float(v):
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def percentile_str(arr, label=""):
    if not arr:
        return f"{label}  无数据"
    a = np.array(arr)
    return (
        f"{label}  "
        f"min={a.min():.2f}  "
        f"p25={np.percentile(a,25):.2f}  "
        f"p50={np.percentile(a,50):.2f}  "
        f"p75={np.percentile(a,75):.2f}  "
        f"max={a.max():.2f}  "
        f"mean={a.mean():.2f}"
    )


# ══════════════════════════════════════════════
# 核心计算
# ══════════════════════════════════════════════

def compute_quality(intra_summary: dict, inter_summary: dict) -> dict:
    """
    返回 quality_data：
    {
      scene_key: {
        "coverage":    {...},
        "intra":       {...},
        "inter":       {...},
      },
      "_global": {...}
    }
    """
    quality_data = {}
    all_scenes = sorted(set(list(intra_summary.keys()) + list(inter_summary.keys())))

    # ── 全局累积 ──
    g_n_drivers        = []
    g_cv_all           = []
    g_icc_all          = []
    g_effect_all       = []
    g_sig_flags        = []
    g_std_ratio_all    = []

    for scene_key in all_scenes:
        intra_feats = intra_summary.get(scene_key, {})
        inter_feats = inter_summary.get(scene_key, {})
        all_feats   = sorted(set(list(intra_feats.keys()) + list(inter_feats.keys())))
        n_feats     = len(all_feats)

        # ────────────────────────────────────────
        # 维度1：覆盖度
        # ────────────────────────────────────────
        n_drivers_list = []
        for feat_name in all_feats:
            intra = intra_feats.get(feat_name, {})
            n = intra.get("n_drivers_valid")
            if n is not None:
                n_drivers_list.append(int(n))

        # 取最大值作为该场景的"有效司机数"代表值（各特征可能略有差异）
        scene_n_drivers = max(n_drivers_list) if n_drivers_list else 0

        # 低覆盖特征：n_drivers_valid < 场景最大值的 80%
        low_coverage_threshold = scene_n_drivers * 0.8
        low_coverage_feats = [
            f for f in all_feats
            if (intra_feats.get(f, {}).get("n_drivers_valid") or 0) < low_coverage_threshold
        ]

        coverage = {
            "scene_n_drivers":        scene_n_drivers,
            "n_feats":                n_feats,
            "n_drivers_per_feat":     n_drivers_list,
            "low_coverage_feat_count": len(low_coverage_feats),
            "low_coverage_feat_ratio": round(len(low_coverage_feats) / n_feats, 4) if n_feats else 0,
            "low_coverage_feats":     low_coverage_feats,
        }

        # ────────────────────────────────────────
        # 维度2：司机内波动性
        # ────────────────────────────────────────
        cv_list   = []
        icc_list  = []

        for feat_name in all_feats:
            intra = intra_feats.get(feat_name, {})
            cv  = safe_float(intra.get("cv_mean"))
            icc = safe_float(intra.get("icc"))
            if cv  is not None: cv_list.append(cv)
            if icc is not None: icc_list.append(icc)

        cv_arr  = np.array(cv_list)  if cv_list  else np.array([])
        icc_arr = np.array(icc_list) if icc_list else np.array([])

        def arr_stats(arr):
            if len(arr) == 0:
                return {}
            return {
                "min":  round(float(arr.min()), 4),
                "p25":  round(float(np.percentile(arr, 25)), 4),
                "p50":  round(float(np.percentile(arr, 50)), 4),
                "p75":  round(float(np.percentile(arr, 75)), 4),
                "max":  round(float(arr.max()), 4),
                "mean": round(float(arr.mean()), 4),
            }

        intra_result = {
            "cv_stats":            arr_stats(cv_arr),
            "cv_raw":              [round(v, 4) for v in cv_list],
            "cv_gt100_count":      int((cv_arr > 100).sum()) if len(cv_arr) else 0,
            "cv_gt100_ratio":      round(float((cv_arr > 100).mean()), 4) if len(cv_arr) else 0,
            "cv_gt1000_count":     int((cv_arr > 1000).sum()) if len(cv_arr) else 0,
            "cv_gt1000_ratio":     round(float((cv_arr > 1000).mean()), 4) if len(cv_arr) else 0,
            "icc_stats":           arr_stats(icc_arr),   # 参考，非核心
            "icc_raw":             [round(v, 4) for v in icc_list],
        }

        # ────────────────────────────────────────
        # 维度3：司机间差异性
        # ────────────────────────────────────────
        effect_list    = []
        std_ratio_list = []
        sig_count      = 0
        total_inter    = 0

        for feat_name in all_feats:
            inter = inter_feats.get(feat_name, {})
            eff   = safe_float(inter.get("effect_size"))
            sr    = safe_float(inter.get("std_ratio"))
            sig   = inter.get("significant", False)

            total_inter += 1
            if sig:
                sig_count += 1
                g_sig_flags.append(1)
            else:
                g_sig_flags.append(0)

            if eff is not None:
                effect_list.append(eff)
                g_effect_all.append(eff)
            if sr is not None:
                std_ratio_list.append(sr)
                g_std_ratio_all.append(sr)

        eff_arr = np.array(effect_list)    if effect_list    else np.array([])
        sr_arr  = np.array(std_ratio_list) if std_ratio_list else np.array([])

        inter_result = {
            "n_feats_tested":      total_inter,
            "sig_count":           sig_count,
            "sig_ratio":           round(sig_count / total_inter, 4) if total_inter else 0,
            "effect_stats":        arr_stats(eff_arr),
            "effect_raw":          [round(v, 4) for v in effect_list],
            "effect_large_count":  int((eff_arr >= 0.14).sum()) if len(eff_arr) else 0,
            "effect_large_ratio":  round(float((eff_arr >= 0.14).mean()), 4) if len(eff_arr) else 0,
            "effect_medium_count": int(((eff_arr >= 0.06) & (eff_arr < 0.14)).sum()) if len(eff_arr) else 0,
            "effect_small_count":  int((eff_arr < 0.06).sum()) if len(eff_arr) else 0,
            "std_ratio_stats":     arr_stats(sr_arr),
            "std_ratio_raw":       [round(v, 4) for v in std_ratio_list],
            "std_ratio_gt1_ratio": round(float((sr_arr > 1).mean()), 4) if len(sr_arr) else 0,
        }

        quality_data[scene_key] = {
            "coverage": coverage,
            "intra":    intra_result,
            "inter":    inter_result,
        }

        # 全局累积
        g_n_drivers.append(scene_n_drivers)
        g_cv_all.extend(cv_list)
        g_icc_all.extend(icc_list)

    # ── 全局汇总 ──
    g_cv_arr  = np.array(g_cv_all)  if g_cv_all  else np.array([])
    g_eff_arr = np.array(g_effect_all) if g_effect_all else np.array([])

    quality_data["_global"] = {
        "n_scenes":          len(all_scenes),
        "total_feats":       sum(
            quality_data[s]["coverage"]["n_feats"] for s in all_scenes
        ),
        "cv_overall_median": round(float(np.median(g_cv_arr)), 4) if len(g_cv_arr) else None,
        "cv_gt100_ratio":    round(float((g_cv_arr > 100).mean()), 4) if len(g_cv_arr) else None,
        "sig_ratio_overall": round(sum(g_sig_flags) / len(g_sig_flags), 4) if g_sig_flags else None,
        "effect_large_ratio_overall": round(float((g_eff_arr >= 0.14).mean()), 4) if len(g_eff_arr) else None,
    }

    return quality_data


# ══════════════════════════════════════════════
# 可视化
# ══════════════════════════════════════════════

GRADE_COLORS = {
    "S": "#2ecc71",
    "A": "#3498db",
    "B": "#f39c12",
    "C": "#e67e22",
    "D": "#e74c3c",
}

def plot_scene(scene_key: str, scene_data: dict, plot_dir: Path):
    """为单个场景生成一张 2×3 的综合质量图。"""

    coverage = scene_data["coverage"]
    intra    = scene_data["intra"]
    inter    = scene_data["inter"]

    cv_raw     = intra["cv_raw"]
    icc_raw    = intra["icc_raw"]
    effect_raw = inter["effect_raw"]
    sr_raw     = inter["std_ratio_raw"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        f"数据集质量评估 — {scene_key}\n"
        f"（有效司机数={coverage['scene_n_drivers']}，特征数={coverage['n_feats']}）",
        fontsize=14, fontweight="bold", y=1.01
    )

    # ── 图1：n_drivers_valid 分布（各特征的有效司机数） ──
    ax = axes[0, 0]
    nd = coverage["n_drivers_per_feat"]
    if nd:
        ax.hist(nd, bins=20, color="#3498db", edgecolor="white", linewidth=0.5)
        ax.axvline(np.median(nd), color="red", linestyle="--", linewidth=1.5,
                   label=f"中位数={np.median(nd):.0f}")
        ax.axvline(coverage["scene_n_drivers"] * 0.8, color="orange",
                   linestyle=":", linewidth=1.5, label="低覆盖阈值(×0.8)")
        ax.legend(fontsize=8)
    ax.set_title("① 覆盖度：各特征有效司机数分布", fontsize=10)
    ax.set_xlabel("n_drivers_valid")
    ax.set_ylabel("特征数量")

    # ── 图2：CV 分布直方图（主角） ──
    ax = axes[0, 1]
    cv_clip = [min(v, 300) for v in cv_raw]   # 截断到300%方便显示
    if cv_clip:
        ax.hist(cv_clip, bins=30, color="#2ecc71", edgecolor="white", linewidth=0.5)
        p50 = np.median(cv_clip)
        ax.axvline(p50,  color="red",    linestyle="--", linewidth=1.5, label=f"中位数={p50:.1f}%")
        ax.axvline(50,   color="#27ae60", linestyle=":",  linewidth=1.2, label="S级阈值(50%)")
        ax.axvline(80,   color="#f39c12", linestyle=":",  linewidth=1.2, label="A级阈值(80%)")
        ax.axvline(120,  color="#e74c3c", linestyle=":",  linewidth=1.2, label="B级阈值(120%)")
        ax.legend(fontsize=7)
    ax.set_title("② 司机内波动性：CV 分布（截断至300%）", fontsize=10)
    ax.set_xlabel("CV mean (%)")
    ax.set_ylabel("特征数量")

    # ── 图3：CV 累积分布（CDF） ──
    ax = axes[0, 2]
    if cv_raw:
        sorted_cv = np.sort(cv_raw)
        cdf = np.arange(1, len(sorted_cv) + 1) / len(sorted_cv)
        ax.plot(sorted_cv, cdf, color="#2ecc71", linewidth=2)
        for thresh, color, label in [
            (50,  "#27ae60", "50%"),
            (80,  "#f39c12", "80%"),
            (120, "#e74c3c", "120%"),
        ]:
            ax.axvline(thresh, color=color, linestyle=":", linewidth=1.2, label=label)
        ax.set_xlim(0, min(max(cv_raw) * 1.05, 500))
        ax.legend(fontsize=8, title="CV阈值")
    ax.set_title("③ 司机内波动性：CV 累积分布(CDF)", fontsize=10)
    ax.set_xlabel("CV mean (%)")
    ax.set_ylabel("累积比例")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # ── 图4：效应量分布直方图 ──
    ax = axes[1, 0]
    if effect_raw:
        ax.hist(effect_raw, bins=25, color="#9b59b6", edgecolor="white", linewidth=0.5)
        ax.axvline(0.06, color="#f39c12", linestyle=":", linewidth=1.5, label="中效应(0.06)")
        ax.axvline(0.14, color="#e74c3c", linestyle=":", linewidth=1.5, label="大效应(0.14)")
        ax.axvline(np.median(effect_raw), color="red", linestyle="--",
                   linewidth=1.5, label=f"中位数={np.median(effect_raw):.4f}")
        ax.legend(fontsize=8)
    ax.set_title("④ 司机间差异性：效应量分布", fontsize=10)
    ax.set_xlabel("Effect Size (η² / ε²)")
    ax.set_ylabel("特征数量")

    # ── 图5：效应量等级饼图 ──
    ax = axes[1, 1]
    large  = inter["effect_large_count"]
    medium = inter["effect_medium_count"]
    small  = inter["effect_small_count"]
    insig  = inter["n_feats_tested"] - inter["sig_count"]
    labels = ["大效应(≥0.14)", "中效应(0.06~0.14)", "小效应(<0.06)", "不显著"]
    sizes  = [large, medium, small, insig]
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]
    # 过滤掉0值
    filtered = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0]
    if filtered:
        fl, fs, fc = zip(*filtered)
        wedges, texts, autotexts = ax.pie(
            fs, labels=fl, colors=fc,
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 8}
        )
    ax.set_title("⑤ 司机间差异性：效应量等级占比", fontsize=10)

    # ── 图6：std_ratio 分布 ──
    ax = axes[1, 2]
    if sr_raw:
        sr_clip = [min(v, 10) for v in sr_raw]
        ax.hist(sr_clip, bins=25, color="#e67e22", edgecolor="white", linewidth=0.5)
        ax.axvline(1.0, color="red", linestyle="--", linewidth=1.5,
                   label=f"std_ratio=1（组间=组内）")
        ax.axvline(np.median(sr_clip), color="#3498db", linestyle="--",
                   linewidth=1.5, label=f"中位数={np.median(sr_clip):.2f}")
        gt1 = inter["std_ratio_gt1_ratio"]
        ax.text(0.97, 0.95, f">1 占比: {gt1*100:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color="red",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        ax.legend(fontsize=8)
    ax.set_title("⑥ 司机间差异性：std_ratio 分布（截断至10）", fontsize=10)
    ax.set_xlabel("std_ratio（组间σ / 组内σ）")
    ax.set_ylabel("特征数量")

    plt.tight_layout()
    save_path = plot_dir / f"{scene_key}_quality.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] 已保存：{save_path.name}")


def plot_global_summary(quality_data: dict, plot_dir: Path):
    """跨场景对比总览图。"""
    scenes = [k for k in quality_data if not k.startswith("_")]

    n_drivers   = [quality_data[s]["coverage"]["scene_n_drivers"]      for s in scenes]
    cv_medians  = [quality_data[s]["intra"]["cv_stats"].get("p50", 0)  for s in scenes]
    sig_ratios  = [quality_data[s]["inter"]["sig_ratio"] * 100         for s in scenes]
    eff_ratios  = [quality_data[s]["inter"]["effect_large_ratio"] * 100 for s in scenes]
    sr_gt1      = [quality_data[s]["inter"]["std_ratio_gt1_ratio"] * 100 for s in scenes]

    short_labels = [s.replace("scene", "S").replace("_", "\n") for s in scenes]

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    fig.suptitle("跨场景数据集质量对比总览", fontsize=14, fontweight="bold")

    configs = [
        (axes[0], n_drivers,  "有效司机数",          "#3498db", None),
        (axes[1], cv_medians, "CV中位数 (%)",         "#2ecc71", None),
        (axes[2], sig_ratios, "显著特征比例 (%)",     "#9b59b6", None),
        (axes[3], eff_ratios, "大效应特征比例 (%)",   "#e74c3c", None),
        (axes[4], sr_gt1,     "std_ratio>1 比例 (%)", "#e67e22", None),
    ]

    for ax, values, title, color, _ in configs:
        bars = ax.bar(short_labels, values, color=color, edgecolor="white",
                      linewidth=0.8, width=0.6)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.01,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(values) * 1.2 if values else 1)
        ax.tick_params(axis="x", labelsize=7)

    plt.tight_layout()
    save_path = plot_dir / "_global_summary.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] 全局对比图已保存：{save_path.name}")


# ══════════════════════════════════════════════
# 文字报告
# ══════════════════════════════════════════════

def generate_text_report(quality_data: dict, output_dir: Path):
    lines = []
    sep = "=" * 100

    lines += [sep, "驾驶行为数据集质量评估报告", sep, ""]

    # 全局摘要
    g = quality_data["_global"]
    lines += [
        "【全局摘要】",
        f"  场景数量          : {g['n_scenes']}",
        f"  总特征数          : {g['total_feats']}",
        f"  CV 总体中位数     : {g['cv_overall_median']}%",
        f"  CV > 100% 特征比  : {g['cv_gt100_ratio']*100:.1f}%",
        f"  显著特征比例      : {g['sig_ratio_overall']*100:.1f}%",
        f"  大效应特征比例    : {g['effect_large_ratio_overall']*100:.1f}%",
        "",
    ]

    scenes = [k for k in quality_data if not k.startswith("_")]

    for scene_key in scenes:
        sd = quality_data[scene_key]
        cov   = sd["coverage"]
        intra = sd["intra"]
        inter = sd["inter"]

        lines += [
            "─" * 100,
            f"场景：{scene_key}",
            "─" * 100,
        ]

        # 覆盖度
        lines += [
            "  [维度1] 覆盖度",
            f"    有效司机数（场景最大值）: {cov['scene_n_drivers']}",
            f"    特征总数               : {cov['n_feats']}",
            f"    低覆盖特征数/比例      : {cov['low_coverage_feat_count']} / {cov['low_coverage_feat_ratio']*100:.1f}%",
        ]
        if cov["low_coverage_feats"]:
            lines.append(f"    低覆盖特征列表         : {', '.join(cov['low_coverage_feats'][:10])}"
                         + ("..." if len(cov["low_coverage_feats"]) > 10 else ""))
        lines.append("")

        # 司机内波动性
        cs = intra["cv_stats"]
        lines += [
            "  [维度2] 司机内波动性（CV）",
            f"    {percentile_str(intra['cv_raw'], 'CV分布:')}",
            f"    CV > 100% 特征: {intra['cv_gt100_count']} 个 ({intra['cv_gt100_ratio']*100:.1f}%)",
            f"    CV > 1000% 特征: {intra['cv_gt1000_count']} 个 ({intra['cv_gt1000_ratio']*100:.1f}%)",
        ]
        if intra["icc_stats"]:
            ic = intra["icc_stats"]
            lines.append(
                f"    ICC（参考）: mean={ic.get('mean','N/A')}  "
                f"p50={ic.get('p50','N/A')}  "
                f"min={ic.get('min','N/A')}  max={ic.get('max','N/A')}"
            )
        lines.append("")

        # 司机间差异性
        lines += [
            "  [维度3] 司机间差异性",
            f"    显著特征数/比例        : {inter['sig_count']} / {inter['sig_ratio']*100:.1f}%",
            f"    大效应(≥0.14) 特征     : {inter['effect_large_count']} 个 ({inter['effect_large_ratio']*100:.1f}%)",
            f"    中效应(0.06~0.14) 特征 : {inter['effect_medium_count']} 个",
            f"    小效应(<0.06) 特征     : {inter['effect_small_count']} 个",
            f"    {percentile_str(inter['effect_raw'], '效应量分布:')}",
            f"    std_ratio > 1 比例     : {inter['std_ratio_gt1_ratio']*100:.1f}%",
            f"    {percentile_str(inter['std_ratio_raw'], 'std_ratio分布:')}",
            "",
        ]

    report_path = output_dir / "dataset_quality_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[report] 文字报告已保存：{report_path}")


# ══════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════

if __name__ == "__main__":

    OUTPUT_DIR = Path(__file__).parent.parent / "output"
    PLOT_DIR   = OUTPUT_DIR / "dataset_quality_plots"
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: 读取
    print(">>> Step 1: 读取 JSON 数据")
    with open(OUTPUT_DIR / "intra_summary.json", "r", encoding="utf-8") as f:
        intra_summary = json.load(f)
    with open(OUTPUT_DIR / "inter_summary.json", "r", encoding="utf-8") as f:
        inter_summary = json.load(f)
    print("  完成")

    # Step 2: 计算
    print("\n>>> Step 2: 计算质量指标")
    quality_data = compute_quality(intra_summary, inter_summary)
    print("  完成")

    # Step 3: 保存 JSON
    print("\n>>> Step 3: 保存 dataset_quality.json")
    with open(OUTPUT_DIR / "dataset_quality.json", "w", encoding="utf-8") as f:
        # 去掉 raw 数组再保存（太大），保留 stats
        save_data = {}
        for k, v in quality_data.items():
            if k == "_global":
                save_data[k] = v
                continue
            save_data[k] = {
                "coverage": {kk: vv for kk, vv in v["coverage"].items() if kk != "n_drivers_per_feat"},
                "intra":    {kk: vv for kk, vv in v["intra"].items()    if not kk.endswith("_raw")},
                "inter":    {kk: vv for kk, vv in v["inter"].items()    if not kk.endswith("_raw")},
            }
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print("  完成")

    # Step 4: 文字报告
    print("\n>>> Step 4: 生成文字报告")
    generate_text_report(quality_data, OUTPUT_DIR)

    # Step 5: 可视化
    print("\n>>> Step 5: 生成可视化图表")
    scenes = [k for k in quality_data if not k.startswith("_")]
    for scene_key in scenes:
        plot_scene(scene_key, quality_data[scene_key], PLOT_DIR)
    plot_global_summary(quality_data, PLOT_DIR)

    print(f"\n✅ 全部完成，图表保存在：{PLOT_DIR}")
