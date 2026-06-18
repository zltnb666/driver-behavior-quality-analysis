"""
intra_driver.py
司机内部稳定性分析模块。

对每个（司机 × 场景 × 特征）组合，计算：
  - n          : 有效事件数
  - mean       : 均值
  - std        : 标准差
  - cv_pct     : 变异系数（%），衡量相对波动
  - skewness   : 偏度（描述分布形状）
  - kurtosis   : 峰度（描述分布形状）
  - is_normal  : Shapiro-Wilk 正态性检验结果（True/False）
  - sw_pvalue  : Shapiro-Wilk p 值

汇总输出：
  - 每个（场景 × 特征）的全局 Intra 稳定性均值 cv_mean
  - 每个（场景 × 特征）的 ICC（组内相关系数）

输出文件：
  output/intra_driver_stats.json     ← 每个司机每个特征的详细统计
  output/intra_summary.json          ← 每个场景每个特征的汇总统计（含ICC）
"""

import json
import math
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.stats import shapiro, skew, kurtosis as scipy_kurtosis

import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import load_all_drivers, group_by_driver_scene, get_all_feature_names

# ─────────────────────────────────────────────
# 常量配置
# ─────────────────────────────────────────────
MIN_EVENTS_PER_DRIVER = 3
NORMALITY_ALPHA       = 0.05
OUTPUT_DIR            = Path(__file__).parent.parent / "output"


# ─────────────────────────────────────────────
# 自定义 JSON 编码器（处理 numpy 类型）
# ─────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    """
    解决 numpy 数据类型无法被标准 json 序列化的问题：
      numpy.bool_    → Python bool
      numpy.integer  → Python int
      numpy.floating → Python float
      numpy.ndarray  → Python list
      float nan/inf  → None
    """
    def iterencode(self, obj, _one_shot=False):
        return super().iterencode(self._clean(obj), _one_shot)

    def _clean(self, obj):
        if isinstance(obj, dict):
            return {k: self._clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._clean(v) for v in obj]
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def _safe_cv(mean: float, std: float) -> float | None:
    """
    计算变异系数 cv_pct = std / |mean| * 100
    若 mean ≈ 0（绝对值 < 1e-6），返回 None（cv 无意义）
    """
    if abs(mean) < 1e-6:
        return None
    return (std / abs(mean)) * 100.0


def _shapiro_test(values: list[float]) -> tuple[bool, float]:
    """
    Shapiro-Wilk 正态性检验。
    n < 3 时无法检验，直接返回 (False, nan)。
    n > 5000 时截断到 5000。
    返回：(is_normal: bool, p_value: float)
    """
    n = len(values)
    if n < 3:
        return False, float("nan")
    if n > 5000:
        values = values[:5000]
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p = shapiro(values)
        return (p > NORMALITY_ALPHA), float(p)
    except Exception:
        return False, float("nan")


def _compute_icc(groups: list[list[float]]) -> float | None:
    """
    计算 ICC(1,1)（单向随机效应模型，绝对一致性）。

    ICC = (MS_between - MS_within) / (MS_between + (k-1) * MS_within)

    其中：
      MS_between = 组间均方（司机间）
      MS_within  = 组内均方（司机内部事件间）
      # k = 调和平均组大小，用于处理各司机行程数不等的情况
    """
    groups = [g for g in groups if len(g) >= MIN_EVENTS_PER_DRIVER]
    if len(groups) < 2:
        return None

    n_groups    = len(groups)
    group_sizes = [len(g) for g in groups]
    n_total     = sum(group_sizes)

    group_means = [np.mean(g) for g in groups]
    grand_mean  = np.mean([v for g in groups for v in g])

    ss_between = sum(
        n_i * (mu_i - grand_mean) ** 2
        for n_i, mu_i in zip(group_sizes, group_means)
    )
    ss_within = sum(
        sum((v - mu_i) ** 2 for v in g)
        for g, mu_i in zip(groups, group_means)
    )

    df_between = n_groups - 1
    df_within  = n_total - n_groups

    if df_between <= 0 or df_within <= 0:
        return None

    ms_between = ss_between / df_between
    ms_within  = ss_within  / df_within

    # 调和平均数 k（处理不等组大小）
    k = (n_total - sum(n_i ** 2 / n_total for n_i in group_sizes)) / df_between

    denominator = ms_between + (k - 1) * ms_within
    if denominator < 1e-12:
        return None

    icc = (ms_between - ms_within) / denominator
    return float(np.clip(icc, -1.0, 1.0))


def _icc_level(icc: float | None) -> str:
    """
    ICC 等级判断（Koo & Mae, 2016 标准）：
      >= 0.90 → excellent
      >= 0.75 → good
      >= 0.50 → moderate
      <  0.50 → poor
    """
    if icc is None:
        return "insufficient_data"
    if icc >= 0.90:
        return "excellent"
    if icc >= 0.75:
        return "good"
    if icc >= 0.50:
        return "moderate"
    return "poor"


# ─────────────────────────────────────────────
# 核心计算函数
# ─────────────────────────────────────────────

def compute_intra_stats(grouped: dict, feature_names: dict) -> tuple[dict, dict]:
    """
    计算所有司机的 Intra 稳定性统计量。

    返回：
        driver_stats  : 每个司机每个特征的详细统计
        summary_stats : 每个场景每个特征的汇总统计（含 ICC）
    """
    import warnings

    driver_stats  = defaultdict(lambda: defaultdict(dict))
    summary_stats = defaultdict(dict)

    for scene_key in sorted(feature_names.keys()):
        feats = feature_names[scene_key]
        all_features = (
            [("general",        f) for f in feats["general"]] +
            [("scene_specific", f) for f in feats["scene_specific"]]
        )

        for feat_type, feat_name in all_features:

            groups_for_icc     = []
            all_cv_values      = []
            normal_count       = 0
            valid_driver_count = 0

            drivers_in_scene = sorted(set(
                driver_id for (driver_id, sk) in grouped.keys()
                if sk == scene_key
            ))

            for driver_id in drivers_in_scene:
                events = grouped.get((driver_id, scene_key), [])

                # 提取该特征的所有有效值
                values = []
                for event in events:
                    feat_dict = event["features"].get(feat_type, {})
                    v = feat_dict.get(feat_name)
                    if v is not None and not math.isnan(float(v)) and not math.isinf(float(v)):
                        values.append(float(v))

                # 样本量不足，跳过
                if len(values) < MIN_EVENTS_PER_DRIVER:
                    driver_stats[scene_key][feat_name][driver_id] = {
                        "n":       len(values),
                        "skipped": True,
                        "reason":  f"事件数 {len(values)} < {MIN_EVENTS_PER_DRIVER}",
                    }
                    continue

                valid_driver_count += 1
                n   = len(values)
                arr = np.array(values)

                mean_val = float(np.mean(arr))
                std_val  = float(np.std(arr, ddof=1)) if n > 1 else 0.0
                cv       = _safe_cv(mean_val, std_val)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    skew_val = float(skew(arr))                        if n >= 3 else float("nan")
                    kurt_val = float(scipy_kurtosis(arr, fisher=True)) if n >= 4 else float("nan")

                is_normal, sw_p = _shapiro_test(values)

                driver_stats[scene_key][feat_name][driver_id] = {
                    "n":         n,
                    "mean":      round(mean_val, 6),
                    "std":       round(std_val,  6),
                    "cv_pct":    round(cv, 4) if cv is not None else None,
                    "cv_valid":  cv is not None,
                    "skewness":  round(skew_val, 4) if not math.isnan(skew_val) else None,
                    "kurtosis":  round(kurt_val, 4) if not math.isnan(kurt_val) else None,
                    "is_normal": bool(is_normal),
                    "sw_pvalue": round(sw_p, 6) if not math.isnan(sw_p) else None,
                    "skipped":   False,
                }

                if cv is not None:
                    all_cv_values.append(cv)
                if is_normal:
                    normal_count += 1
                groups_for_icc.append(values)

            # ── 汇总该（场景 × 特征）──
            if valid_driver_count == 0:
                summary_stats[scene_key][feat_name] = {
                    "feat_type":       feat_type,
                    "n_drivers_valid": 0,
                    "cv_mean":         None,
                    "cv_std":          None,
                    "cv_median":       None,
                    "normal_ratio":    None,
                    "icc":             None,
                    "icc_level":       "insufficient_data",
                }
                continue

            cv_arr  = np.array(all_cv_values) if all_cv_values else None
            icc_val = _compute_icc(groups_for_icc)

            summary_stats[scene_key][feat_name] = {
                "feat_type":       feat_type,
                "n_drivers_valid": valid_driver_count,
                "cv_mean":         round(float(np.mean(cv_arr)),   4) if cv_arr is not None else None,
                "cv_std":          round(float(np.std(cv_arr)),    4) if cv_arr is not None else None,
                "cv_median":       round(float(np.median(cv_arr)), 4) if cv_arr is not None else None,
                "normal_ratio":    round(normal_count / valid_driver_count, 4),
                "icc":             round(icc_val, 4) if icc_val is not None else None,
                "icc_level":       _icc_level(icc_val),
            }

        print(f"  [intra] {scene_key} 完成，共 {len(all_features)} 个特征")

    return dict(driver_stats), dict(summary_stats)


# ─────────────────────────────────────────────
# 输出函数
# ─────────────────────────────────────────────

def save_results(driver_stats: dict, summary_stats: dict, output_dir: Path):
    """将计算结果保存为 JSON 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    detail_path = output_dir / "intra_driver_stats.json"
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(driver_stats, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f"[intra] 详细统计已保存：{detail_path}")

    summary_path = output_dir / "intra_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f"[intra] 汇总统计已保存：{summary_path}")


def print_summary_table(summary_stats: dict):
    """终端打印汇总表，按 ICC 等级和 cv_mean 排序。"""
    print("\n" + "=" * 105)
    print(f"{'场景':<30} {'特征':<40} {'类型':<15} {'cv均值%':>8} {'ICC':>6} {'ICC等级':<15} {'正态比例':>8}")
    print("=" * 105)

    icc_order = {"excellent": 0, "good": 1, "moderate": 2, "poor": 3, "insufficient_data": 4}

    for scene_key in sorted(summary_stats.keys()):
        feats = summary_stats[scene_key]
        sorted_feats = sorted(
            feats.items(),
            key=lambda x: (
                icc_order.get(x[1].get("icc_level", "insufficient_data"), 4),
                x[1].get("cv_mean") or 9999,
            )
        )
        for feat_name, stat in sorted_feats:
            cv_str     = f"{stat['cv_mean']:.2f}"      if stat["cv_mean"]      is not None else "   N/A"
            icc_str    = f"{stat['icc']:.3f}"          if stat["icc"]          is not None else "   N/A"
            normal_str = f"{stat['normal_ratio']:.2f}" if stat["normal_ratio"] is not None else "   N/A"
            print(
                f"{scene_key:<30} {feat_name:<40} {stat['feat_type']:<15} "
                f"{cv_str:>8} {icc_str:>6} {stat['icc_level']:<15} {normal_str:>8}"
            )
        print("-" * 105)


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────

if __name__ == "__main__":

    DATA_ROOT  = r"D:\Dongfeng2test\ZLT-Result"
    OUTPUT_DIR = Path(__file__).parent.parent / "output"

    # Step 1: 加载数据
    print(">>> Step 1: 加载数据")
    records       = load_all_drivers(DATA_ROOT)
    grouped       = group_by_driver_scene(records)
    feature_names = get_all_feature_names(records)

    # Step 2: 计算 Intra 统计
    print("\n>>> Step 2: 计算 Intra 稳定性统计")
    driver_stats, summary_stats = compute_intra_stats(grouped, feature_names)

    # Step 3: 保存结果
    print("\n>>> Step 3: 保存结果")
    save_results(driver_stats, summary_stats, OUTPUT_DIR)

    # Step 4: 打印汇总表
    print("\n>>> Step 4: 汇总表（按 ICC 等级排序）")
    print_summary_table(summary_stats)

    # Step 5: ICC 等级分布统计
    print("\n>>> Step 5: ICC 等级分布统计")
    level_count = defaultdict(int)
    for scene_key, feats in summary_stats.items():
        for feat_name, stat in feats.items():
            level_count[stat["icc_level"]] += 1
    total = sum(level_count.values())
    for level in ["excellent", "good", "moderate", "poor", "insufficient_data"]:
        cnt = level_count[level]
        print(f"  {level:<20}: {cnt:>4} 个特征  ({cnt / total * 100:.1f}%)")
