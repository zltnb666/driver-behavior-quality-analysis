"""
inter_driver.py
司机间差异性分析模块。

核心逻辑：
  1. 对每个（场景 × 特征），收集每位司机的特征均值（每司机一个数据点）
  2. 用司机均值分布的 skewness + kurtosis 判断正态性
     - |skewness| < 1.0 且 |kurtosis| < 3.0 → 近似正态 → ANOVA + η²
     - 否则 → 非正态 → Kruskal-Wallis + ε²
  3. 计算 std_ratio = 司机内平均std / 司机间std，辅助判断特征受路况影响程度

输出字段（每个场景 × 特征）：
  - feat_type        : "general" / "scene_specific"
  - n_drivers        : 参与计算的有效司机数
  - driver_means     : 每位司机的特征均值（dict）
  - normality        : 正态性判断结果及依据
  - test_method      : "anova" / "kruskal"
  - stat             : 检验统计量（F 值 或 H 值）
  - p_value          : 显著性 p 值
  - effect_size      : η²（anova）或 ε²（kruskal）
  - effect_level     : "large" / "medium" / "small"
  - std_ratio        : 司机内平均std / 司机间std
  - significant      : p < 0.05

输出文件：
  output/inter_driver_results.json   ← 每个场景每个特征的完整结果
  output/inter_summary.json          ← 精简汇总，供后续筛选模块使用
"""

import json
import math
import warnings
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.stats import f_oneway, kruskal, skew, kurtosis as scipy_kurtosis

import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import load_all_drivers, group_by_driver_scene, get_all_feature_names

# ─────────────────────────────────────────────
# 常量配置
# ─────────────────────────────────────────────

MIN_EVENTS_PER_DRIVER = 3    # 司机至少需要这么多事件才参与计算
MIN_DRIVERS_FOR_TEST  = 5    # 至少需要这么多司机才能做组间检验
P_THRESHOLD           = 0.05 # 显著性阈值

# 正态性判断阈值（基于司机均值分布的 skewness / kurtosis）
SKEWNESS_THRESHOLD = 1.0     # |skewness| < 1.0 → 可接受
KURTOSIS_THRESHOLD = 3.0     # |kurtosis| < 3.0 → 可接受（Fisher定义，正态=0）

# η² / ε² 效应量分级（Cohen 1988 标准）
EFFECT_LARGE  = 0.14
EFFECT_MEDIUM = 0.06


# ─────────────────────────────────────────────
# 自定义 JSON 编码器（与 intra 保持一致）
# ─────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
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

def _check_normality_by_moments(values: list[float]) -> dict:
    """
    用 skewness + kurtosis 判断一组数据（司机均值列表）是否近似正态。

    判断规则：
      |skewness| < SKEWNESS_THRESHOLD  且
      |kurtosis| < KURTOSIS_THRESHOLD（Fisher定义，正态分布=0）
      → is_normal = True → 走 ANOVA

    返回：
    {
        "is_normal"  : bool,
        "skewness"   : float,
        "kurtosis"   : float,   # Fisher定义
        "reason"     : str      # 判断依据说明
    }
    """
    arr = np.array(values)
    n = len(arr)

    if n < 4:
        return {
            "is_normal": False,
            "skewness":  None,
            "kurtosis":  None,
            "reason":    f"样本量不足（n={n} < 4），无法判断正态性，默认非参数",
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        skew_val = float(skew(arr))
        kurt_val = float(scipy_kurtosis(arr, fisher=True))  # Fisher定义：正态=0

    skew_ok = abs(skew_val) < SKEWNESS_THRESHOLD
    kurt_ok = abs(kurt_val) < KURTOSIS_THRESHOLD
    is_normal = skew_ok and kurt_ok

    reasons = []
    if not skew_ok:
        reasons.append(f"|skewness|={abs(skew_val):.3f} ≥ {SKEWNESS_THRESHOLD}（偏态过大）")
    if not kurt_ok:
        reasons.append(f"|kurtosis|={abs(kurt_val):.3f} ≥ {KURTOSIS_THRESHOLD}（峰态过大）")
    reason = "满足正态性条件" if is_normal else "；".join(reasons)

    return {
        "is_normal": is_normal,
        "skewness":  round(skew_val, 4),
        "kurtosis":  round(kurt_val, 4),
        "reason":    reason,
    }


def _compute_eta_squared(groups: list[list[float]]) -> tuple[float, float, float]:
    """
    单因素 ANOVA + η² 效应量。

    η² = SS_between / SS_total

    返回：(F_stat, p_value, eta_squared)
    """
    # scipy f_oneway 要求每组至少2个值
    valid_groups = [g for g in groups if len(g) >= 2]
    if len(valid_groups) < 2:
        return float("nan"), float("nan"), float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_stat, p_val = f_oneway(*valid_groups)

    if math.isnan(f_stat) or math.isnan(p_val):
        return float("nan"), float("nan"), float("nan")

    # 计算 η²
    all_values = [v for g in valid_groups for v in g]
    grand_mean = np.mean(all_values)
    group_means = [np.mean(g) for g in valid_groups]
    group_sizes = [len(g) for g in valid_groups]

    ss_between = sum(
        n_i * (mu_i - grand_mean) ** 2
        for n_i, mu_i in zip(group_sizes, group_means)
    )
    ss_total = sum((v - grand_mean) ** 2 for v in all_values)

    eta2 = ss_between / ss_total if ss_total > 1e-12 else float("nan")

    return float(f_stat), float(p_val), float(eta2)


def _compute_epsilon_squared(groups: list[list[float]]) -> tuple[float, float, float]:
    """
    Kruskal-Wallis 检验 + ε² 效应量。

    ε² = (H - k + 1) / (N - k)

    其中：
      H = KW 统计量
      k = 组数（司机数）
      N = 总样本量

    返回：(H_stat, p_value, epsilon_squared)
    """
    valid_groups = [g for g in groups if len(g) >= 1]
    if len(valid_groups) < 2:
        return float("nan"), float("nan"), float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            h_stat, p_val = kruskal(*valid_groups)
        except ValueError:
            return float("nan"), float("nan"), float("nan")

    if math.isnan(h_stat) or math.isnan(p_val):
        return float("nan"), float("nan"), float("nan")

    k = len(valid_groups)
    n_total = sum(len(g) for g in valid_groups)

    denominator = n_total - k
    if denominator <= 0:
        return float(h_stat), float(p_val), float("nan")

    eps2 = (h_stat - k + 1) / denominator
    # ε² 理论范围 [0, 1]，clip 防止数值异常
    eps2 = float(np.clip(eps2, 0.0, 1.0))

    return float(h_stat), float(p_val), eps2


def _effect_level(effect_size: float) -> str:
    """
    效应量分级（Cohen 1988）：
      >= 0.14 → large
      >= 0.06 → medium
      <  0.06 → small
    """
    if math.isnan(effect_size):
        return "unknown"
    if effect_size >= EFFECT_LARGE:
        return "large"
    if effect_size >= EFFECT_MEDIUM:
        return "medium"
    return "small"


def _compute_std_ratio(
    driver_means: dict[str, float],
    intra_stats: dict,
    scene_key: str,
    feat_name: str,
) -> float | None:
    """
    计算 std_ratio = 司机内平均std / 司机间std

    - 司机内平均std：从 intra_driver_stats 中读取每个司机的 std，取均值
    - 司机间std：所有司机均值的标准差

    std_ratio < 1 → 司机间差异 > 自身波动 → 特征有区分价值
    std_ratio > 1 → 自身波动 > 司机间差异 → 特征受路况影响大
    """
    means = list(driver_means.values())
    if len(means) < 2:
        return None

    # 司机间 std（所有司机均值的标准差）
    inter_std = float(np.std(means, ddof=1))
    if inter_std < 1e-12:
        return None

    # 司机内平均 std（从 intra_stats 读取）
    scene_feat_stats = intra_stats.get(scene_key, {}).get(feat_name, {})
    intra_stds = []
    for driver_id, stat in scene_feat_stats.items():
        if isinstance(stat, dict) and not stat.get("skipped", True):
            std_val = stat.get("std")
            if std_val is not None and not math.isnan(std_val):
                intra_stds.append(std_val)

    if not intra_stds:
        return None

    intra_avg_std = float(np.mean(intra_stds))
    return round(intra_avg_std / inter_std, 4)


# ─────────────────────────────────────────────
# 核心计算函数
# ─────────────────────────────────────────────

def compute_inter_stats(
    grouped: dict,
    feature_names: dict,
    intra_stats: dict,
) -> tuple[dict, dict]:
    """
    计算所有场景的 Inter 司机间差异统计。

    参数：
        grouped       : group_by_driver_scene 的输出
        feature_names : get_all_feature_names 的输出
        intra_stats   : intra_driver_stats.json 的内容（用于计算 std_ratio）

    返回：
        full_results  : 每个（场景 × 特征）的完整结果（含 driver_means）
        inter_summary : 精简汇总（供筛选模块使用）
    """
    full_results  = defaultdict(dict)
    inter_summary = defaultdict(dict)

    for scene_key in sorted(feature_names.keys()):
        feats = feature_names[scene_key]
        all_features = (
            [("general",        f) for f in feats["general"]] +
            [("scene_specific", f) for f in feats["scene_specific"]]
        )

        drivers_in_scene = sorted(set(
            driver_id for (driver_id, sk) in grouped.keys()
            if sk == scene_key
        ))

        for feat_type, feat_name in all_features:

            # ── Step 1：收集每位司机的特征均值 ──
            driver_means  = {}   # driver_id → mean
            driver_groups = {}   # driver_id → [所有事件的特征值]（用于 ANOVA/KW）

            for driver_id in drivers_in_scene:
                events = grouped.get((driver_id, scene_key), [])

                values = []
                for event in events:
                    feat_dict = event["features"].get(feat_type, {})
                    v = feat_dict.get(feat_name)
                    if v is not None:
                        try:
                            fv = float(v)
                            if not math.isnan(fv) and not math.isinf(fv):
                                values.append(fv)
                        except (TypeError, ValueError):
                            continue

                if len(values) >= MIN_EVENTS_PER_DRIVER:
                    driver_means[driver_id]  = float(np.mean(values))
                    driver_groups[driver_id] = values

            n_drivers = len(driver_means)

            # ── Step 2：司机数不足，跳过 ──
            if n_drivers < MIN_DRIVERS_FOR_TEST:
                result = {
                    "feat_type":    feat_type,
                    "n_drivers":    n_drivers,
                    "skipped":      True,
                    "reason":       f"有效司机数 {n_drivers} < {MIN_DRIVERS_FOR_TEST}",
                }
                full_results[scene_key][feat_name]  = result
                inter_summary[scene_key][feat_name] = {
                    "feat_type":    feat_type,
                    "n_drivers":    n_drivers,
                    "test_method":  None,
                    "effect_size":  None,
                    "effect_level": "insufficient_data",
                    "p_value":      None,
                    "significant":  False,
                    "std_ratio":    None,
                }
                continue

            means_list = list(driver_means.values())
            groups_list = list(driver_groups.values())

            # ── Step 3：正态性判断（基于司机均值分布）──
            normality = _check_normality_by_moments(means_list)

            # ── Step 4：选择检验方法 ──
            if normality["is_normal"]:
                # 参数检验：ANOVA + η²
                stat, p_val, effect_size = _compute_eta_squared(groups_list)
                test_method  = "anova"
                effect_label = "eta_squared"
            else:
                # 非参数检验：Kruskal-Wallis + ε²
                stat, p_val, effect_size = _compute_epsilon_squared(groups_list)
                test_method  = "kruskal"
                effect_label = "epsilon_squared"

            # ── Step 5：效应量分级 ──
            e_level = _effect_level(effect_size) if not math.isnan(effect_size) else "unknown"

            # ── Step 6：std_ratio ──
            std_ratio = _compute_std_ratio(driver_means, intra_stats, scene_key, feat_name)

            # ── Step 7：显著性判断 ──
            significant = (
                not math.isnan(p_val) and p_val < P_THRESHOLD
            )

            # ── 组装完整结果 ──
            full_results[scene_key][feat_name] = {
                "feat_type":    feat_type,
                "n_drivers":    n_drivers,
                "skipped":      False,
                "driver_means": {k: round(v, 6) for k, v in driver_means.items()},
                "normality": {
                    "is_normal": normality["is_normal"],
                    "skewness":  normality["skewness"],
                    "kurtosis":  normality["kurtosis"],
                    "reason":    normality["reason"],
                },
                "test_method":  test_method,
                "stat":         round(stat,        4) if not math.isnan(stat)        else None,
                "p_value":      round(p_val,        6) if not math.isnan(p_val)       else None,
                effect_label:   round(effect_size,  4) if not math.isnan(effect_size) else None,
                "effect_size":  round(effect_size,  4) if not math.isnan(effect_size) else None,
                "effect_level": e_level,
                "std_ratio":    std_ratio,
                "significant":  significant,
            }

            # ── 精简汇总 ──
            inter_summary[scene_key][feat_name] = {
                "feat_type":    feat_type,
                "n_drivers":    n_drivers,
                "test_method":  test_method,
                "effect_size":  round(effect_size,  4) if not math.isnan(effect_size) else None,
                "effect_level": e_level,
                "p_value":      round(p_val,        6) if not math.isnan(p_val)       else None,
                "significant":  significant,
                "std_ratio":    std_ratio,
            }

        print(f"  [inter] {scene_key} 完成，共 {len(all_features)} 个特征")

    return dict(full_results), dict(inter_summary)


# ─────────────────────────────────────────────
# 输出函数
# ─────────────────────────────────────────────

def save_results(full_results: dict, inter_summary: dict, output_dir: Path):
    """将计算结果保存为 JSON 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    full_path = output_dir / "inter_driver_results.json"
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f"[inter] 完整结果已保存：{full_path}")

    summary_path = output_dir / "inter_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(inter_summary, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f"[inter] 精简汇总已保存：{summary_path}")


def print_summary_table(inter_summary: dict):
    """终端打印汇总表，按效应量从高到低排序。"""
    print("\n" + "=" * 120)
    print(
        f"{'场景':<30} {'特征':<40} {'类型':<15} {'检验':<8} "
        f"{'效应量':>8} {'效应等级':<10} {'p值':>10} {'显著':>5} {'std_ratio':>10}"
    )
    print("=" * 120)

    effect_order = {"large": 0, "medium": 1, "small": 2, "unknown": 3, "insufficient_data": 4}

    for scene_key in sorted(inter_summary.keys()):
        feats = inter_summary[scene_key]
        sorted_feats = sorted(
            feats.items(),
            key=lambda x: (
                effect_order.get(x[1].get("effect_level", "insufficient_data"), 4),
                -(x[1].get("effect_size") or 0),
            )
        )
        for feat_name, stat in sorted_feats:
            method_str = stat.get("test_method") or "N/A"

            effect_val = stat.get("effect_size")
            effect_str = f"{effect_val:.4f}" if effect_val is not None else "N/A"

            p_val = stat.get("p_value")
            p_str = f"{p_val:.4f}" if p_val is not None else "N/A"

            sig_val = stat.get("significant", False)
            sig_str = "Y" if sig_val else "N"

            ratio_val = stat.get("std_ratio")
            ratio_str = f"{ratio_val:.3f}" if ratio_val is not None else "N/A"

            feat_type = stat.get("feat_type", "")
            effect_lvl = stat.get("effect_level", "")

            print(
                f"{scene_key:<30} {feat_name:<40} {feat_type:<15} "
                f"{method_str:<8} {effect_str:>8} {effect_lvl:<10} "
                f"{p_str:>10} {sig_str:>5} {ratio_str:>10}"
            )
        print("-" * 120)


def print_statistics(inter_summary: dict):
    """打印整体统计摘要。"""
    total = sig = large = medium = small = anova_count = kw_count = 0

    for scene_key, feats in inter_summary.items():
        for feat_name, stat in feats.items():
            if stat.get("effect_level") == "insufficient_data":
                continue
            total += 1
            if stat.get("significant"):
                sig += 1
            level = stat.get("effect_level", "")
            if level == "large":
                large += 1
            elif level == "medium":
                medium += 1
            elif level == "small":
                small += 1
            method = stat.get("test_method", "")
            if method == "anova":
                anova_count += 1
            elif method == "kruskal":
                kw_count += 1

    print("\n>>> 整体统计摘要")
    print(f"  有效特征总数   : {total}")
    print(f"  显著特征数     : {sig}  ({sig/total*100:.1f}%)")
    print(f"  大效应（≥0.14）: {large}  ({large/total*100:.1f}%)")
    print(f"  中效应（≥0.06）: {medium}  ({medium/total*100:.1f}%)")
    print(f"  小效应（<0.06）: {small}  ({small/total*100:.1f}%)")
    print(f"  使用 ANOVA     : {anova_count}  ({anova_count/total*100:.1f}%)")
    print(f"  使用 KW        : {kw_count}  ({kw_count/total*100:.1f}%)")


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

    # Step 2: 读取 intra_driver_stats（用于 std_ratio 计算）
    print("\n>>> Step 2: 读取 intra_driver_stats.json")
    intra_stats_path = OUTPUT_DIR / "intra_driver_stats.json"
    if intra_stats_path.exists():
        with open(intra_stats_path, "r", encoding="utf-8") as f:
            intra_stats = json.load(f)
        print(f"  已读取：{intra_stats_path}")
    else:
        print(f"  [警告] 未找到 {intra_stats_path}，std_ratio 将全部为 None")
        print(f"  请先运行 intra_driver.py 生成该文件")
        intra_stats = {}

    # Step 3: 计算 Inter 统计
    print("\n>>> Step 3: 计算 Inter 司机间差异统计")
    full_results, inter_summary = compute_inter_stats(grouped, feature_names, intra_stats)

    # Step 4: 保存结果
    print("\n>>> Step 4: 保存结果")
    save_results(full_results, inter_summary, OUTPUT_DIR)

    # Step 5: 打印汇总表
    print("\n>>> Step 5: 汇总表（按效应量从高到低排序）")
    print_summary_table(inter_summary)

    # Step 6: 整体统计摘要
    print_statistics(inter_summary)
