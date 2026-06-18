"""
feature_selector.py
特征筛选模块。

数据来源：
  - output/intra_summary.json   ← CV、ICC（司机内稳定性）
  - output/inter_summary.json   ← 效应量、p值（司机间差异性）

筛选逻辑（四级分类）：
  ┌─────────────────────────────────────────────────────────┐
  │ 硬性剔除（直接进 D 级，不参与后续）                        │
  │   ① cv_mean > 1000%          CV爆炸，均值≈0，物理无意义   │
  │   ② effect_size < 0.06       小效应，司机间无区分价值      │
  │   ③ significant = False      统计不显著                   │
  ├─────────────────────────────────────────────────────────┤
  │ S 级：cv_mean ≤  50% AND effect_size ≥ 0.14             │
  │ A 级：cv_mean ≤  80% AND effect_size ≥ 0.14             │
  │ B 级：cv_mean ≤ 120% AND effect_size ≥ 0.06             │
  │ C 级：其余通过硬性剔除的特征（保留备用）                    │
  │ D 级：被硬性剔除的特征                                    │
  └─────────────────────────────────────────────────────────┘

输出文件：
  output/feature_selection.json     ← 每个特征的完整筛选结果
  output/feature_whitelist.json     ← 仅保留 S/A/B 级，供建模使用
  output/feature_selection_report.txt ← 人类可读的筛选报告
"""

import json
import math
from pathlib import Path
from collections import defaultdict

# ─────────────────────────────────────────────
# 阈值配置
# ─────────────────────────────────────────────

CV_EXPLODE_THRESHOLD = 1000.0   # CV > 1000% → 硬性剔除
EFFECT_MIN_THRESHOLD = 0.06     # effect_size < 0.06 → 硬性剔除

CV_S = 50.0                     # S级：cv ≤ 50%
CV_A = 80.0                     # A级：cv ≤ 80%
CV_B = 120.0                    # B级：cv ≤ 120%

EFFECT_LARGE  = 0.14            # 大效应阈值
EFFECT_MEDIUM = 0.06            # 中效应阈值

# 建模白名单：只保留这些等级
WHITELIST_GRADES = {"S", "A", "B"}


# ─────────────────────────────────────────────
# 核心筛选逻辑
# ─────────────────────────────────────────────

def classify_feature(
    cv_mean: float | None,
    effect_size: float | None,
    significant: bool,
    n_drivers: int,
) -> tuple[str, str]:
    """
    对单个特征进行等级分类。

    返回：
        (grade, reason)
        grade  : "S" / "A" / "B" / "C" / "D"
        reason : 分类依据说明
    """

    # ── 数据不足 ──
    if n_drivers is not None and n_drivers < 5:
        return "D", f"有效司机数不足（n={n_drivers} < 5）"

    # ── 硬性剔除条件 ──
    if cv_mean is None:
        return "D", "CV 无法计算（数据不足或均值≈0）"

    if cv_mean > CV_EXPLODE_THRESHOLD:
        return "D", f"CV爆炸（{cv_mean:.1f}% > {CV_EXPLODE_THRESHOLD}%），均值接近0，物理无意义"

    if effect_size is None:
        return "D", "效应量无法计算"

    if not significant:
        return "D", f"统计不显著（p≥0.05），司机间差异不可靠"

    if effect_size < EFFECT_MIN_THRESHOLD:
        return "D", f"效应量过小（{effect_size:.4f} < {EFFECT_MIN_THRESHOLD}），司机间无区分价值"

    # ── 等级分类 ──
    if cv_mean <= CV_S and effect_size >= EFFECT_LARGE:
        return "S", (
            f"CV={cv_mean:.1f}%≤{CV_S}%（高稳定）"
            f"，η²/ε²={effect_size:.4f}≥{EFFECT_LARGE}（大效应）"
        )

    if cv_mean <= CV_A and effect_size >= EFFECT_LARGE:
        return "A", (
            f"CV={cv_mean:.1f}%≤{CV_A}%（较稳定）"
            f"，η²/ε²={effect_size:.4f}≥{EFFECT_LARGE}（大效应）"
        )

    if cv_mean <= CV_B and effect_size >= EFFECT_MEDIUM:
        return "B", (
            f"CV={cv_mean:.1f}%≤{CV_B}%（可接受）"
            f"，η²/ε²={effect_size:.4f}≥{EFFECT_MEDIUM}（中效应）"
        )

    # ── 通过硬性剔除但未达到 S/A/B ──
    return "C", (
        f"CV={cv_mean:.1f}%（波动较大）"
        f"，η²/ε²={effect_size:.4f}（效应量偏低或CV超限），保留备用"
    )


def run_selection(intra_summary: dict, inter_summary: dict) -> tuple[dict, dict]:
    """
    执行特征筛选。

    返回：
        full_selection : 每个（场景 × 特征）的完整筛选结果
        whitelist      : 仅包含 S/A/B 级特征，按场景 → 等级 → 特征名排列
    """
    full_selection = defaultdict(dict)
    whitelist      = defaultdict(lambda: defaultdict(list))

    all_scenes = sorted(set(list(intra_summary.keys()) + list(inter_summary.keys())))

    for scene_key in all_scenes:
        intra_feats = intra_summary.get(scene_key, {})
        inter_feats = inter_summary.get(scene_key, {})
        all_feats   = sorted(set(list(intra_feats.keys()) + list(inter_feats.keys())))

        for feat_name in all_feats:
            intra = intra_feats.get(feat_name, {})
            inter = inter_feats.get(feat_name, {})

            # ── 读取 intra 字段 ──
            cv_mean_raw = intra.get("cv_mean")
            icc         = intra.get("icc")
            n_valid     = intra.get("n_drivers_valid")

            # cv_mean 清洗：None / nan / inf 全部视为 None
            if cv_mean_raw is None:
                cv_mean = None
            else:
                try:
                    cv_mean = float(cv_mean_raw)
                    if math.isnan(cv_mean) or math.isinf(cv_mean):
                        cv_mean = None
                except (TypeError, ValueError):
                    cv_mean = None

            # ── 读取 inter 字段 ──
            effect_size = inter.get("effect_size")
            effect_level= inter.get("effect_level", "unknown")
            p_value     = inter.get("p_value")
            significant = inter.get("significant", False)
            test_method = inter.get("test_method")
            n_drivers   = inter.get("n_drivers", 0)
            feat_type   = inter.get("feat_type") or intra.get("feat_type", "unknown")
            std_ratio   = inter.get("std_ratio")

            # ── 分类 ──
            grade, reason = classify_feature(cv_mean, effect_size, significant, n_drivers)

            entry = {
                "feat_type":    feat_type,
                "grade":        grade,
                "reason":       reason,
                # intra 信息
                "cv_mean_pct":  round(cv_mean, 2) if cv_mean is not None else None,
                "icc":          round(icc, 4)     if icc     is not None else None,
                "n_valid_drivers": n_valid,
                # inter 信息
                "n_drivers":    n_drivers,
                "test_method":  test_method,
                "effect_size":  round(effect_size, 4) if effect_size is not None else None,
                "effect_level": effect_level,
                "p_value":      round(p_value, 6)     if p_value     is not None else None,
                "significant":  significant,
                "std_ratio":    round(std_ratio, 4)   if std_ratio   is not None else None,
            }

            full_selection[scene_key][feat_name] = entry

            # ── 写入白名单 ──
            if grade in WHITELIST_GRADES:
                whitelist[scene_key][grade].append({
                    "feat_name":   feat_name,
                    "feat_type":   feat_type,
                    "cv_mean_pct": entry["cv_mean_pct"],
                    "effect_size": entry["effect_size"],
                    "effect_level":entry["effect_level"],
                    "std_ratio":   entry["std_ratio"],
                    "test_method": test_method,
                    "p_value":     entry["p_value"],
                })

    # 白名单内部按 effect_size 从高到低排序
    for scene_key in whitelist:
        for grade in whitelist[scene_key]:
            whitelist[scene_key][grade].sort(
                key=lambda x: -(x.get("effect_size") or 0)
            )

    return dict(full_selection), {k: dict(v) for k, v in whitelist.items()}


# ─────────────────────────────────────────────
# 输出函数
# ─────────────────────────────────────────────

def save_results(full_selection: dict, whitelist: dict, output_dir: Path):
    """保存筛选结果为 JSON 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    sel_path = output_dir / "feature_selection.json"
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump(full_selection, f, ensure_ascii=False, indent=2)
    print(f"[selector] 完整筛选结果已保存：{sel_path}")

    wl_path = output_dir / "feature_whitelist.json"
    with open(wl_path, "w", encoding="utf-8") as f:
        json.dump(whitelist, f, ensure_ascii=False, indent=2)
    print(f"[selector] 特征白名单已保存：{wl_path}")


def generate_report(full_selection: dict, whitelist: dict, output_dir: Path):
    """生成人类可读的筛选报告 .txt 文件。"""
    lines = []
    lines.append("=" * 100)
    lines.append("驾驶行为特征筛选报告")
    lines.append("=" * 100)

    grade_order = ["S", "A", "B", "C", "D"]

    # ── 全局统计 ──
    grade_counts = defaultdict(int)
    total = 0
    for scene_feats in full_selection.values():
        for feat_data in scene_feats.values():
            grade_counts[feat_data["grade"]] += 1
            total += 1

    lines.append(f"\n【全局统计】总特征数：{total}")
    lines.append(f"  {'等级':<6} {'数量':>6}  {'占比':>8}  {'说明'}")
    lines.append(f"  {'-'*60}")
    grade_desc = {
        "S": "高稳定 + 大效应（CV≤50%，η²≥0.14）",
        "A": "较稳定 + 大效应（CV≤80%，η²≥0.14）",
        "B": "可接受 + 中效应（CV≤120%，η²≥0.06）",
        "C": "通过硬性剔除但质量偏低（备用）",
        "D": "被硬性剔除（不建议用于建模）",
    }
    for g in grade_order:
        cnt = grade_counts.get(g, 0)
        pct = cnt / total * 100 if total > 0 else 0
        lines.append(f"  {g:<6} {cnt:>6}  {pct:>7.1f}%  {grade_desc[g]}")

    whitelist_total = sum(
        len(feats)
        for scene_feats in whitelist.values()
        for feats in scene_feats.values()
    )
    lines.append(f"\n  白名单（S+A+B）合计：{whitelist_total} 个特征")

    # ── 按场景输出详情 ──
    for scene_key in sorted(full_selection.keys()):
        scene_feats = full_selection[scene_key]
        lines.append(f"\n\n{'─'*100}")
        lines.append(f"场景：{scene_key}  （共 {len(scene_feats)} 个特征）")
        lines.append(f"{'─'*100}")

        # 场景内统计
        scene_grade_counts = defaultdict(int)
        for fd in scene_feats.values():
            scene_grade_counts[fd["grade"]] += 1
        grade_summary = "  ".join(
            f"{g}:{scene_grade_counts.get(g,0)}" for g in grade_order
        )
        lines.append(f"  等级分布：{grade_summary}")
        lines.append("")

        # 按等级分组输出
        grouped = defaultdict(list)
        for feat_name, fd in scene_feats.items():
            grouped[fd["grade"]].append((feat_name, fd))

        for g in grade_order:
            if g not in grouped:
                continue
            feats_in_grade = sorted(
                grouped[g],
                key=lambda x: -(x[1].get("effect_size") or 0)
            )
            lines.append(f"  ── {g} 级（{len(feats_in_grade)} 个）──")
            lines.append(
                f"  {'特征名':<45} {'类型':<16} {'CV%':>8} "
                f"{'效应量':>8} {'效应等级':<10} {'p值':>10} "
                f"{'检验':<8} {'std_ratio':>10}"
            )
            lines.append(f"  {'·'*130}")

            for feat_name, fd in feats_in_grade:
                cv_str     = f"{fd['cv_mean_pct']:.1f}"  if fd["cv_mean_pct"]  is not None else "N/A"
                eff_str    = f"{fd['effect_size']:.4f}"  if fd["effect_size"]  is not None else "N/A"
                p_str      = f"{fd['p_value']:.4f}"      if fd["p_value"]      is not None else "N/A"
                ratio_str  = f"{fd['std_ratio']:.3f}"    if fd["std_ratio"]    is not None else "N/A"
                method_str = fd.get("test_method") or "N/A"
                eff_lvl    = fd.get("effect_level", "")

                lines.append(
                    f"  {feat_name:<45} {fd['feat_type']:<16} {cv_str:>8} "
                    f"{eff_str:>8} {eff_lvl:<10} {p_str:>10} "
                    f"{method_str:<8} {ratio_str:>10}"
                )

            lines.append("")

    # 写入文件
    report_path = output_dir / "feature_selection_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[selector] 筛选报告已保存：{report_path}")


def print_whitelist_summary(whitelist: dict):
    """终端打印白名单摘要。"""
    print("\n" + "=" * 80)
    print("白名单摘要（S / A / B 级特征）")
    print("=" * 80)

    for scene_key in sorted(whitelist.keys()):
        scene_wl = whitelist[scene_key]
        total_in_scene = sum(len(v) for v in scene_wl.values())
        print(f"\n  {scene_key}  （{total_in_scene} 个）")

        for grade in ["S", "A", "B"]:
            feats = scene_wl.get(grade, [])
            if not feats:
                continue
            print(f"    [{grade}级] {len(feats)} 个特征：")
            for f in feats:
                cv_str  = f"{f['cv_mean_pct']:.1f}%" if f["cv_mean_pct"] is not None else "N/A"
                eff_str = f"{f['effect_size']:.4f}"  if f["effect_size"] is not None else "N/A"
                print(f"      · {f['feat_name']:<45} CV={cv_str:<8} η²/ε²={eff_str}")


def print_global_stats(full_selection: dict):
    """终端打印全局等级统计。"""
    grade_counts = defaultdict(int)
    total = 0
    for scene_feats in full_selection.values():
        for fd in scene_feats.values():
            grade_counts[fd["grade"]] += 1
            total += 1

    print("\n>>> 全局筛选统计")
    for g in ["S", "A", "B", "C", "D"]:
        cnt = grade_counts.get(g, 0)
        bar = "█" * int(cnt / total * 40) if total > 0 else ""
        print(f"  {g}级：{cnt:>4} 个  ({cnt/total*100:5.1f}%)  {bar}")
    whitelist_cnt = sum(grade_counts.get(g, 0) for g in ["S", "A", "B"])
    print(f"\n  白名单合计（S+A+B）：{whitelist_cnt} / {total} 个特征")


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────

if __name__ == "__main__":

    OUTPUT_DIR = Path(__file__).parent.parent / "output"

    # Step 1: 读取 intra_summary.json
    print(">>> Step 1: 读取 intra_summary.json")
    intra_path = OUTPUT_DIR / "intra_summary.json"
    if not intra_path.exists():
        raise FileNotFoundError(f"未找到 {intra_path}，请先运行 intra_driver.py")
    with open(intra_path, "r", encoding="utf-8") as f:
        intra_summary = json.load(f)
    print(f"  已读取：{intra_path}")


    # Step 2: 读取 inter_summary.json
    print("\n>>> Step 2: 读取 inter_summary.json")
    inter_path = OUTPUT_DIR / "inter_summary.json"
    if not inter_path.exists():
        raise FileNotFoundError(f"未找到 {inter_path}，请先运行 inter_driver.py")
    with open(inter_path, "r", encoding="utf-8") as f:
        inter_summary = json.load(f)
    print(f"  已读取：{inter_path}")

    # Step 3: 执行筛选
    print("\n>>> Step 3: 执行特征筛选")
    full_selection, whitelist = run_selection(intra_summary, inter_summary)

    # Step 4: 保存结果
    print("\n>>> Step 4: 保存结果")
    save_results(full_selection, whitelist, OUTPUT_DIR)

    # Step 5: 生成报告
    print("\n>>> Step 5: 生成筛选报告")
    generate_report(full_selection, whitelist, OUTPUT_DIR)

    # Step 6: 终端输出
    print_global_stats(full_selection)
    print_whitelist_summary(whitelist)
