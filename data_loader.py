"""
data_loader.py
负责读取 ZLT-Result 下所有司机的事件 JSON 文件，
统一组织成结构化数据，供后续 intra/inter 分析使用。

输出数据结构：
{
    "driver_id": "2025_01_06_14_08_01_AutoCollect_res",
    "scene_key": "scene1_intersection_stop",
    "instance_idx": 1,
    "features": {
        "general": { "avg_speed": 4.63, ... },
        "scene_specific": { "avg_deceleration": -1.04, ... }
    }
}
"""

import os
import json
from pathlib import Path
from collections import defaultdict


# ─────────────────────────────────────────────
# 场景 key 映射：文件名前缀 → 标准 scene_key
# ─────────────────────────────────────────────
SCENE_FILE_PREFIX_MAP = {
    "scene1_intersection_stop_features": "scene1_intersection_stop",
    "scene2_empty_start_features":       "scene2_empty_start",
    "scene3_following_vehicle_features": "scene3_following_vehicle",
    "scene4_following_stop_features":    "scene4_following_stop",
    "scene5_lane_change_features":       "scene5_lane_change",
}

# 每个场景对应的专有特征 key（json 中的顶层字段名）
SCENE_SPECIFIC_KEY_MAP = {
    "scene1_intersection_stop": "scene1_stop",
    "scene2_empty_start":       "scene2_empty_start",
    "scene3_following_vehicle": "scene3_following",
    "scene4_following_stop":    "scene4_following_stop",
    "scene5_lane_change":       "scene5_lane_change",
}

# scene5 变道：过滤掉语义上不适合统计分析的字段（计数类、参考帧索引类）
SCENE5_FEATURE_BLACKLIST = {
    "after_lead_dist_count",
    "after_origin_front_count",
    "after_origin_rear_count",
    "after_target_front_count",
    "after_target_rear_count",
    "before_lead_dist_count",
    "before_origin_front_count",
    "before_origin_rear_count",
    "before_target_front_count",
    "before_target_rear_count",
    "reference_frame",
    "reference_frame_idx",
}


def _get_scene_key_from_filename(filename: str) -> str | None:
    """
    根据文件名判断属于哪个场景。
    例如：scene3_following_vehicle_features_12.json → scene3_following_vehicle
    """
    stem = Path(filename).stem  # 去掉 .json 后缀
    for prefix, scene_key in SCENE_FILE_PREFIX_MAP.items():
        if stem.startswith(prefix):
            return scene_key
    return None


def _extract_features_from_json(data: dict, scene_key: str) -> dict | None:
    """
    从单个事件 JSON 中提取通用特征和专有特征。

    返回格式：
    {
        "general": { ... },
        "scene_specific": { ... }
    }
    若专有特征字段缺失或为空，返回 None。
    """
    # 通用特征
    general = data.get("general", {})
    if not general:
        return None

    # 专有特征：找到对应的顶层 key
    specific_key = SCENE_SPECIFIC_KEY_MAP.get(scene_key)
    if specific_key is None:
        return None

    specific_list = data.get(specific_key, [])

    # 专有特征是一个列表，取第一个元素（每个事件只有一条专有记录）
    if not specific_list or not isinstance(specific_list, list):
        return None

    specific_raw = specific_list[0]

    # 过滤规则：
    # 1. 排除 event_info / start_frame / end_frame 等元信息字段
    # 2. 只保留数值类型
    # 3. scene5 额外过滤黑名单字段
    scene_specific = {
        k: v for k, v in specific_raw.items()
        if k not in ("event_info", "start_frame", "end_frame")
        and isinstance(v, (int, float))
        and not (scene_key == "scene5_lane_change" and k in SCENE5_FEATURE_BLACKLIST)
    }

    if not scene_specific:
        return None

    return {
        "general": general,
        "scene_specific": scene_specific,
    }


def load_all_drivers(data_root: str) -> list[dict]:
    """
    读取 ZLT-Result 下所有司机的所有事件。

    参数：
        data_root: ZLT-Result 文件夹的绝对路径

    返回：
        records: list of dict，每条记录代表一个事件，格式如下：
        {
            "driver_id":    str,   # 司机文件夹名
            "scene_key":    str,   # 标准场景 key
            "instance_idx": int,   # 该司机该场景下的第几个事件（从1开始）
            "features": {
                "general":        dict,  # 通用特征
                "scene_specific": dict,  # 专有特征
            }
        }
    """
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"数据根目录不存在：{data_root}")

    records = []
    skipped_files = []

    # 遍历所有司机文件夹
    driver_dirs = sorted([
        d for d in data_root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])

    print(f"[data_loader] 发现 {len(driver_dirs)} 个司机文件夹")

    for driver_dir in driver_dirs:
        driver_id = driver_dir.name

        # 按场景统计事件序号
        scene_instance_counter = defaultdict(int)

        # 遍历该司机下所有 json 文件，按文件名排序保证顺序一致
        json_files = sorted(driver_dir.glob("*.json"))

        for json_file in json_files:
            scene_key = _get_scene_key_from_filename(json_file.name)
            if scene_key is None:
                skipped_files.append(str(json_file))
                continue

            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"  [警告] 读取失败：{json_file.name}，原因：{e}")
                skipped_files.append(str(json_file))
                continue

            features = _extract_features_from_json(data, scene_key)
            if features is None:
                skipped_files.append(str(json_file))
                continue

            scene_instance_counter[scene_key] += 1

            records.append({
                "driver_id":    driver_id,
                "scene_key":    scene_key,
                "instance_idx": scene_instance_counter[scene_key],
                "features":     features,
            })

    print(f"[data_loader] 成功加载 {len(records)} 条事件记录")
    if skipped_files:
        print(f"[data_loader] 跳过 {len(skipped_files)} 个文件（字段缺失或解析失败）")

    return records


def group_by_driver_scene(records: list[dict]) -> dict:
    """
    将 records 按 (driver_id, scene_key) 分组，
    方便后续 intra/inter 分析直接取用。

    返回格式：
    {
        ("driver_A", "scene1_intersection_stop"): [
            { "instance_idx": 1, "features": {...} },
            { "instance_idx": 2, "features": {...} },
            ...
        ],
        ...
    }
    """
    grouped = defaultdict(list)
    for rec in records:
        key = (rec["driver_id"], rec["scene_key"])
        grouped[key].append({
            "instance_idx": rec["instance_idx"],
            "features":     rec["features"],
        })
    return dict(grouped)


def get_all_feature_names(records: list[dict]) -> dict:
    """
    扫描所有记录，收集每个场景下的通用特征名和专有特征名。

    返回格式：
    {
        "scene1_intersection_stop": {
            "general":        ["avg_speed", "speed_var", ...],
            "scene_specific": ["avg_deceleration", "decel_efficiency", ...]
        },
        ...
    }
    """
    scene_features = defaultdict(lambda: {"general": set(), "scene_specific": set()})

    for rec in records:
        sk = rec["scene_key"]
        scene_features[sk]["general"].update(rec["features"]["general"].keys())
        scene_features[sk]["scene_specific"].update(rec["features"]["scene_specific"].keys())

    # 转为排序后的列表，保证每次运行顺序一致
    return {
        sk: {
            "general":        sorted(feats["general"]),
            "scene_specific": sorted(feats["scene_specific"]),
        }
        for sk, feats in scene_features.items()
    }


# ─────────────────────────────────────────────
# 快速验证入口
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # 根据你的实际路径修改这里
    DATA_ROOT = r"D:\Dongfeng2test\ZLT-Result"

    records = load_all_drivers(DATA_ROOT)

    # 打印前3条记录预览
    print("\n=== 前3条记录预览 ===")
    for rec in records[:3]:
        print(f"  司机: {rec['driver_id']}")
        print(f"  场景: {rec['scene_key']}  第{rec['instance_idx']}次")
        print(f"  通用特征数: {len(rec['features']['general'])}")
        print(f"  专有特征数: {len(rec['features']['scene_specific'])}")
        print()

    # 打印分组统计
    grouped = group_by_driver_scene(records)
    print("=== 各司机各场景事件数统计 ===")
    scene_keys = [
        "scene1_intersection_stop",
        "scene2_empty_start",
        "scene3_following_vehicle",
        "scene4_following_stop",
        "scene5_lane_change",
    ]
    # 取前5个司机展示
    drivers = sorted(set(rec["driver_id"] for rec in records))[:5]
    header = f"{'司机':<45}" + "".join(f"{sk[-6:]:>8}" for sk in scene_keys)
    print(header)
    for drv in drivers:
        row = f"{drv:<45}"
        for sk in scene_keys:
            count = len(grouped.get((drv, sk), []))
            row += f"{count:>8}"
        print(row)

    # 打印特征名汇总
    feature_names = get_all_feature_names(records)
    print("\n=== 各场景特征名汇总 ===")
    for sk, feats in feature_names.items():
        print(f"\n{sk}:")
        print(f"  通用特征({len(feats['general'])}个): {feats['general']}")
        print(f"  专有特征({len(feats['scene_specific'])}个): {feats['scene_specific']}")
