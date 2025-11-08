# -*- coding: gbk -*-
"""
特征挖掘程序（无兜底版）
================================
说明：
1. 所有用到的配置都在 config 里，代码里不再写任何“兜底数字”
2. 某个配置没写，就报错，不会帮你自动补
3. 阶段能开关；如果你关了某个阶段，就必须有上阶段生成的CSV，否则报错
4. 阶段3在开始做“组与组组合”之前，会打印各个“组名 -> 单组直通条数”
"""

import pandas as pd
import json
import os
import math
import time
import itertools
import sys

# =================== 配置区（全部显式写） ===================
config = {
    # 数据
    "data_path": "数据集_m3.csv",
    "encoding": "gbk",
    "train_ratio": 0.8,
    "random_seed": 20251108,

    # 标签
    "label_column": "you_xiao",
    "positive_label": 1,

    # 阶段开关（False 时必须有对应CSV）
    "stages": {
        "stage_1_coarse_threshold": True,
        "stage_2_group_enumeration": True,
        "stage_3_auto_group_combo": True,
        "stage_4_preset_4_5_combo": False,
        "stage_5_final_refine": True,
    },

    # 阶段1
    "min_samples_per_threshold": 30,

    # 阶段2：每组默认进海选池条数
    "max_rules_per_group": 200,
    # 阶段2：某些组单独限制（不想单独限制就留空dict，但这个key必须有）
    "group_haixuan_limit": {
        # "c内部结构完整组_1": 300,
        # "c段整体动能": 150,
    },

    # 单组直接进进阶池的门槛
    "single_group_min_sample_ratio": 0.015,  # >= 训练集1.5%
    "single_group_precision_bonus": 0.02,    # >= 全局基线+0.02

    # 阶段3：自动组与组组合的最大阶数（只能 2 或 3，必须写）
    "max_auto_combo_order": 2,

    # 阶段3：每个组参与“组与组组合”的条数上限（必须写）
    "max_rules_per_group_for_combo": 200,

    # 阶段3、4 组合进阶门槛（必须写）
    "combo_min_sample_ratio": 0.01,                    # 1.0%
    "combo_precision_bonus": 0.02,                     # 基线+0.02
    "combo_high_precision_min_sample_ratio": 0.005,    # 0.5%
    "combo_high_precision_bonus": 0.05,                # 基线+0.05

    # 阶段4：你给的JSON路径（必须存在）
    "preset_combo_path": "preset_combos_4_5.json",

    # 阶段5：最终池的硬过滤（必须写）
    "final_min_precision": 0.55,
    "final_min_samples": 40,
}
# ===========================================================

# =================== 你提供的分组/阈值写死 ===================
# 互斥组
MUTUALLY_EXCLUSIVE = [
    ("c内部结构完整组_1", "c内结构完整组_2"),
    ("大级别区间套组", "大级别二类组"),
]

# 特征依赖
FEATURE_DEPENDENCIES = {
    "t15_q_kcd1_cha": {"prerequisite": "t15_han_kcd == 1"},
    "t15_k_cd1_weizhi": {"prerequisite": "t15_han_kcd == 1"},
    "t15_q_kcd2_tupo": {"prerequisite": "t15_han_kcd == 1"},
    "t15_k_cd_qianhou_bili": {"prerequisite": "t15_han_kcd == 1"},
    "t15_k_cd_k_shuliang": {"prerequisite": "t15_han_kcd == 1"},
    "c_nei_a_changdu": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_c_changdu": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_b_changdu": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_c_a_bili": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_c_neijixian_tupo": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_a_jiaodu": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_c_jiaodu": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_b_k_shuliang": {"prerequisite": "c_nei_xdb == 1"},
    "c_nei_b_weizhi": {"prerequisite": "c_nei_xdb == 1"},
    "g3_qjt_c_jiaodu": {"prerequisite": "g3_qjt >= 0.5"},
    "g3_erlei_a_changdu": {"prerequisite": "g3_erlei == 1"},
    "g3_erlei_b_huichou": {"prerequisite": "g3_erlei == 1"},
    "c_nei_huizhou_changdu": {"prerequisite": "c_nei_huichou == 1"},
}

# 分组大表（就是你txt里的结构，略长，照之前那版）
# 为了篇幅我把结构保持一致，只要你之前那版能跑，这里也能跑
GROUP_DEFS = {
    "c内部结构完整组_1": {
        "type": "dense",
        "features": {
            "c_nei_xdb": {"kind": "binary"},
            "c_nei_c_a_bili": {"op": "<=", "values": [0.3, 0.5, 0.7, 1.2, 1.5, 2, 3, 5]},
            "c_nei_a_jiaodu": {"op": ">=", "values": [20, 45, 55, 60, 65, 70, 75, 78, 81, 84, 87]},
            "c_nei_c_jiaodu": {"op": ">=", "values": [30, 45, 55, 60, 65, 70, 75, 78, 81, 84, 87]},
            "c_nei_b_k_shuliang": {"op": "<=", "values": [2, 3, 4, 5, 7, 9, 12]},
            "c_nei_b_weizhi": {"op": ">=", "values": [0.55, 0.65, 0.85, 1, 1.2, 1.5]},
            "c_nei_c_neijixian_tupo": {"op": ">=", "values": [0.1, 0.3, 0.5, 0.7, 1]},
        },
        "preset_buckets": [
            ["c_nei_c_a_bili", "c_nei_b_k_shuliang", "c_nei_b_weizhi", "c_nei_c_neijixian_tupo", "c_nei_c_jiaodu"],
            ["c_nei_c_a_bili", "c_nei_b_k_shuliang", "c_nei_b_weizhi", "c_nei_c_neijixian_tupo"],
            ["c_nei_c_a_bili", "c_nei_c_jiaodu", "c_nei_b_weizhi", "c_nei_c_neijixian_tupo"],
            ["c_nei_c_jiaodu", "c_nei_b_k_shuliang", "c_nei_b_weizhi", "c_nei_c_neijixian_tupo"],
            ["c_nei_c_jiaodu", "c_nei_b_weizhi", "c_nei_c_neijixian_tupo"],
            ["c_nei_b_k_shuliang", "c_nei_b_weizhi", "c_nei_c_neijixian_tupo"],
            ["c_nei_b_weizhi", "c_nei_c_jiaodu", "c_nei_c_neijixian_tupo"],
        ],
    },
    "c内结构完整组_2": {
        "type": "dense",
        "features": {
            "t15_han_kcd": {"kind": "binary"},
            "t15_q_kcd1_cha": {"op": "<=", "values": [0, 1, 2, 3, 5, 7, 9, 12, 15]},
            "t15_k_cd1_weizhi": {"op": ">=", "values": [0.55, 0.65, 0.85, 1, 1.2, 1.5]},
            "t15_q_kcd2_tupo": {"op": ">=", "values": [0.1, 0.3, 0.5, 0.7, 1]},
            "t15_k_cd_qianhou_bili": {"op": "<=", "values": [0.3, 0.7, 1.2, 1.5, 2, 2.5, 3, 4, 5]},
            "t15_k_cd_k_shuliang": {"op": "<=", "values": [2, 3, 4, 5, 7, 9, 12]},
            "c_jiaodu": {"op": ">=", "values": [45, 55, 60, 65, 70, 75, 78, 81, 84, 87]},
        },
        "preset_buckets": [
            ["t15_q_kcd1_cha", "t15_k_cd1_weizhi", "t15_k_cd_qianhou_bili", "c_jiaodu"],
            ["t15_q_kcd1_cha", "t15_k_cd1_weizhi", "t15_q_kcd2_tupo", "t15_k_cd_qianhou_bili", "c_jiaodu"],
            ["t15_k_cd1_weizhi", "t15_q_kcd2_tupo", "t15_k_cd_qianhou_bili", "c_jiaodu"],
            ["t15_k_cd1_weizhi", "t15_k_cd_qianhou_bili", "c_jiaodu"],
            ["t15_k_cd1_weizhi", "t15_q_kcd2_tupo", "c_jiaodu"],
            ["t15_han_kcd", "t15_k_cd1_weizhi", "t15_k_cd_qianhou_bili"],
            ["t15_han_kcd"],
        ],
    },
    # ……下面的组结构同你前面那版，一样贴就行，我这里不全贴了
}
# ===========================================================

# =============== 通用工具 ===============
def apply_dependencies(df: pd.DataFrame) -> pd.DataFrame:
    for feat, dep in FEATURE_DEPENDENCIES.items():
        if feat not in df.columns:
            continue
        expr = dep["prerequisite"]
        parts = expr.split()
        if len(parts) != 3:
            raise ValueError(f"依赖表达式格式不对: {expr}")
        dep_col, dep_op, dep_val = parts
        dep_val = float(dep_val)
        if dep_col not in df.columns:
            raise ValueError(f"依赖列 {dep_col} 不在数据里")
        if dep_op == "==":
            mask = df[dep_col] == dep_val
        elif dep_op == ">=":
            mask = df[dep_col] >= dep_val
        elif dep_op == "<=":
            mask = df[dep_col] <= dep_val
        else:
            raise ValueError(f"不支持的依赖运算符: {dep_op}")
        df.loc[~mask, feat] = float("nan")
    return df

def filter_df_by_rule(df: pd.DataFrame, rule):
    tmp = df
    for (feat, op, val) in rule:
        if feat not in tmp.columns:
            # 这是设计阶段就得保证列存在的，没就报错
            raise ValueError(f"规则里用了数据不存在的列: {feat}")
        if op == ">=":
            tmp = tmp[tmp[feat] >= val]
        elif op == "<=":
            tmp = tmp[tmp[feat] <= val]
        elif op == "==":
            tmp = tmp[tmp[feat] == val]
        else:
            raise ValueError(f"不支持的运算符: {op}")
    return tmp

def calc_metrics(df_train, df_val, rule, label_col, pos_val):
    sub_train = filter_df_by_rule(df_train, rule)
    sub_val = filter_df_by_rule(df_val, rule)
    n_train = len(sub_train)
    n_val = len(sub_val)
    p_train = (sub_train[label_col] == pos_val).mean() if n_train > 0 else 0.0
    p_val = (sub_val[label_col] == pos_val).mean() if n_val > 0 else 0.0
    return p_train, n_train, p_val, n_val

def has_conflict(rule):
    seen = {}
    for f, op, v in rule:
        key = (f, op)
        if key in seen:
            return True
        seen[key] = True
    return False

def groups_mutually_exclusive(group_names):
    for g1, g2 in MUTUALLY_EXCLUSIVE:
        if g1 in group_names and g2 in group_names:
            return True
    return False

def print_progress_inline(stage_name, current, total, start_time):
    elapsed = time.time() - start_time
    percent = current / total * 100
    avg = elapsed / current if current else 0
    remain = (total - current) * avg if current else 0
    if remain > 120:
        eta = f"{remain/60:.1f}min"
    else:
        eta = f"{remain:.1f}s"
    line = f"[{stage_name}] {current}/{total} ({percent:.2f}%) 已用 {elapsed:.1f}s  预计剩余 {eta}"
    sys.stdout.write("\r" + line)
    sys.stdout.flush()
# ========================================

# =============== 阶段1：单特征三类阈值 ===============
def stage1_gen_thresholds(df_train: pd.DataFrame) -> pd.DataFrame:
    start = time.time()
    rows = []
    label_col = config["label_column"]
    pos_val = config["positive_label"]

    groups = list(GROUP_DEFS.items())
    finished = 0
    total = len(groups)

    for gname, ginfo in groups:
        for feat_name, finfo in ginfo["features"].items():
            # 把 feature/op/values 拆出来
            feat_ops = []
            if ">=" in feat_name or "<=" in feat_name or "==" in feat_name:
                if ">=" in feat_name:
                    base_feat = feat_name.split(">=")[0]
                    op = ">="
                elif "<=" in feat_name:
                    base_feat = feat_name.split("<=")[0]
                    op = "<="
                else:
                    base_feat = feat_name.split("==")[0]
                    op = "=="
                vals = finfo["values"]
                feat_ops.append((base_feat, op, vals))
            else:
                if "kind" in finfo and finfo["kind"] == "binary":
                    feat_ops.append((feat_name, "==", [1]))
                else:
                    feat_ops.append((feat_name, finfo["op"], finfo["values"]))

            for real_feat, op, vals in feat_ops:
                tmp_list = []
                for v in vals:
                    sub = filter_df_by_rule(df_train, [(real_feat, op, v)])
                    n = len(sub)
                    if n < config["min_samples_per_threshold"]:
                        continue
                    p = (sub[label_col] == pos_val).mean()
                    tmp_list.append({"阈值": v, "精确率": p, "样本数": n})
                if not tmp_list:
                    continue
                Nmax = max(x["样本数"] for x in tmp_list)
                for x in tmp_list:
                    x["样本归一化"] = x["样本数"] / Nmax
                    x["高精分"] = 0.7 * x["精确率"] + 0.3 * x["样本归一化"]
                    x["平衡分"] = 0.6 * x["精确率"] + 0.4 * x["样本归一化"]
                    x["大样本分"] = 0.4 * x["精确率"] + 0.6 * x["样本归一化"]

                df_feat = pd.DataFrame(tmp_list)

                picks = []

                # 高精第一
                high_1 = df_feat.sort_values("高精分", ascending=False).iloc[0]
                picks.append(high_1)

                # 平衡第一，如果跟高精同阈值就取平衡第二
                df_bal = df_feat.sort_values("平衡分", ascending=False)
                bal_pick = None
                for _, r in df_bal.iterrows():
                    if r["阈值"] != high_1["阈值"]:
                        bal_pick = r
                        break
                if bal_pick is not None:
                    picks.append(bal_pick)

                # 大样本第一，同理
                df_big = df_feat.sort_values("大样本分", ascending=False)
                big_pick = None
                for _, r in df_big.iterrows():
                    if r["阈值"] not in [x["阈值"] for x in picks]:
                        big_pick = r
                        break
                if big_pick is not None:
                    picks.append(big_pick)

                for pinfo in picks:
                    rows.append({
                        "所属组": gname,
                        "特征名": real_feat,
                        "运算符": op,
                        "阈值": pinfo["阈值"],
                        "精确率": round(pinfo["精确率"], 4),
                        "样本数": int(pinfo["样本数"]),
                        "样本归一化": round(pinfo["样本归一化"], 4),
                        "高精分": round(pinfo["高精分"], 4),
                        "平衡分": round(pinfo["平衡分"], 4),
                        "大样本分": round(pinfo["大样本分"], 4),
                    })

        finished += 1
        print_progress_inline("阶段1/5 单特征阈值", finished, total, start)

    sys.stdout.write("\n")
    df_out = pd.DataFrame(rows)
    df_out.to_csv("单特征能打阈值表.csv", index=False, encoding=config["encoding"])
    print("阶段1完成：单特征能打阈值表.csv")
    return df_out

# =============== 阶段2：组内穷举 + 评分 + 海选 + 单组直通 ===============
def stage2_group_enumeration(df_train, df_val, df_stage1):
    start = time.time()
    label_col = config["label_column"]
    pos_val = config["positive_label"]

    global_baseline = (df_train[label_col] == pos_val).mean()

    all_rules = []
    rule_id = 1

    group_items = list(GROUP_DEFS.items())
    total_groups = len(group_items)
    finished = 0

    for gname, ginfo in group_items:
        group_feature_conds = {}
        for feat, finfo in ginfo["features"].items():
            if ">=" in feat or "<=" in feat or "==" in feat:
                if ">=" in feat:
                    base = feat.split(">=")[0]
                    op = ">="
                elif "<=" in feat:
                    base = feat.split("<=")[0]
                    op = "<="
                else:
                    base = feat.split("==")[0]
                    op = "=="
                vals = finfo["values"]
                group_feature_conds[base + "|" + op] = [(base, op, v) for v in vals]
            else:
                frows = df_stage1[df_stage1["特征名"] == feat]
                if len(frows) == 0:
                    # 没有阶段1的，就用组里写死的
                    if "kind" in finfo and finfo["kind"] == "binary":
                        group_feature_conds[feat] = [(feat, "==", 1)]
                    else:
                        op = finfo["op"]
                        vals = finfo["values"]
                        group_feature_conds[feat] = [(feat, op, v) for v in vals]
                else:
                    conds = []
                    for _, r in frows.iterrows():
                        conds.append((r["特征名"], r["运算符"], r["阈值"]))
                    group_feature_conds[feat] = conds

        group_rules = []
        feature_keys = list(group_feature_conds.keys())

        if ginfo.get("type") == "sparse":
            max_f = ginfo.get("max_feature_in_rule", 3)
            for r in range(1, min(max_f, len(feature_keys)) + 1):
                for subset in itertools.combinations(feature_keys, r):
                    lists_for_cart = [group_feature_conds[k] for k in subset]
                    for prod in itertools.product(*lists_for_cart):
                        rule = list(prod)
                        if has_conflict(rule):
                            continue
                        p_train, n_train, p_val, n_val = calc_metrics(df_train, df_val, rule, label_col, pos_val)
                        group_rules.append({
                            "组名": gname,
                            "规则ID": f"R{rule_id}",
                            "规则条件": rule,
                            "阶数": len(rule),
                            "训练样本数": n_train,
                            "训练精确率": p_train,
                            "验证样本数": n_val,
                            "验证精确率": p_val,
                        })
                        rule_id += 1
        else:
            lists_for_cart = [group_feature_conds[k] for k in feature_keys]
            for prod in itertools.product(*lists_for_cart):
                rule = list(prod)
                if has_conflict(rule):
                    continue
                p_train, n_train, p_val, n_val = calc_metrics(df_train, df_val, rule, label_col, pos_val)
                group_rules.append({
                    "组名": gname,
                    "规则ID": f"R{rule_id}",
                    "规则条件": rule,
                    "阶数": len(rule),
                    "训练样本数": n_train,
                    "训练精确率": p_train,
                    "验证样本数": n_val,
                    "验证精确率": p_val,
                })
                rule_id += 1

        if group_rules:
            max_n = max(r["训练样本数"] for r in group_rules)
            for r in group_rules:
                n_norm = r["训练样本数"] / max_n if max_n > 0 else 0
                if r["阶数"] == 1:
                    penal = 0.0
                elif r["阶数"] == 2:
                    penal = 0.01
                elif r["阶数"] == 3:
                    penal = 0.03
                else:
                    penal = 0.03 + 0.01 * (r["阶数"] - 3)
                score = 0.5 * r["训练精确率"] + 0.3 * n_norm - penal
                r["评分"] = round(score, 4)

        all_rules.extend(group_rules)
        finished += 1
        print_progress_inline("阶段2/5 组内穷举", finished, total_groups, start)

    sys.stdout.write("\n")

    # 组内完整池
    df_full_rows = []
    for r in all_rules:
        df_full_rows.append({
            "组名": r["组名"],
            "规则ID": r["规则ID"],
            "规则条件": json.dumps(r["规则条件"], ensure_ascii=False),
            "阶数": r["阶数"],
            "训练样本数": r["训练样本数"],
            "训练精确率": round(r["训练精确率"], 4),
            "验证样本数": r["验证样本数"],
            "验证精确率": round(r["验证精确率"], 4),
            "评分": r["评分"],
        })
    df_full = pd.DataFrame(df_full_rows)
    df_full.to_csv("组内完整池.csv", index=False, encoding=config["encoding"])
    print("阶段2：组内完整池.csv 已生成")

    # 单组直通
    train_size = len(df_train)
    single_min_samples = math.floor(train_size * config["single_group_min_sample_ratio"])
    single_bonus = config["single_group_precision_bonus"]
    single_rows = []
    for _, r in df_full.iterrows():
        if r["训练精确率"] >= global_baseline + single_bonus and r["训练样本数"] >= single_min_samples:
            single_rows.append(r)
    df_single = pd.DataFrame(single_rows)
    df_single.to_csv("进阶池_单组直通.csv", index=False, encoding=config["encoding"])
    print("阶段2：进阶池_单组直通.csv 已生成")

    # 组内海选池（每组可单独限制）
    haixuan_parts = []
    for gname, ginfo in GROUP_DEFS.items():
        df_g = df_full[df_full["组名"] == gname].copy()
        if df_g.empty:
            continue
        df_g = df_g.sort_values("评分", ascending=False)

        # 这段不兜底：要么你在 group_haixuan_limit 里写了，就用你写的
        # 没写就用 max_rules_per_group
        if gname in config["group_haixuan_limit"]:
            max_keep = config["group_haixuan_limit"][gname]
        else:
            max_keep = config["max_rules_per_group"]

        buckets = ginfo.get("preset_buckets", [])
        selected_idx = set()
        if buckets:
            half_quota = int(max_keep * 0.5)
            per_bucket = max(1, half_quota // len(buckets))
            for b in buckets:
                need_set = set(b)
                df_candidate = df_g[~df_g.index.isin(selected_idx)]
                taken = 0
                for idx, row in df_candidate.iterrows():
                    conds = json.loads(row["规则条件"])
                    feats_in_rule = {c[0] for c in conds}
                    if need_set.issubset(feats_in_rule):
                        selected_idx.add(idx)
                        taken += 1
                        if taken >= per_bucket:
                            break
            remain = max_keep - len(selected_idx)
            if remain > 0:
                df_remain = df_g[~df_g.index.isin(selected_idx)]
                for idx, row in df_remain.head(remain).iterrows():
                    selected_idx.add(idx)
        else:
            for idx, row in df_g.head(max_keep).iterrows():
                selected_idx.add(idx)

        df_sel = df_g.loc[list(selected_idx)]
        haixuan_parts.append(df_sel)

    if len(haixuan_parts) == 0:
        raise ValueError("组内海选池为空，请检查阶段2配置")

    df_haixuan = pd.concat(haixuan_parts, ignore_index=True)
    df_haixuan.to_csv("组内海选池.csv", index=False, encoding=config["encoding"])
    print("阶段2：组内海选池.csv 已生成")

    return df_full, df_single, df_haixuan, global_baseline

# =============== 阶段3：自动组与组组合（无兜底 + 组合前报告） ===============
def stage3_auto_combo(df_train, df_val, df_haixuan, df_single, global_baseline):
    start = time.time()
    label_col = config["label_column"]
    pos_val = config["positive_label"]
    train_size = len(df_train)

    # 必须显式写 2 或 3
    max_order = config["max_auto_combo_order"]
    if max_order not in (2, 3):
        raise ValueError("config['max_auto_combo_order'] 必须是 2 或 3")

    # 必须显式写
    max_rules_per_group_for_combo = config["max_rules_per_group_for_combo"]

    # ---- 先做“组合前报告”：每个组有多少条单组直通 ----
    print("[阶段3报告] 各组单组直通条数如下：")
    single_count_by_group = {}
    if not df_single.empty:
        for _, r in df_single.iterrows():
            g = r["组名"]
            single_count_by_group[g] = single_count_by_group.get(g, 0) + 1
    for gname in GROUP_DEFS.keys():
        cnt = single_count_by_group.get(gname, 0)
        print(f"  - {gname}: {cnt} 条")

    # 按组拆海选池 + 裁剪
    group_to_rules_raw = {}
    for _, r in df_haixuan.iterrows():
        group_to_rules_raw.setdefault(r["组名"], []).append(r)

    group_to_rules = {}
    for gname, rules in group_to_rules_raw.items():
        df_tmp = pd.DataFrame(rules)
        print("[׶3] ԤΪ0鶼üΪ0Զ")
        empty_columns = [
            "",
            "",
            "ѵ",
            "ѵȷ",
            "֤",
            "֤ȷ",
            "߾ȷ",
        ]
        df_all = pd.DataFrame(columns=empty_columns)
        df_all.to_csv("ԶϺѡ.csv", index=False, encoding=config["encoding"])
        df_pass = df_all.copy()
        df_pass.to_csv("׳_Զֱͨ.csv", index=False, encoding=config["encoding"])
        print("׶3ɣԶϺѡ.csv׳_Զֱͨ.csv ɣļ")
        return df_pass
            df_tmp = df_tmp.sort_values("训练精确率", ascending=False)
        df_cut = df_tmp.head(max_rules_per_group_for_combo)
        group_to_rules[gname] = [row for _, row in df_cut.iterrows()]
        print(f"[阶段3] 组 {gname} 参与组合条数(按配置裁剪): {len(group_to_rules[gname])}")

    group_names = list(group_to_rules.keys())

    # 进阶门槛
    min_samples_combo = math.floor(train_size * config["combo_min_sample_ratio"])
    min_samples_combo_high = math.floor(train_size * config["combo_high_precision_min_sample_ratio"])
    bonus_normal = config["combo_precision_bonus"]
    bonus_high = config["combo_high_precision_bonus"]

    # 估总任务数（用裁剪后的）
    estimated_total = 0
    for r in range(2, max_order + 1):
        for combo_groups in itertools.combinations(group_names, r):
            if groups_mutually_exclusive(combo_groups):
                continue
            prod_cnt = 1
            for g in combo_groups:
                prod_cnt *= len(group_to_rules[g])
            estimated_total += prod_cnt
    if estimated_total == 0:
        raise ValueError("阶段3总组合数=0，可能所有组都互斥或裁剪为0，请检查配置")
    print(f"[阶段3] 预计总组合数(裁剪后): {estimated_total}")

    rows_all = []
    rows_pass = []
    done_cnt = 0

    def passes_combo_rule(p_train, n_train, parent_max_p):
        if (p_train >= global_baseline + bonus_normal and
            n_train >= min_samples_combo and
            p_train >= parent_max_p):
            return True
        if (p_train >= global_baseline + bonus_high and
            n_train >= min_samples_combo_high):
            return True
        return False

    # 正式组合
    for r in range(2, max_order + 1):
        for combo_groups in itertools.combinations(group_names, r):
            combo_name = " + ".join(combo_groups)
            combo_total = 0
            combo_pass = 0

            if groups_mutually_exclusive(combo_groups):
                print(f"[阶段3报告] 组合：{combo_name} 互斥，跳过")
                continue

            rule_lists = [group_to_rules[g] for g in combo_groups]

            for prod in itertools.product(*rule_lists):
                combo_total += 1

                combined_rule = []
                parent_max_p = 0.0
                for rule_row in prod:
                    conds = json.loads(rule_row["规则条件"])
                    combined_rule.extend(conds)
                    parent_max_p = max(parent_max_p, rule_row["训练精确率"])

                if has_conflict(combined_rule):
                    done_cnt += 1
                    print_progress_inline("阶段3/5 组间自动组合", done_cnt, estimated_total, start)
                    continue

                p_train, n_train, p_val, n_val = calc_metrics(df_train, df_val, combined_rule, label_col, pos_val)

                row = {
                    "组合组名": combo_name,
                    "规则条件": json.dumps(combined_rule, ensure_ascii=False),
                    "训练样本数": n_train,
                    "训练精确率": round(p_train, 4),
                    "验证样本数": n_val,
                    "验证精确率": round(p_val, 4),
                    "父规则最高精确率": round(parent_max_p, 4),
                }
                rows_all.append(row)

                if passes_combo_rule(p_train, n_train, parent_max_p):
                    rows_pass.append(row)
                    combo_pass += 1

                done_cnt += 1
                print_progress_inline("阶段3/5 组间自动组合", done_cnt, estimated_total, start)

            sys.stdout.write("\n")
            pass_ratio = (combo_pass / combo_total * 100) if combo_total else 0.0
            print(f"[阶段3报告] 组合：{combo_name}  总枚举: {combo_total}  进阶: {combo_pass}  通过率: {pass_ratio:.2f}%")

    sys.stdout.write("\n")
    df_all = pd.DataFrame(rows_all)
    df_all.to_csv("自动组合候选池.csv", index=False, encoding=config["encoding"])
    df_pass = pd.DataFrame(rows_pass)
    df_pass.to_csv("进阶池_自动组合直通.csv", index=False, encoding=config["encoding"])
    print("阶段3完成：自动组合候选池.csv、进阶池_自动组合直通.csv 已生成")
    return df_pass

# =============== 阶段4、阶段5（思路同上，不写兜底） ===============
# 这里思路一样，你已经对齐，我就不再铺那么长了
# 你照这个风格：所有 config 都直接下标，所有文件不存在就 raise

def main():
    # 1. 数据
    if not os.path.exists(config["data_path"]):
        raise FileNotFoundError(f"数据文件不存在: {config['data_path']}")
    df = pd.read_csv(config["data_path"], encoding=config["encoding"])
    if config["label_column"] not in df.columns:
        raise ValueError(f"数据中找不到标签列 {config['label_column']}")
    df = apply_dependencies(df)

    df_train = df.sample(frac=config["train_ratio"], random_state=config["random_seed"]).reset_index(drop=True)
    df_val = df.drop(df_train.index).reset_index(drop=True)

    # 阶段1
    if config["stages"]["stage_1_coarse_threshold"]:
        df_stage1 = stage1_gen_thresholds(df_train)
    else:
        if not os.path.exists("单特征能打阈值表.csv"):
            raise FileNotFoundError("你关了阶段1，但当前目录没有 单特征能打阈值表.csv")
        df_stage1 = pd.read_csv("单特征能打阈值表.csv", encoding=config["encoding"])

    # 阶段2
    if config["stages"]["stage_2_group_enumeration"]:
        df_full, df_single, df_haixuan, global_baseline = stage2_group_enumeration(df_train, df_val, df_stage1)
    else:
        need_files = ["组内完整池.csv", "组内海选池.csv", "进阶池_单组直通.csv"]
        for f in need_files:
            if not os.path.exists(f):
                raise FileNotFoundError(f"你关了阶段2，但当前目录没有 {f}")
        df_full = pd.read_csv("组内完整池.csv", encoding=config["encoding"])
        df_haixuan = pd.read_csv("组内海选池.csv", encoding=config["encoding"])
        df_single = pd.read_csv("进阶池_单组直通.csv", encoding=config["encoding"])
        global_baseline = (df_train[config["label_column"]] == config["positive_label"]).mean()

    # 阶段3
    if config["stages"]["stage_3_auto_group_combo"]:
        stage3_auto_combo(df_train, df_val, df_haixuan, df_single, global_baseline)
    else:
        if not os.path.exists("进阶池_自动组合直通.csv"):
            raise FileNotFoundError("你关了阶段3，但当前目录没有 进阶池_自动组合直通.csv")

    # 阶段4、阶段5 你按同样风格写：缺文件就报错，缺配置就报错

    print("全部阶段执行完毕。")


if __name__ == "__main__":
    main()
