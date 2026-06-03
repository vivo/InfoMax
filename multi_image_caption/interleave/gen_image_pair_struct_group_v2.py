import os
import json
import json5
import numpy as np
import faiss
import re
import time
from collections import defaultdict
from sentence_transformers import SentenceTransformer
import re, json, json5
import random
from collections import Counter

# 流程：
# VLM提取结构化信息: 类型主题、方向领域、语义细类、核心对象、核心概念、功能或角色、可区分关键信息、低价值表面信息
# 结构化信息向量化：
# 先用“强相似字段”的 embedding 做语义分桶 / 粗召回（sim>0.9）
# 再在桶内用“弱相似字段”的 embedding，刻意挑选“中等相似度”的样本(sim:0.4-0.6)
# 从而得到“语义相关但信息不重复”的图片对。

# 分批 embedding（避免内存爆掉）
# FAISS HNSW 索引（百万级向量快速 top-k 搜索）
# 全局 greedy_unique_pairing
# threshold / max_threshold 控制 pair 质量
# cross/self-pair 统计 + JSONL 输出

# =========================
# 1. 读取 captions
# =========================
def extract_json_from_markdown(struct_str):
    """
    从 markdown 代码块中提取 JSON 并解析成字典
    兼容 LaTeX 公式中的反斜杠
    """
    struct_str = struct_str.strip()

    # 尝试匹配第一个 ```json ... ``` 或 {...}
    json_match = re.search(r'```json\s*(\{.*?\})\s*```', struct_str, re.DOTALL)
    if json_match:
        struct_str = json_match.group(1)
    else:
        # 如果没有 ```json 包裹，尝试提取开头的 { ... } 块
        brace_match = re.search(r'(\{.*\})', struct_str, re.DOTALL)
        if brace_match:
            struct_str = brace_match.group(1)
        else:
            print(f"[ERROR] No JSON found in markdown:{struct_str}")
            return {}

    # 关键新增：把字符串 parse 成 dict
    try:
        obj = json.loads(struct_str)
    except json.JSONDecodeError:
        try:
            obj = json5.loads(struct_str)
        except Exception:
            print(f"[ERROR] No JSON found in markdown:{struct_str}")
            return {}
    return obj


def load_structs_from_jsonl(jsonl_path):
    structs = []
    meta = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            data = json.loads(line)
            target_content = "struct" if data.get("structs") else "caption"
            for cap_idx, c in enumerate(data.get(target_content + "s", [])):
                struct_str = c.get(target_content, "").strip()
                struct = extract_json_from_markdown(struct_str)
                c_id = c.get('id')

                if not isinstance(struct, dict) or struct is None:
                    print(f"[WARN] struct parse failed or empty for id: {c_id}, will use empty dict")
                    struct = {}  # 保证空也能加入，后面会构成self-pair

                structs.append(struct)
                img_path = data['images'][cap_idx]['path']
                img_id = data['images'][cap_idx]['id']
                assert img_id == c_id
                meta.append({
                    "jsonl_path": jsonl_path,
                    "line_index": line_idx,
                    "image_path": img_path,
                    "img_id": img_id,
                    "struct_index": cap_idx,
                    "struct": struct,
                    "lang": data.get("language", {}).get(c_id, "")
                })
    return structs, meta


# =========================
# build_or_load_embeddings
# =========================
def build_or_load_embeddings(structs_meta, field_name, model, save_path, batch_size=128):
    """
    structs_meta: list of dict，每条 dict包含 field_name 对应文本
    field_name: 'strong_field_text' 或 'weak_field_text'
    """
    texts = [m[field_name] for m in structs_meta]
    n = len(texts)

    # 1 尝试加载已有 embedding 文件
    if os.path.exists(save_path):
        try:
            embeddings = np.load(save_path, allow_pickle=False)
            if embeddings.shape[0] == n:
                print(f"[OK] Loaded {field_name} embeddings from {save_path}, shape={embeddings.shape}")
                return embeddings
            else:
                print(f"[WARN] {field_name} embeddings size mismatch ({embeddings.shape[0]} vs {n}), rebuilding...")
        except Exception as e:
            print(f"[WARN] Failed to load {field_name} embeddings ({e}), rebuilding...")

    # 2 文件不存在或数量不匹配 → 调用 embed_fields_and_save 生成
    print(f"[INFO] Building {field_name} embeddings from scratch...")
    embeddings_list = []
    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        emb_batch = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
        embeddings_list.append(emb_batch)
        print(f"[{field_name.upper()}] Embedded {i + len(batch)}/{n} structs")
    embeddings = np.vstack(embeddings_list)
    np.save(save_path, embeddings)
    print(f"[{field_name.upper()}] Saved embeddings to {save_path}")
    return embeddings


# =========================
# 3. 构建 HNSW FAISS 索引
# =========================
def build_hnsw_index(embeddings, efConstruction=200, efSearch=32, M=32):
    dim = embeddings.shape[1]
    index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)  # M：每个节点在图中最多连接的邻居数
    # IndexHNSWFlat(dim, M) 默认是求两个向量的L2距离，L2 距离越小 → cosine 越大 → 语义越相似，是相反的概念；
    # 加上faiss.METRIC_INNER_PRODUCT 计算的是向量内积
    index.hnsw.efConstruction = efConstruction  # 控制 索引构建阶段的搜索宽度
    index.hnsw.efSearch = efSearch  # 查询时的搜索宽度，直接控制召回率
    index.add(embeddings)
    print(f"Built HNSW index with {embeddings.shape[0]} vectors, dim={dim}")
    return index


def build_candidate_pairs_strong_then_weak(
        structs_meta,
        strong_embeddings,
        weak_embeddings,
        top_k=50,
        threshold_strong=0.8,
        weak_min=0.4,
        weak_max=0.8
):
    """
    先用 strong embedding 粗召回 top_k，再在候选里用 weak embedding 筛选中等相似
    """
    n = len(strong_embeddings)
    index = build_hnsw_index(strong_embeddings)
    scores, indices = index.search(strong_embeddings, top_k + 1)

    pairs = []
    for i in range(n):
        for score, j in zip(scores[i], indices[i]):
            if i >= j:
                continue

            # 语言过滤
            # if structs_meta[i]["lang"] != structs_meta[j]["lang"]:
            #     continue

            # 先算 weak / event（避免重复算）
            weak_sim = np.dot(weak_embeddings[i], weak_embeddings[j])  # cosine 已 normalize
            # event_sim = np.dot(event_embeddings[i], event_embeddings[j])

            # # ---------- 方案 A：强相似 + 弱相似 ----------
            # cond_strong_weak = (
            #         score >= threshold_strong and
            #         weak_min <= weak_sim <= weak_max
            # )
            #
            # # ---------- 方案 B：event 相似 ----------
            # cond_event = event_sim >= threshold_event
            #
            # # 两种方案并行，只要满足其一即可
            # if not (cond_strong_weak or cond_event):
            #     continue

            # 分类型判定
            match_type = None
            # ===============================
            # Type A：强语义分桶 + 弱语义拉差
            # ===============================
            if score >= threshold_strong:
                # 强相似成立 → 禁止 event 兜底
                if weak_min <= weak_sim <= weak_max:
                    match_type = "semantic_bucket"
                else:
                    continue  # 同构实例 or 无信息差异，直接丢掉

            # ===============================
            # Type B：事件框架匹配（FrameNet）
            # ===============================
            # else:
            #     # 只有在“强相似不高”时，才允许事件匹配
            #     if event_sim >= EVENT_MIN:
            #         match_type = "event_frame"
            #     else:
            #         continue

            # else:
            #     # 只有在强相似不高时，才用事件匹配
            #     matched = False
            #     for evt_a in structs_meta[i].get('strict_events', []):
            #         for evt_b in structs_meta[j].get('strict_events', []):
            #             if evt_a == evt_b:  # 类型+角色完全一致
            #                 match_type = "event_struct_strict"
            #                 matched = True
            #                 break
            #         if matched:
            #             break
            #     if not matched:
            #         continue

            else:
                continue
            #     if event_sim >= threshold_event:
            #         # if is_event_match_rouge_loose(structs_meta[i]['strict_events'], structs_meta[j]['strict_events']):
            #         match_type = "event_struct"
            #     else:
            #         continue

            pairs.append({
                "i": i,
                "j": j,
                "strong_sim": float(score),
                "weak_sim": float(weak_sim),
                # "event_sim": float(event_sim),
                "meta_a": structs_meta[i],
                "meta_b": structs_meta[j],
                "matched_by": match_type
            })

    return pairs


# =========================
# 5a. greedy 唯一配对（考虑 strong + weak 相似度排序）
# =========================
def greedy_unique_grouping_strong_weak(
        structs_meta,
        candidate_pairs,
        min_group_size=2,
        max_group_size=4,
        weak_min=0.4,
        weak_max=0.6
):
    """
    greedy 构造可变 size 的 semantic group
    - group size ∈ [min_group_size, max_group_size]
    - 每个样本最多属于一个 group
    - strong 控 anchor
    - weak 控组内多样性
    """
    n = len(structs_meta)

    # 构建邻接表
    neighbors = defaultdict(list)
    for item in candidate_pairs:
        i, j = item["i"], item["j"]
        neighbors[i].append(item)
        neighbors[j].append(item)

    # 排序：strong 优先，weak 靠近中值优先
    for i in neighbors:
        def score(x):
            if x["matched_by"] == "semantic_bucket":
                return (1, x["strong_sim"], -abs(x["weak_sim"] - 0.5))
            else:
                return (0,)
        neighbors[i].sort(key=score, reverse=True)

    used = set()
    groups = []

    for anchor in range(n):
        if anchor in used:
            continue

        # 🎯 为这个 group 确定一个目标 size
        target_size = random.randint(min_group_size, max_group_size)

        group = [anchor]
        used.add(anchor)

        for item in neighbors.get(anchor, []):
            if len(group) >= target_size:
                break

            j = item["j"] if item["i"] == anchor else item["i"]
            if j in used:
                continue

            # ===== weak 多样性检查 =====
            if not (weak_min <= item["weak_sim"] <= weak_max):
                continue

            group.append(j)
            used.add(j)

        groups.append({
            "group": group,
            "size": len(group),
            "target_size": target_size,
            "is_singleton": len(group) == 1,
            "meta": [structs_meta[idx] for idx in group]
        })

    return groups


# =========================
# 6. JSONL 保存
# =========================
def to_py(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {k: to_py(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_py(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    else:
        return obj


def save_jsonl(pairs, save_path):
    with open(save_path, "w", encoding="utf-8") as fw:
        for item in pairs:
            fw.write(json.dumps(to_py(item), ensure_ascii=False) + "\n")


def extract_num(f):
    match = re.search(r'(\d+).jsonl', f)
    return int(match.group(1)) if match else -1


def iter_jsonl_batches(jsonl_folder, files_per_batch=5):
    files = [f for f in os.listdir(jsonl_folder) if f.endswith(".jsonl")]
    # files = [
    # # "0.jsonl", "1.jsonl", "2.jsonl", "3.jsonl", "4.jsonl", "5.jsonl", "6.jsonl", "7.jsonl", "8.jsonl", "9.jsonl",
    # # "10.jsonl", "11.jsonl", "12.jsonl", "13.jsonl", "14.jsonl", "15.jsonl", "16.jsonl", "17.jsonl", "18.jsonl", "19.jsonl",
    # # "20.jsonl", "21.jsonl", "22.jsonl", "23.jsonl", "24.jsonl", "25.jsonl", "26.jsonl", "27.jsonl", "28.jsonl", "29.jsonl",
    # # "30.jsonl", "31.jsonl", "32.jsonl", "33.jsonl", "34.jsonl", "35.jsonl", "36.jsonl", "37.jsonl", "38.jsonl", "39.jsonl",
    # # "40.jsonl", "41.jsonl", "42.jsonl", "43.jsonl", "44.jsonl", "45.jsonl", "46.jsonl", "47.jsonl", "48.jsonl", "49.jsonl",
    # ]
    # files = [f for f in os.listdir(jsonl_folder) if f == "0.jsonl"]
    files = sorted(files, key=lambda x: extract_num(x))

    for i in range(0, len(files), files_per_batch):
        yield files[i:i + files_per_batch]


# =========================
# main pipeline 示例
# =========================
def main_batchwise(
        jsonl_folder,
        zh_model_path,
        save_root,
        files_per_batch=5,
        threshold_strong=0.9,
        weak_min=0.4,
        weak_max=0.6,
        top_k=5000,
        batch_size=512,
        min_group_size=3,
        max_group_size=6,
):
    zh_model = SentenceTransformer(zh_model_path)
    # en_model = SentenceTransformer(en_model_path)

    for batch_idx, batch_files in enumerate(
            iter_jsonl_batches(jsonl_folder, files_per_batch)
    ):
        print(f"\n========== Batch {batch_idx} ==========")
        print("Files:", batch_files)

        all_structs = []
        all_meta = []

        for fname in batch_files:
            fpath = os.path.join(jsonl_folder, fname)
            structs, meta = load_structs_from_jsonl(fpath)
            all_structs.extend(structs)
            all_meta.extend(meta)

        print(f"[Batch {batch_idx}] Total structs: {len(all_meta)}")

        # 2. 构建强弱字段
        for m in all_meta:
            struct = m['struct']
            # if m['lang'] == "英文":
            #     hierarchical_semantic = struct.get('hierarchical_semantic_information', {})
            #     strong_field = f"{hierarchical_semantic.get('type_theme', '')} / {hierarchical_semantic.get('domain_direction', '')}"  # 强相似字段
            #     weak_field = f"{hierarchical_semantic.get('semantic_subcategory', '')} {' '.join(hierarchical_semantic.get('core_objects', []))} {' '.join(hierarchical_semantic.get('core_concepts', []))}"  # 弱相似字段
            #     m['strong_field_text'] = strong_field
            #     m['weak_field_text'] = weak_field
            # else:
            hierarchical_semantic = struct.get('层级语义信息', {})
            strong_field = f"{hierarchical_semantic.get('类型主题', '')} / {hierarchical_semantic.get('方向领域', '')}"  # 强相似字段
            weak_field = f"{hierarchical_semantic.get('语义细类', '')} {' '.join(hierarchical_semantic.get('核心对象', []))} {' '.join(hierarchical_semantic.get('核心概念', []))}"  # 弱相似字段
            m['strong_field_text'] = strong_field
            m['weak_field_text'] = weak_field

            # m['event_potential'] = ' '.join(event_struct.get("潜在事件候选", []))
            # m['event_roles'] = event_struct.get("事件角色潜力", [])
            # m["event_role_groups"] = list(map_roles_to_groups(m["event_roles"]))
            # 将每个事件类型 + 角色组合拼成一个 tuple list
            # strict_events = []
            # for ev in event_struct:
            #     event_type = ev.get("事件类型", "")
            #     roles = tuple(sorted(ev.get("承担角色", [])))  # 排序保证顺序一致
            #     strict_events.append((event_type, roles))
            # m['strict_events'] = strict_events  # 用于后续严格匹配
            # 使用strict_events匹配的没啥关系，而且只有100多对

            # m['event_potential'] = " / ".join(ev.get("事件类型", "") for ev in event_struct)
            # print(f"event_potential: {m['event_potential']}")
            # 匹配出来的和层级信息匹配出来的有些重复

        strong_emb_save = f"{save_root}/embeddings/strong_emb_batch{batch_idx}.npy"
        weak_emb_save = f"{save_root}/embeddings/weak_emb_batch{batch_idx}.npy"
        save_path = f"{save_root}/group/batch{batch_idx}.jsonl"
        os.makedirs(f"{save_root}/group", exist_ok=True)

        # 3. embedding
        strong_embeddings = build_or_load_embeddings(all_meta, "strong_field_text", zh_model, strong_emb_save,
                                                     batch_size)
        weak_embeddings = build_or_load_embeddings(all_meta, "weak_field_text", zh_model, weak_emb_save, batch_size)
        # event_embeddings = build_or_load_embeddings(all_meta, "event_potential", model, event_emb_save, batch_size)  # "strict_events"

        # 4. 构建 candidate pairs
        candidate_pairs = build_candidate_pairs_strong_then_weak(
            all_meta, strong_embeddings, weak_embeddings,
            top_k=top_k, threshold_strong=threshold_strong, weak_min=weak_min, weak_max=weak_max
        )

        # ===== 额外：只保存事件匹配的 pairs =====
        # event_only_pairs = [p for p in candidate_pairs if p.get("matched_by") == "event_struct"]
        #
        # event_save_path = save_path.replace(".jsonl", "_event_only.jsonl")
        # save_jsonl(event_only_pairs, event_save_path)
        # print(f"[INFO] Saved event-only pairs to {event_save_path}")

        # 5. greedy 唯一配对
        # final_pairs = greedy_unique_pairing_strong_weak(all_meta, candidate_pairs)
        #
        # # 6. 保存 JSONL
        # save_jsonl(final_pairs, save_path)

        groups = greedy_unique_grouping_strong_weak(
            all_meta,
            candidate_pairs,
            min_group_size=min_group_size,
            max_group_size=max_group_size,  # 闭区间
            weak_min=weak_min,
            weak_max=weak_max
        )

        group_save_path = save_path.replace(".jsonl", f"_group.jsonl")
        save_jsonl(groups, group_save_path)
        print(f"Saved JSONL to {group_save_path}")

        # ===== 统计 group size 分布 =====

        group_size_dist = Counter(len(g["group"]) for g in groups)

        print("[STATS] Group size distribution:")
        for size in sorted(group_size_dist):
            print(f"  size={size}: {group_size_dist[size]}")

        # ===== 额外：只保存self_pair为False的 =====
        # only_pairs = [p for p in groups if not p.get("self_pair")]

        # pair_save_path = save_path.replace(".jsonl", "_pair.jsonl")
        # save_jsonl(only_pairs, pair_save_path)
        # print(f"[INFO] Saved pairs to {pair_save_path}")

        # 6. 统计
        # cross_count = 0
        # self_count = 0
        # semantic_count = 0
        # event_count = 0
        # for p in final_pairs:
        #     if p.get("self_pair"):
        #         self_count += 1
        #     else:
        #         cross_count += 1
        #         if p.get("matched_by") == "semantic_bucket":
        #             semantic_count += 1
        #         elif p.get("matched_by") == "event_struct":
        #             event_count += 1
        #
        # print(f"Final pairs: {len(final_pairs)}")
        # print(f"Cross pairs: {cross_count}, Self pairs: {self_count}")
        # print(f"Semantic_count: {semantic_count}, Event_count: {event_count}(未开启event 匹配)")


def format_duration(seconds):
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{days}天 {hours}小时 {minutes}分钟 {seconds}秒"


if __name__ == "__main__":
    jsonl_folder = "/home/user/workspace/data/caption_to_vqa_20260109/100B/struct"
    # jsonl_folder = "/home/user/workspace/data/caption_pair_20260104/vlm_struct_interleave/struct"

    save_root = "/home/user/workspace/data/caption_to_vqa_20260109/100B"
    # save_root = "/home/user/workspace/data/caption_pair_20260104/vlm_struct_interleave"
    os.makedirs(save_root, exist_ok=True)
    # strong_emb_save = f"{save_root}/strong_emb_0126.npy"
    # weak_emb_save = f"{save_root}/weak_emb_0126.npy"

    emb_zh_model_path = "/home/user/workspace/model/bge/BAAI_bge-large-zh-v1.5/bge-large-zh-v1.5"
    # emb_en_model_path = "/home/user/workspace/model/bge/BAAI_bge-large-en-v1.5/BAAI_bge-large-en-v1.5"

    threshold_strong = 0.8  # 强相似字段粗召回阈值  # 上限
    weak_min = 0.4  # 弱相似字段中等相似下限
    weak_max = 0.6  # 弱相似字段中等相似上限
    top_k = 5000

    min_group_size = 3
    max_group_size = 6

    batch_size = 512
    files_pre_batch = 1
    lang_align = False
    # save_path = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pairs/strong0.9_weak_min0.4_max0.6_k5000_0129.jsonl"
    # 27w-->8.6w pair

    start_time = time.time()

    print(f"开始构建 pair...\n"
          f"参数："
          f"threshold_strong:{threshold_strong}\n"
          f"weak_min:{weak_min}\n"
          f"weak_max:{weak_max}\n"
          # f"threshold_event:{threshold_event}\n"
          f"top_k:{top_k}\n"
          f"min_group_size:{min_group_size}\n"
          f"max_group_size:{max_group_size}\n"
          f"batch_size:{batch_size}\n"
          f"files_pre_batch:{files_pre_batch}\n"
          f"lang_align:{lang_align}\n"

          f"路径："
          f"jsonl_folder:{jsonl_folder}\n"
          # f"strong_emb_save:{strong_emb_save}\n"
          # f"weak_emb_save:{weak_emb_save}\n"
          # f"event_emb_save:{event_emb_save}\n"
          f"save_root:{save_root}\n"
          f"emb_zh_model_path:{emb_zh_model_path}\n"
          )

    main_batchwise(
        jsonl_folder=jsonl_folder,
        zh_model_path=emb_zh_model_path,
        save_root=save_root,
        files_per_batch=files_pre_batch,
        threshold_strong=threshold_strong,
        weak_min=weak_min,
        weak_max=weak_max,
        top_k=top_k,
        batch_size=batch_size,
        min_group_size=min_group_size,
        max_group_size=max_group_size,
    )

    end_time = time.time()
    print(f"[INFO] 完成，用时 {format_duration(end_time - start_time)}")