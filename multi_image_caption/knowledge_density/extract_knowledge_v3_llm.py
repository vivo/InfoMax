import os
import multiprocessing
import argparse
import json
import hashlib

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from tqdm import tqdm
from qwen_vl_utils import process_vision_info

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
multiprocessing.set_start_method("spawn", force=True)

# =========================
# Prompt
# =========================
def build_knowledge_prompt(caption: str):
    return f"""
你是一个严格的文本知识抽取专家。

任务：
你将得到一段给定文本（图片描述或多轮问答）。请严格只从这段文本中提取信息，不能添加任何文本中没有的内容，不能根据图片进行推测，不能使用你的背景知识。
提取两类知识：Fact（事实）和 Abstract（抽象信息）。

定义说明：
**Fact（事实）**：
- 文本中明确描述的客观信息，可以直接验证的内容
- 包括：物体的存在、属性（颜色、大小、位置）、动作、数量、关系等
- 特点是：具体、客观、可直接观察
- 示例："猫是黑色的"、"猫坐在窗台上"、"窗外有阳光"

**Abstract（抽象信息）**：
- 文本中明确表达的主观感受、情感、氛围、评价或背景信息
- 包括：情绪状态（放松、开心）、氛围（温馨、宁静）、评价（漂亮、舒适）、推测（可能是...）、目的（适合...）
- 特点是：抽象、主观、需要理解语境
- 示例："猫看起来很放松"、"给人一种温馨舒适的感觉"、"可能是住宅"

规则：
1. Fact（事实）：
   - 必须是文本中**明确表述**的内容，不能有任何推测
   - 不能包含文本中没有提及的颜色、物体、场景等
   - 每条 Fact 输出 JSON 对象，包含：
       - "fact" : 原子事实（简短描述）
       - "level": "L1"

2. Abstract（抽象信息）：
   - 必须是文本中**明确表达**的抽象感受、评价或背景信息
   - 不能添加文本中没有的情感、氛围描述，切记不要是你自己推测的抽象信息，一定要是来源于文本本身的信息
   - 输出为字符串列表，每条为一句简短描述

⚠️ 重要限制：
- 如果文本中没有提到某个属性（如颜色、形状、位置），不要添加
- 不要根据图片进行视觉推测
- 不要添加你的常识知识
- 只提取文本中**直接出现**的内容

格式要求：
- 仅输出 JSON，不要输出任何解释
- JSON 必须包含两个键："Fact" 和 "Abstract"
- 如果没有 Fact 或 Abstract，输出空列表

示例1：
文本: "一只黑色的猫坐在窗台上，窗外阳光明媚。猫看起来很放松。"

输出：
{{
  "Fact": [
    {{"fact": "猫是黑色的", "level": "L1"}},
    {{"fact": "猫坐在窗台上", "level": "L1"}},
    {{"fact": "窗外阳光明媚", "level": "L1"}}
  ],
  "Abstract": [
    "猫看起来很放松"
  ]
}}

示例2：
文本: "客厅里有沙发和茶几。"

输出：
{{
  "Fact": [
    {{"fact": "客厅里有沙发", "level": "L1"}},
    {{"fact": "客厅里有茶几", "level": "L1"}}
  ],
  "Abstract": []
}}

现在开始提取，请严格遵守规则：
文本:
{caption}
""".strip()

# =========================
# JSON 安全解析
# =========================
# def safe_json_parse(text):
#     try:
#         return json.loads(text)
#     except:
#         try:
#             start = text.find("{")
#             end = text.rfind("}") + 1
#             return json.loads(text[start:end])
#         except:
#             return {"Fact": [], "Abstract": []}

def safe_json_parse(text):
    try:
        parsed = json.loads(text)
    except:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            parsed = json.loads(text[start:end])
        except:
            parsed = text  # 保留原始文本

    # 如果解析结果不是字典，转换成字典
    if not isinstance(parsed, dict):
        # 如果是整数或字符串，放到 Fact 列表里
        parsed = {
            "Fact": [{"fact": str(parsed), "level": "L1"}],
            "Abstract": []
        }

    # 确保包含 Fact 和 Abstract
    parsed.setdefault("Fact", [])
    parsed.setdefault("Abstract", [])

    return parsed
# =========================
# Knowledge Extractor (Text-only)
# =========================
class KnowledgeExtractorText:

    def __init__(self, model_path, parallel_size=4, temperature=0.1, max_tokens=2048):
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=parallel_size,
            disable_mm_preprocessor_cache=True
        )
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    def build_input(self, caption):
        return {
            "prompt": build_knowledge_prompt(caption)
        }

    def batch_extract(self, batch_items):
        if not batch_items:
            return {}

        inputs = [{"prompt": self.build_input(item["caption"])["prompt"]} for item in batch_items]
        outputs = self.llm.generate(inputs, self.sampling_params)

        results = {}
        for item, out in zip(batch_items, outputs):
            text = out.outputs[0].text.strip()
            parsed = safe_json_parse(text)
            results[item["unique_id"]] = {
                "conversation_id": item["original_id"],
                "Fact": parsed.get("Fact", []),
                "Abstract": parsed.get("Abstract", [])
            }

        return results

# =========================
# 构建每条 record 的知识项（文本-only）
# =========================
# def build_knowledge_items(record):
#     items = []

#     if record.get("category") == "caption":
#         for conv in record.get("conversations", []):
#             if conv.get("from") != "gpt":
#                 continue
#             cid = conv.get("id")
#             caption = conv.get("value", "")
#             if caption:
#                 items.append({
#                     "conversation_id": cid,
#                     "caption": caption
#                 })

#     elif record.get("category") == "vqa":
#         conv_map = {}
#         for conv in record.get("conversations", []):
#             conv_map.setdefault(conv["id"], []).append(conv)

#         for conv_id, convs in conv_map.items():
#             combined_text = " ".join(c.get("value", "").strip() for c in convs).strip()
#             if combined_text:
#                 items.append({
#                     "conversation_id": conv_id,
#                     "caption": combined_text
#                 })

#     return items

# =========================
# 构建每条 record 的知识项（文本-only）
# =========================
def build_knowledge_items(record):
    items = []

    if record.get("category") == "caption":
        for conv in record.get("conversations", []):
            if conv.get("from") != "gpt":
                continue
            cid = conv.get("id")
            caption = conv.get("value", "")
            if caption:
                items.append({
                    "conversation_id": cid,
                    "caption": caption
                })

    elif record.get("category") == "vqa":
        conv_map = {}
        for conv in record.get("conversations", []):
            conv_map.setdefault(conv["id"], []).append(conv)

        for conv_id, convs in conv_map.items():
            combined_text = " ".join(c.get("value", "").strip() for c in convs).strip()
            if combined_text:
                items.append({
                    "conversation_id": conv_id,
                    "caption": combined_text
                })

    elif record.get("category") == "interleave":
        # interleave 数据中，同一个 id 对应一段文本，可能关联多张图片
        conv_map = {}
        for conv in record.get("conversations", []):
            conv_map.setdefault(conv["id"], []).append(conv)

        for conv_id, convs in conv_map.items():
            # 拼接同一个 id 下的所有 GPT 输出文本
            combined_text = " ".join(
                c.get("value", "").replace("<image>", "").strip() for c in convs if c.get("from") == "gpt"
            ).strip()
            if combined_text:
                items.append({
                    "conversation_id": conv_id,
                    "caption": combined_text
                })

    return items

# =========================
# 主流程
# =========================
def count_done_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def extract_knowledge_batch(input_jsonl, save_path, start_line=None, batch_size=16):

    done_lines = count_done_lines(save_path)
    if start_line is not None:
        done_lines = start_line

    print(f"[Resume] 已完成 {done_lines} 行，将从第 {done_lines} 行继续")

    extractor = KnowledgeExtractorText(MODEL_PATH)
    out = open(save_path, "a", encoding="utf-8")

    batch_records = []
    batch_conversations = []
    conv_to_record_map = []

    with open(input_jsonl, "r", encoding="utf-8") as f, tqdm(f) as pbar:
        for global_idx, line in enumerate(pbar):
            if global_idx < done_lines:
                continue
            if not line.strip():
                continue

            record = json.loads(line)
            knowledge_items = build_knowledge_items(record)

            if not knowledge_items:
                record["knowledge"] = []
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            rec_batch_idx = len(batch_records)
            batch_records.append(record)

            for local_idx, item in enumerate(knowledge_items):
                unique_id = f"{global_idx:08d}_{local_idx:04d}_{item['conversation_id']}"
                batch_conversations.append({
                    "unique_id": unique_id,
                    "original_id": item["conversation_id"],
                    "caption": item["caption"]
                })
                conv_to_record_map.append((rec_batch_idx, unique_id))

            if len(batch_records) >= batch_size:
                _process_batch(extractor, batch_records, batch_conversations, conv_to_record_map, out)
                batch_records.clear()
                batch_conversations.clear()
                conv_to_record_map.clear()

    if batch_records:
        _process_batch(extractor, batch_records, batch_conversations, conv_to_record_map, out)

    out.close()
    print("知识抽取完成:", save_path)

def _process_batch(extractor, batch_records, batch_conversations, conv_to_record_map, out_file):

    if not batch_conversations:
        return

    batch_results = extractor.batch_extract(batch_conversations)

    for rec in batch_records:
        rec["knowledge"] = []

    for rec_idx, unique_id in conv_to_record_map:
        record = batch_records[rec_idx]
        result = batch_results.get(unique_id)
        record["knowledge"].append(result)

    for rec in batch_records:
        out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

# =========================
# CLI
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--save_path", required=True)
    args = parser.parse_args()

    # MODEL_PATH = "/home/user/models/models/Qwen/Qwen2.5-VL-32B-Instruct"
    MODEL_PATH = "/home/user/data/model/Qwen2.5-32B-Instruct"

    extract_knowledge_batch(
        input_jsonl=args.input_jsonl,
        save_path=args.save_path,
        batch_size=64
    )

    # 只提取文本，不判断true/false