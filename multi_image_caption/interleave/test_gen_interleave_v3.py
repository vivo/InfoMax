import os
import multiprocessing
import argparse

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
multiprocessing.set_start_method("spawn", force=True)

from openai import OpenAI
import json
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from glob import glob
from tqdm import tqdm
from qwen_vl_utils import process_vision_info
import re
import random
from test_gen_interleave_prompt import zh_caption_prompt_single, en_caption_prompt_single, zh_interleave_prompt_v5, en_interleave_prompt_v5 
# from test_gen_interleave_prompt import zh_interleave_prompt_v5, en_interleave_prompt_v5

# def is_valid_image(image_path):
#     try:
#         img = Image.open(image_path)
#         img.verify()  # 初步检查

#         # 再次打开（verify 会关闭文件）
#         img = Image.open(image_path)

#         # ==== 关键：清除 EXIF，避免 VLLM 在 getexif() 崩溃 ====
#         data = list(img.getdata())
#         img_no_exif = Image.new(img.mode, img.size)
#         img_no_exif.putdata(data)
#         img_no_exif.save(image_path)  # 覆盖原图（安全）
#         # =======================================================

#         return True
#     except Exception as e:
#         print(f"[坏图] {image_path} | {e}")
#         return False

import hashlib

CLEAN_DIR = "/home/user/workspace/codes/Caption_to_VQA/c2v_20251124/data/qwen_clean_png"  # 或 /tmp，避免写原目录
os.makedirs(CLEAN_DIR, exist_ok=True)


def safe_image_path(path):
    try:
        with Image.open(path) as img:
            img.load()

        # 用哈希保证路径唯一 & 不在原目录写
        h = hashlib.md5(path.encode()).hexdigest()
        clean_path = os.path.join(CLEAN_DIR, h + ".png")

        # 若已经存在，直接复用（避免重复写）
        if os.path.exists(clean_path):
            return clean_path

        # 写入干净 PNG
        with Image.open(path) as img:
            img = img.convert("RGB")  # 确保 PNG 可存储
            data = list(img.getdata())
            img_no_exif = Image.new("RGB", img.size)
            img_no_exif.putdata(data)
            img_no_exif.save(clean_path, "PNG")

        return clean_path

    except Exception as e:
        print(f"[坏图] {path} : {e}")
        return None
    # VLLM 的多模态哈希器对任意格式都试图读取 EXIF，导致非标准 EXIF 直接崩溃
    # PNG 通常不包含 EXIF → PIL.getexif() 会返回空 EXIF → VLLM 不会处理 EXIF，不会崩。
    # JPEG 通常有 EXIF，但有些 JPEG EXIF 不规范 → PIL.getexif() 在 non-standard 的 EXIF 上会抛出异常 → VLLM 又不会 try/except  → worker 直接 crash（你现在遇到的正是这个问题）
    # 所有图片强制转换为 PNG + 清除 EXIF”，这样可以让所有图都变成：无 EXIF、格式稳定、PIL 能读、VLLM 不会尝试 decode EXIF、VLLM 多模态 hashing 稳定


# =========================
# 多模态输入（pair）
# =========================
def build_multimodal_input_single(processor, img, text_prompt):
    clean_img = safe_image_path(img)
    if clean_img is None or not os.path.exists(clean_img):
        print(f"[跳过] 图片处理失败: {img}")
        return {}

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": clean_img, "name": f"Image_1"},
                {"type": "text", "text": text_prompt}
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    try:
        image_inputs, _ = process_vision_info(messages, return_video_kwargs=False)
        return {
            "prompt": prompt,
            "multi_modal_data": {"image": image_inputs}
        }
    except Exception as e:
        print(f"[警告] single 图像解析失败: {e}")
        return {}


# def build_multimodal_input_pair(processor, img_a, img_b, text_prompt):
#     clean_a = safe_image_path(img_a)
#     clean_b = safe_image_path(img_b)
#     if clean_a is None or clean_b is None:
#         return {}

#     messages = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image", "image": clean_a},
#                 {"type": "image", "image": clean_b},
#                 {"type": "text", "text": text_prompt}
#             ]
#         }
#     ]

#     prompt = processor.apply_chat_template(
#         messages, tokenize=False, add_generation_prompt=True
#     )

#     try:
#         image_inputs, _ = process_vision_info(messages, return_video_kwargs=False)
#         return {
#             "prompt": prompt,
#             "multi_modal_data": {"image": image_inputs}
#         }
#     except Exception as e:
#         print(f"[警告] pair 图像解析失败: {e}")
#         return {}

def build_multimodal_input_multi(processor, img_paths, text_prompt):
    clean_imgs = []
    for p in img_paths:
        clean_p = safe_image_path(p)
        if clean_p is None or not os.path.exists(clean_p):
            print(f"[跳过] 图片处理失败: {p}")
            return {}
        clean_imgs.append(clean_p)

    # content = [{"type": "image", "image": p} for p in clean_imgs]
    content = []
    for i, img_path in enumerate(clean_imgs):
        content.append({
            "type": "image",
            "image": img_path,
            "name": f"Image_{i + 1}"
        })
    content.append({"type": "text", "text": text_prompt})

    messages = [{"role": "user", "content": content}]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    try:
        image_inputs, _ = process_vision_info(messages, return_video_kwargs=False)
        return {
            "prompt": prompt,
            "multi_modal_data": {"image": image_inputs}
        }
    except Exception as e:
        print(f"[警告] multi 图像解析失败: {e}")
        return {}


class InterleaveGenerator:
    """封装 interleave 推理"""

    def __init__(self, model_path, parallel_size=4, temperature=0.8, max_tokens=2048):
        self.processor = AutoProcessor.from_pretrained(model_path)
        # self.llm = LLM(model=model_path, tensor_parallel_size=parallel_size)
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=parallel_size,
            disable_mm_preprocessor_cache=True,
        )
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    def prompt(self, lang, low_value_info=None):
        low_value_text = ""
        val = random.random()
        # if low_value_info:
        # if val < 0.3:
        #     # if lang == "英文":
        #     low_value_text = (
        #             "\n-- The following are low-value, superficial details that should be avoided and must not be reflected in the caption:\n"
        #             + "、".join(low_value_info)
        #     )
        # else:
        #     low_value_text = (
        #             "\n-- 以下是应避免关注的低价值表面信息（不要在 caption 中体现）：\n"
        #             + "、".join(low_value_info)
        #     )

        # return zh_caption_prompt_pair_v4
        if val < 0.3:
            # if lang == "英文":
            return en_interleave_prompt_v5
        else:
            return zh_interleave_prompt_v5

    def prompt_single(self, lang, low_value_info=None):
        val = random.random()
        if val < 0.3:
            # if lang == "英文":
            return en_caption_prompt_single

        else:
            return zh_caption_prompt_single    #  使用interleave的prompt，会导致幻觉，比如不存在的占位符image_2、image_3


# def extract_low_value_info(meta):
#     """
#     从 meta 中安全提取「低价值表面信息」
#     """
#     try:
#         return meta.get("struct", {}) \
#                    .get("层级语义信息", {}) \
#                    .get("低价值表面信息", [])
#     except Exception:
#         return []

def extract_low_value_info_from_meta_list(meta_list):
    low = []
    for m in meta_list:
        low.extend(
            m.get("struct", {})
            .get("层级语义信息", {})
            .get("低价值表面信息", [])
        )
    return list(dict.fromkeys(low))


def disk_mapping(path):
    new_path = (
        path.replace("/home/user/data/images", "/home/user/data/public_data")
        .replace("/storage_c/", "/storage_c/")
        .replace("/storage_d/", "/storage_d/")
        .replace("/storage_e/", "/storage_e/")
        .replace("/storage_f/", "/storage_f/")
        .replace("/storage_g/", "/storage_g/")
        .replace("/storage_h/", "/storage_h/")
    )
    return new_path

def infer_group_lang(meta_list):
    langs = [m.get("lang", "中文") for m in meta_list]
    return max(set(langs), key=langs.count)

def gen_interleave_batch_group(generator, batch_inputs):
    inputs, mapping, results = [], [], []

    for item in batch_inputs:
        rec_idx = item["rec_idx"]
        meta_list = item["meta"]

        results.append({"rec_idx": rec_idx, "interleave": ""})
        res_idx = len(results) - 1

        img_paths = []
        for m in meta_list:
            p = disk_mapping(m["image_path"])
            if not os.path.exists(p):
                break
            img_paths.append(p)
        else:
            low_value_info = extract_low_value_info_from_meta_list(meta_list)
            lang = infer_group_lang(meta_list)

            if len(img_paths) == 1:
                prompt = generator.prompt_single(lang, low_value_info)
                mm_input = build_multimodal_input_single(
                    generator.processor, img_paths[0], prompt
                )
            else:
                prompt = generator.prompt(lang, low_value_info)
                mm_input = build_multimodal_input_multi(
                    generator.processor, img_paths, prompt
                )

            if mm_input:
                inputs.append(mm_input)
                mapping.append(res_idx)

                # ==============================
                # 🔥🔥🔥 DEBUG 打印 PROMPT 🔥🔥🔥
                # ==============================
                print("\n========== PROMPT DEBUG ==========")
                print(f"rec_idx = {rec_idx}")
                print("image_paths:")
                for p in img_paths:
                    print("  ", p)

                # print("\n----- RAW PROMPT TEXT -----")
                # print(prompt_text)

                print("\n----- FINAL CHAT TEMPLATE PROMPT -----")
                print(mm_input["prompt"][:200])
                print("======================================\n")

            continue

        print("[跳过] 图片缺失")

    if inputs:
        outputs = generator.llm.generate(inputs, generator.sampling_params)
        for idx, out in zip(mapping, outputs):
            results[idx]["interleave"] = out.outputs[0].text.strip()

    return results


# =========================
# 主流程
# =========================
def count_done_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def gen_interleave(input_jsonl, save_path, start_line=None, batch_size=32):    # interleave-7-2 180000
    done_lines = count_done_lines(save_path)
    if start_line is not None:
        done_lines = start_line
    print(f"[Resume] 已完成 {done_lines} 行，将从第 {done_lines} 行继续")

    generator = InterleaveGenerator(MODEL_PATH)
    out = open(save_path, "a", encoding="utf-8")

    batch_records = []
    batch_inputs = []

    with open(input_jsonl, "r", encoding="utf-8") as f, tqdm(f) as pbar:
        for rec_idx, line in enumerate(pbar):

            # 跳过已完成的行
            if rec_idx < done_lines:
                continue

            if not line.strip():
                continue

            record = json.loads(line)
            # if not record.get("self_pair", False):
            #     continue
            # print(f"record: {record}")
            batch_records.append((rec_idx, record))
            # batch_inputs.append({
            #     "rec_idx": rec_idx,
            #     "meta_a": record["meta_a"],
            #     "meta_b": record["meta_b"],
            #     "self_pair": record.get("self_pair", False),
            #     "lang": record.get("meta_a", {}).get("lang", "中文")
            # })
            batch_inputs.append({
                "rec_idx": rec_idx,
                "meta": record["meta"]
            })

            if len(batch_inputs) >= batch_size:
                batch_out = gen_interleave_batch_group(generator, batch_inputs)
                # batch_out = gen_caption_batch_pair(generator, batch_inputs)
                cap_map = {x["rec_idx"]: x["interleave"] for x in batch_out}

                for idx, rec in batch_records:
                    rec["interleave"] = cap_map.get(idx, "")
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")

                batch_records.clear()
                batch_inputs.clear()

    if batch_inputs:
        batch_out = gen_interleave_batch_group(generator, batch_inputs)
        # batch_out = gen_caption_batch_pair(generator, batch_inputs)
        cap_map = {x["rec_idx"]: x["interleave"] for x in batch_out}
        for idx, rec in batch_records:
            rec["interleave"] = cap_map.get(idx, "")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    out.close()
    print("完成，已保存：", save_path)


# =========================
# CLI
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--save_path", required=True)
    args = parser.parse_args()

    MODEL_PATH = "/home/user/models/models/Qwen/Qwen2.5-VL-32B-Instruct"

    gen_interleave(
        input_jsonl=args.input_jsonl,
        save_path=args.save_path,
        batch_size=4096
    )
