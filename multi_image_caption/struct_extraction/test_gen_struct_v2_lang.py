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
from test_gen_struct_prompt import zh_prompt_v7, en_prompt_v7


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
            img = img.convert("RGB")   # 确保 PNG 可存储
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

def build_multimodal_input(processor, image_path, text_prompt):
    # 先检测图像是否有效
    # try:
    #     img = Image.open(image_path)
    #     img.verify()  # 快速检查是否损坏
    # except Exception as e:
    #     print(f"[坏图] 无法打开图片：{image_path}，原因：{e}")
    #     return {}  # 返回空 dict，让上游跳过

    # if not is_valid_image(image_path):
    #     return {}

    # img = Image.open(image_path)
    clean_path = safe_image_path(image_path)
    if clean_path is None:
        return {}

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": clean_path},  
                {"type": "text", "text": text_prompt}
            ]
        }
    ]


    # 正常图继续
# def build_multimodal_input(processor, image_path, text_prompt):
    # messages = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {"type": "image", "image": image_path},
    #             {"type": "text", "text": text_prompt}
    #         ]
    #     }
    # ]

    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        image_inputs, _ = process_vision_info(messages, return_video_kwargs=False)
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"image": image_inputs}
        }
        return inputs

    except Exception as e:
        print(f"[警告] 图像解析失败: {e}")
        return {}
    

class StructGenerator:
    """封装 struct 推理"""
    def __init__(self, model_path, parallel_size=2, temperature=0.1, max_tokens=2048):
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.llm = LLM(model=model_path, tensor_parallel_size=parallel_size)
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    def prompt(self, lang):
        # prompt1
        if lang == "中文":
            text_prompt = zh_prompt_v7
        else:
            text_prompt = zh_prompt_v7
        return text_prompt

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

def gen_struct_batch(generator, batch_inputs):
    """
    使用「索引绑定」而不是 img_id 对齐，保证不漏、不乱
    """
    inputs = []
    mapping = []   # 记录 inputs 中每个元素对应的 results 索引
    results = []   # 所有图片一开始就占位

    for item in batch_inputs:
        rec_idx = item["rec_idx"]
        img_pos = item["img_pos"]   
        img = item["img"]
        img_id = img["id"]
        img_path = disk_mapping(img["path"])
        lang = item.get("lang", "中文")

        # === 1. 先给 results 占位（非常关键）===
        res_idx = len(results)
        # results.append({
        #     "rec_idx": rec_idx,
        #     "img_id": img_id,
        #     "struct": ""   # 默认空，后面只改这里
        # })
        results.append({
            "rec_idx": rec_idx,
            "img_pos": img_pos,  
            "struct": ""
        })
        # === 2. 基础检查 ===
        if not os.path.exists(img_path):
            print(f"[跳过] 图片不存在 img_id={img_id}, path={img_path}")
            continue

        multimodal_input = build_multimodal_input(
            generator.processor,
            img_path,
            generator.prompt(lang=lang)
        )

        if not multimodal_input:
            print(f"[跳过] 图像解析失败 img_id={img_id}, path={img_path}")
            continue

        # === 3. 只有真正送进模型的，才进入 inputs + mapping ===
        inputs.append(multimodal_input)
        mapping.append(res_idx)

        # DEBUG
        print("\n===== PROMPT DEBUG =====")
        print(f"img_path = {img_path}")
        print(multimodal_input["prompt"])
        print("========================\n")

    # === 4. 模型推理 + 索引回填 ===
    if inputs:
        outputs = generator.llm.generate(inputs, generator.sampling_params)

        if len(outputs) != len(mapping):
            print(f"[警告] outputs 数量({len(outputs)}) != mapping 数量({len(mapping)})")

        for res_idx, output in zip(mapping, outputs):
            struct = output.outputs[0].text.strip()
            if not struct:
                struct = ""  # 或 "[EMPTY_MODEL_OUTPUT]"
            results[res_idx]["struct"] = struct

    return results

def gen_struct(model_path, parallel_size, input_jsonl, save_path, start_line=None, batch_size=8):
    generator = StructGenerator(model_path=model_path, parallel_size=parallel_size)

    done_lines = count_done_lines(save_path)
    if start_line is not None:
        done_lines = start_line
    print(f"[Resume] 已完成 {done_lines} 行，将从第 {done_lines} 行继续")

    out = open(save_path, "a", encoding="utf-8")  # ⚠️ 注意用 append

    batch_records = []
    batch_image_count = 0

    with open(input_jsonl, "r", encoding="utf-8") as f, tqdm(f, desc="Processing", unit="line") as pbar:
        for rec_idx, line in enumerate(pbar):

            # 跳过已完成的行 
            if rec_idx < done_lines:
                continue

            if not line.strip():
                continue

            record = json.loads(line.strip())
            num_images = len(record.get("images", []))
            batch_records.append((rec_idx, record))
            batch_image_count += num_images

            # 如果当前批次图片数量超过 batch_size，则生成
            if batch_image_count >= batch_size:
                # 批量处理当前记录
                batch_inputs = []
                record_map = {}
                # for idx, rec in batch_records:
                #     record_map[idx] = rec
                #     for img in rec.get("images", []):
                #         # batch_inputs.append({"rec_idx": idx, "img": img})
                #         lang = rec.get("language", {}).get(img["id"], "中文")
                #         batch_inputs.append({"rec_idx": idx, "img": img, "lang": lang})
                
                for idx, rec in batch_records:
                    for img_pos, img in enumerate(rec.get("images", [])):
                        lang = rec.get("language", {}).get(img["id"], "中文")
                        batch_inputs.append({
                            "rec_idx": idx,
                            "img": img,
                            "img_pos": img_pos,   # 关键：图片在 record 里的位置
                            "lang": lang
                        })

                batch_structs = gen_struct_batch(generator, batch_inputs)
                rec_to_caps = {}
                for item in batch_structs:
                    rec_idx = item["rec_idx"]
                    img_pos = item["img_pos"]
                    if rec_idx not in rec_to_caps:
                        rec_to_caps[rec_idx] = []
                    rec_to_caps[rec_idx].append((img_pos, item["struct"]))

                for idx, rec in batch_records:
                    num_imgs = len(rec.get("images", []))
                    structs = [""] * num_imgs

                    for img_pos, cap in rec_to_caps.get(idx, []):
                        structs[img_pos] = cap

                    rec["structs"] = []
                    for img, cap in zip(rec["images"], structs):
                        rec["structs"].append({
                            "id": img["id"],
                            "struct": cap
                        })

                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # 建立 img_id -> struct 字典
                # rec_struct_dict = {}
                # for item in batch_structs:
                #     rec_struct_dict[item["img_id"]] = item["struct"]

                # 为每个 record 准备一个 struct 列表（长度 = images）

                # 写出当前批次结果
                # for idx, rec in batch_records:
                #     rec["structs"] = []
                #     for img in rec.get("images", []):
                #         img_id = img["id"]
                #         struct = rec_struct_dict.get(img_id, "")
                #         rec["structs"].append({"id": img_id, "struct": struct})
                #     out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                
                # 重置批次
                batch_records = []
                batch_image_count = 0

    # 处理剩余未满 batch_size 的记录
    if batch_records:
        batch_inputs = []
        record_map = {}
        # for idx, rec in batch_records:
        #     record_map[idx] = rec
        #     for img in rec.get("images", []):
        #         # batch_inputs.append({"rec_idx": idx, "img": img})
        #         lang = rec.get("language", {}).get(img["id"], "中文")
        #         batch_inputs.append({"rec_idx": idx, "img": img, "lang": lang})
        for idx, rec in batch_records:
            for img_pos, img in enumerate(rec.get("images", [])):
                lang = rec.get("language", {}).get(img["id"], "中文")
                batch_inputs.append({
                    "rec_idx": idx,
                    "img": img,
                    "img_pos": img_pos,
                    "lang": lang
                })
        batch_structs = gen_struct_batch(generator, batch_inputs)

        rec_to_caps = {}
        for item in batch_structs:
            rec_idx = item["rec_idx"]
            img_pos = item["img_pos"]
            if rec_idx not in rec_to_caps:
                rec_to_caps[rec_idx] = []
            rec_to_caps[rec_idx].append((img_pos, item["struct"]))

        for idx, rec in batch_records:
            num_imgs = len(rec.get("images", []))
            structs = [""] * num_imgs

            for img_pos, cap in rec_to_caps.get(idx, []):
                structs[img_pos] = cap

            rec["structs"] = []
            for img, cap in zip(rec["images"], structs):
                rec["structs"].append({
                    "id": img["id"],
                    "struct": cap
                })
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    out.close()
    print("完成！结果已保存到：", save_path)

def count_done_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    args = parser.parse_args()

    # dirname = os.path.dirname(args.input_jsonl)          # .../vqa
    # basename = os.path.basename(args.input_jsonl)        # vqa_1.jsonl
    # name, ext = os.path.splitext(basename)               # vqa_1, .jsonl

    # MODEL_PATH = "/home/user/models/models/Qwen/Qwen3-VL-30B-A3B-Instruct"
    MODEL_PATH = "/home/user/models/models/Qwen/Qwen2.5-VL-32B-Instruct"

    gen_struct(model_path=MODEL_PATH, parallel_size=4, input_jsonl=args.input_jsonl, save_path=args.save_path, batch_size=4096)  # 2w输入数据，到1w左右，batch size 16爆显存
    # 3k--bs 64
