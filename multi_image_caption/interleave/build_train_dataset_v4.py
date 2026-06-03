import json
import os
import random
import time
from multiprocessing import Pool, cpu_count, Manager
from itertools import cycle
from PIL import Image, UnidentifiedImageError
from sample_splicing import function_stack
import re
Image.MAX_IMAGE_PIXELS = None
from concurrent.futures import ThreadPoolExecutor

# 将pair caption数据构建为可用于训练的数据：
# self-pair为False的..，self-pair为True的... --> 样本拼接
# 遍历baseline数据，去掉vqa和caption，然后一比一替换为新构建的数据


class BuildDataset:
    "将构造的interleave数据格式规范化、function_stack拼接、多进程替换baseline中的vqa、caption数据"
    
    def __init__(self):
        self.input_root = "/home/user/workspace/data/caption_to_vqa_20260109/100B/train_dataset_interleave/40B_pt_baseline/shard_dir"  # baseline数据集
        self.interleave_root = "/home/user/workspace/data/caption_to_vqa_20260109/100B/interleave"   # interleave数据
        self.interleave_root_inter = "/home/user/workspace/data/caption_to_vqa_20260109/100B/interleave_inter" 
        self.train_interleave_root = "/home/user/workspace/data/caption_to_vqa_20260109/100B/interleave_train"   # 拼接后的interleave数据
        self.output_root = "/home/user/workspace/data/caption_to_vqa_20260109/100B/train_dataset_interleave/40B_pt_interleave/shard_dir"  # 替换后的训练数据集

        os.makedirs(self.train_interleave_root, exist_ok=True)
        os.makedirs(self.interleave_root, exist_ok=True)

        # 图片尺寸缓存 (Manager.dict 支持多进程共享)
        # self.manager = Manager()
        # self.image_size_cache = self.manager.dict()
        # self.image_size_cache = {}

    def path_replace(self, path):
        return path.replace("/storage_a/", "/storage_b/")

    def disk_mapping(self, path):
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

    # ====================== 多进程处理单个文件 ======================
    # def process_interleave_file(self, file):
    #     file_path = os.path.join(self.interleave_root, file)
    #     new_file_path = os.path.join(self.train_interleave_root, file)

    #     batch_rows = []
    #     total_rows = 0
    #     total_written = 0
    #     bs = 5000
    #     printed_once = False
    #     # print(f"正在处理{file_path}")
    #     with open(file_path, "r", encoding="utf-8") as fr, open(new_file_path, "w", encoding="utf-8") as fw:
    #         for idx, line in enumerate(fr):
    #             # if idx > 50:    # deubg
    #             #     break
    #             if not line.strip():
    #                 continue
    #             d = json.loads(line)

    #             # #-----------------------------------------
    #             # vqa_path_a = d['meta_a']['jsonl_path']
    #             # vqa_index_a = d['meta_a']['line_index']
    #             # vqa_struct_index_a = d['meta_a']['struct_index']
    #             # with open(self.path_replace(vqa_path_a), "r", encoding="utf-8") as fq:
    #             #     for i, l in enumerate(fq):
    #             #         if i == vqa_index_a:
    #             #             vqa_d_a = json.loads(l)
    #             #             print(f"vqa_d_a:{vqa_d_a}")
    #             #             break
    #             # vqa_path_b = d['meta_b']['jsonl_path']
    #             # vqa_index_b = d['meta_b']['line_index']
    #             # vqa_struct_index_b = d['meta_b']['struct_index']
    #             # with open(self.path_replace(vqa_path_b), "r", encoding="utf-8") as fq:
    #             #     for i, l in enumerate(fq):
    #             #         if i == vqa_index_b:
    #             #             vqa_d_b = json.loads(l)
    #             #             print(f"vqa_d_b:{vqa_d_b}")
    #             #             break
    #             # #-----------------------------------------

    #             row = self.build_interleave_row(d)
    #             batch_rows.append(row)
    #             total_rows += 1

    #             if total_rows <= 3:
    #                 print(f"{file}sample row:", row)

    #             # 满一个 batch，立刻 stack + 写盘
    #             if len(batch_rows) >= bs:
    #                 stacked = function_stack(batch_rows)    # function_stack函数支持多图row
    #                 for item in stacked:
    #                     item["total_tokens"] = int(sum(item.get("image_tokens", [])) + sum(item.get("text_tokens", [])))

    #                 if not printed_once:
    #                     print(f"{file}stacked sample:", stacked[:3])
    #                     printed_once = True

    #                 for item in stacked:
    #                     fw.write(json.dumps(item, ensure_ascii=False) + "\n")
    #                 fw.flush()
    #                 total_written += len(stacked)
    #                 batch_rows.clear()

    #         # 写最后一批不满 bs 的
    #         if batch_rows:
    #             stacked = function_stack(batch_rows)
    #             for item in stacked:
    #                 fw.write(json.dumps(item, ensure_ascii=False) + "\n")
    #             total_written += len(stacked)
    #             batch_rows.clear()

    #     return file, total_rows, total_written

    #             # # print(f"d: {d}")
    #             # vqa_path_a = d['meta_a']['jsonl_path']
    #             # vqa_index_a = d['meta_a']['line_index']
    #             # vqa_struct_index_a = d['meta_a']['struct_index']
    #             # with open(self.path_replace(vqa_path_a), "r", encoding="utf-8") as fq:
    #             #     for i, l in enumerate(fq):
    #             #         if i == vqa_index_a:
    #             #             vqa_d_a = json.loads(l)
    #             #             print(f"vqa_d_a:{vqa_d_a}")
    #             #             break
    #             # vqa_path_b = d['meta_b']['jsonl_path']
    #             # vqa_index_b = d['meta_b']['line_index']
    #             # vqa_struct_index_b = d['meta_b']['struct_index']
    #             # with open(self.path_replace(vqa_path_b), "r", encoding="utf-8") as fq:
    #             #     for i, l in enumerate(fq):
    #             #         if i == vqa_index_b:
    #             #             vqa_d_b = json.loads(l)
    #             #             print(f"vqa_d_b:{vqa_d_b}")
    #             #             break
                
    #             # if d['self_pair']:   
    #             #     new_interleave_d = self._interleave_signle(d, vqa_d_a, vqa_struct_index_a)
    #             # else:  # 只处理为False的
    #             #     new_interleave_d = self._cinterleave_pair(d, vqa_d_a, vqa_d_b, vqa_struct_index_a, vqa_struct_index_b)
    #             # # print(f"new_interleave_d:{new_interleave_d}")
    #             # new_data.append(new_interleave_d)

    # ====================== 多进程占位符预处理 ======================
    def process_single_interleave_file(self, file):
        input_path = os.path.join(self.interleave_root, file)
        output_path = os.path.join(self.interleave_root_inter, file)

        # strict_pattern = r"[<《\(\（\[\【\{]\s*image[_\s]?(\d+)\s*[>》\)\）\]\】\}]"    # <第一张图片>    # 第一题：  # 第一步： # 第一节：  # 实验一：   # ### **Chapter 1:   # #### 图片1：  # #### **1. The Tale of Ranzhuang Town**
        # strict_pattern = r"[<《〈（\(\[【\{]\s*image[_\s]?(\d+)\s*[>》〉）\)\]】\}]"
        strict_pattern = r"[<《〈（\(\[【\{]\s*[Ii]mage[_\s]?(\d+)\s*[>》〉）\)\]】\}]"
        loose_pattern = r"[<《\(\（\[\【\{][^\d<>《》\(\)（）\[\]【】\}]*?(\d+)[>》\)\）\]\】\}]"

        total_rows = 0

        with open(input_path, "r", encoding="utf-8") as fr, \
            open(output_path, "w", encoding="utf-8") as fw:

            for line in fr:
                if not line.strip():
                    continue

                item = json.loads(line)
                meta_list = item["meta"]
                total_images = len(meta_list)
                interleave_text = item["interleave"]

                used_indices = []
                used_set = set()

                def replace_placeholder(match):
                    idx = int(match.group(1)) - 1
                    if idx < 0 or idx >= total_images or idx in used_set:
                        return ""
                    used_set.add(idx)
                    used_indices.append(idx)
                    return "\n<image>\n"

                # -------- 单图 --------
                if total_images == 1:
                    new_text = re.sub(strict_pattern, "", interleave_text, flags=re.IGNORECASE)

                # -------- 多图 --------
                else:
                    new_text = re.sub(strict_pattern, replace_placeholder, interleave_text, flags=re.IGNORECASE)

                    # 如果严格正则没有匹配到任何图片，则使用宽松正则
                    if not used_indices and total_images > 1:
                        used_indices = []
                        used_set = set()
                        new_text = re.sub(loose_pattern, replace_placeholder, interleave_text)

                item["interleave_new"] = new_text.strip()
                item["image_reorder_indices"] = used_indices

                fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                total_rows += 1

        return file, total_rows

    def preprocess_interleave_files(self):
        """
        多进程处理占位符，保存到 interleave_root_inter
        """
        os.makedirs(self.interleave_root_inter, exist_ok=True)

        interleave_files = sorted(
            [f for f in os.listdir(self.interleave_root) if f.endswith(".jsonl")],
            key=lambda x: self.extract_num_interleave_pair(x)
        )
        # interleave_files = interleave_files[:5]    # bug

        print(f"待处理文件数量: {len(interleave_files)}")

        worker_num = min(64, cpu_count())

        with Pool(worker_num) as pool:
            results = pool.map(self.process_single_interleave_file, interleave_files)

        for file, rows in results:
            print(f"{file} 处理完成，共 {rows} 条")

        print("全部占位符预处理完成")
    
    def build_interleave_data(self):
        interleave_files = sorted(
            [f for f in os.listdir(self.interleave_root_inter) if f.endswith(".jsonl")],
            key=lambda x: self.extract_num_interleave_pair(x)
        )

        print(f"interleave files to process: {interleave_files}")
        os.makedirs(self.train_interleave_root, exist_ok=True)

        def process_file(file):
            input_path = os.path.join(self.interleave_root_inter, file)
            output_path = os.path.join(self.train_interleave_root, file)
            batch_rows = []
            total_rows = 0
            total_written = 0
            bs = 5000
            printed_once = False

            with open(input_path, "r", encoding="utf-8") as fr, open(output_path, "w", encoding="utf-8") as fw:
                for line in fr:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    interleave_text_orig = item.get("interleave", "")
                    row = self.build_interleave_row(item)

                    text = row["conversations"][0]["value"] + "\n" + row["conversations"][1]["value"]
                    images = row["images"]
                    placeholder_count = text.count("<image>")
                    image_count = len(images)

                    # ========== 占位符与 images 一致性修正 ==========
                    if image_count == 1:
                        # 单图占位符强制为 0
                        row["conversations"][1]["value"] = row["conversations"][1]["value"].replace("<image>", "")
                    else:
                        # 多图情况
                        if placeholder_count < image_count:
                            # 少了，占位符补齐
                            missing = image_count - placeholder_count
                            row["conversations"][1]["value"] += ("\n<image>\n" * missing)
                            placeholder_count += missing
                            print(f"[WARN] 补充占位符: {missing} 个, row id {row['id']}")
                        elif placeholder_count > image_count:
                            # 多了，占位符截断
                            def truncate_placeholder(match, limit=[image_count]):
                                if limit[0] > 0:
                                    limit[0] -= 1
                                    return match.group(0)
                                return ""  # 超过的去掉
                            row["conversations"][1]["value"] = re.sub(r"<image>", truncate_placeholder, row["conversations"][1]["value"])
                            placeholder_count = image_count
                            print(f"[WARN] 截断占位符, row id {row['id']}")

                    # if placeholder_count != image_count:
                    #     print("\n" + "="*80)
                    #     print("❌ MULTI IMAGE PLACEHOLDER MISMATCH ERROR")
                    #     print("- 原始 interleave item:")
                    #     print(json.dumps(item, ensure_ascii=False, indent=2))
                    #     print("- 原始 interleave 文本:")
                    #     print(interleave_text_orig)
                    #     print("- 构建后 row:")
                    #     print(json.dumps(row, ensure_ascii=False, indent=2))
                    #     print(f"- 占位符 <image> 数量: {placeholder_count}")
                    #     print(f"- images 字段数量: {image_count}")
                    #     print("="*80 + "\n")
                        
                    #     # 只有当占位符数量为0时，才补齐
                    #     if placeholder_count == 0 and image_count > 0:
                    #         # missing = len(item.get("image_reorder_indices", row["images"]))
                    #         # Step2 补齐占位符
                    #         missing = image_count - placeholder_count
                    #         row["conversations"][1]["value"] += ("\n<image>\n" * missing)
                    #         placeholder_count = missing
                    #         print(f"[WARN] 补充占位符: {missing} 个, row id {row['id']}")
                    #     else:
                    #         # 占位符数量不为0但与 images 数量不一致，仍然报错
                    #         print("\n" + "="*80)
                    #         print("❌ MULTI IMAGE PLACEHOLDER MISMATCH ERROR")
                    #         print("- 原始 interleave item:")
                    #         print(json.dumps(item, ensure_ascii=False, indent=2))
                    #         print("- 原始 interleave 文本:")
                    #         print(interleave_text_orig)
                    #         print("- 构建后 row:")
                    #         print(json.dumps(row, ensure_ascii=False, indent=2))
                    #         print(f"- 占位符 <image> 数量: {placeholder_count}")
                    #         print(f"- images 字段数量: {image_count}")
                    #         print("="*80 + "\n")
                    #         # raise ValueError(f"IMAGE PLACEHOLDER MISMATCH: {file} row id {row['id']}")
                                    
                    batch_rows.append(row)
                    total_rows += 1

                    if len(batch_rows) >= bs:
                        stacked = function_stack(batch_rows)
                        for item in stacked:
                            item["total_tokens"] = int(sum(item.get("image_tokens", [])) + sum(item.get("text_tokens", [])))
                            fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                        fw.flush()
                        total_written += len(stacked)
                        batch_rows.clear()

                        if not printed_once:
                            print(f"{file} stacked sample:", stacked[:3])
                            printed_once = True

                # 写最后一批
                if batch_rows:
                    stacked = function_stack(batch_rows)
                    for item in stacked:
                        item["total_tokens"] = int(sum(item.get("image_tokens", [])) + sum(item.get("text_tokens", [])))
                        fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                    total_written += len(stacked)

            return file, total_rows, total_written

        # ====================== 使用线程池 ======================
        worker_num = min(64, os.cpu_count())  # 线程数可调
        results = []
        with ThreadPoolExecutor(max_workers=worker_num) as executor:
            futures = [executor.submit(process_file, f) for f in interleave_files]
            for future in futures:
                results.append(future.result())

        for file, total_rows, total_written in results:
            print(f"{file} 完成：读取 {total_rows} 条，写出 {total_written} 条 stacked 样本")

    # ====================== 构建训练集 ======================
    # def build_train_dataset(self):
    #     interleave_iter = self.interleave_generator()

    #     subfolders = sorted(
    #         [f for f in os.listdir(self.input_root)
    #          if os.path.isdir(os.path.join(self.input_root, f))],
    #         key=lambda x: int(x)
    #     )

    #     output_files = []

    #     for folder in subfolders:
    #         input_folder = os.path.join(self.input_root, folder)
    #         output_folder = os.path.join(self.output_root, folder)
    #         os.makedirs(output_folder, exist_ok=True)

    #         jsonl_files = [f for f in os.listdir(input_folder) if f.endswith(".jsonl")]
    #         assert len(jsonl_files) == 1, f"{input_folder} 中 jsonl 数量 != 1"

    #         file_name = jsonl_files[0]
    #         input_path = os.path.join(input_folder, file_name)
    #         output_path = os.path.join(output_folder, file_name)
    #         output_files.append(output_path)

    #         print(f"processing shard {folder}: {input_path} -> {output_path}")

    #         with open(input_path, "r", encoding="utf-8") as fr, open(output_path, "w", encoding="utf-8") as fw:
    #             for line in fr:
    #                 data = json.loads(line)
    #                 if data.get("category") in ("vqa", "caption"):
    #                     try:
    #                         fw.write(json.dumps(next(interleave_iter), ensure_ascii=False) + "\n")
    #                     except StopIteration:
    #                         continue
    #                 else:
    #                     fw.write(json.dumps(data, ensure_ascii=False) + "\n")

    #         print(f"{folder} 写入完成")

    #     # 追加剩余 interleave
    #     self.append_remaining_interleave(interleave_iter, output_files)

    #     # 行数统计
    #     lens_path = os.path.join(self.output_root, "lens.txt")
    #     with open(lens_path, "w", encoding="utf-8") as f:
    #         for path in output_files:
    #             with open(path, "r", encoding="utf-8") as fw:
    #                 f.write(f"{sum(1 for _ in fw)}\n")

    #     print(f"全部 shard 处理完成，lens.txt 已生成")

    def build_train_dataset(self):
        # 排序 interleave 文件
        interleave_files = sorted(
            [f for f in os.listdir(self.train_interleave_root) if f.endswith(".jsonl")],
            key=lambda x: self.extract_num_interleave_pair(x)
        )

        # 排序 baseline shard
        subfolders = sorted(
            [f for f in os.listdir(self.input_root)
            if os.path.isdir(os.path.join(self.input_root, f))],
            key=lambda x: int(x)
        )

        assert len(interleave_files) == len(subfolders), \
            f"interleave 文件数 {len(interleave_files)} != shard 数 {len(subfolders)}"

        print(f"共 {len(subfolders)} 个 shard，将逐个对应替换")

        for idx, folder in enumerate(subfolders):
            input_folder = os.path.join(self.input_root, folder)
            output_folder = os.path.join(self.output_root, folder)
            os.makedirs(output_folder, exist_ok=True)

            # baseline 文件
            jsonl_files = [f for f in os.listdir(input_folder) if f.endswith(".jsonl")]
            assert len(jsonl_files) == 1
            baseline_file = jsonl_files[0]

            input_path = os.path.join(input_folder, baseline_file)
            output_path = os.path.join(output_folder, baseline_file)

            # 对应 interleave 文件
            interleave_path = os.path.join(
                self.train_interleave_root,
                interleave_files[idx]
            )

            print(f"\n==== shard {folder} ====")
            print(f"baseline:   {input_path}")
            print(f"interleave: {interleave_path}")

            # 读取 interleave 数据
            with open(interleave_path, "r", encoding="utf-8") as f:
                interleave_data = [json.loads(line) for line in f]

            interleave_iter = iter(interleave_data)
            interleave_total = len(interleave_data)
            interleave_used = 0

            with open(input_path, "r", encoding="utf-8") as fr, \
                open(output_path, "w", encoding="utf-8") as fw:

                for line in fr:
                    data = json.loads(line)

                    if data.get("category") in ("vqa", "caption"):
                        try:
                            new_item = next(interleave_iter)
                            fw.write(json.dumps(new_item, ensure_ascii=False) + "\n")
                            interleave_used += 1
                        except StopIteration:
                            # interleave 不够 → 删除原数据
                            continue
                    else:
                        fw.write(json.dumps(data, ensure_ascii=False) + "\n")

                # 追加剩余 interleave
                remaining = interleave_total - interleave_used
                for item in interleave_iter:
                    fw.write(json.dumps(item, ensure_ascii=False) + "\n")

            print(
                f"替换完成：使用 {interleave_used} 条，"
                f"剩余追加 {remaining} 条"
            )

        # ====================== 统计 lens.txt ======================
        print("\n开始统计 lens.txt ...")
        lens_path = os.path.join(self.output_root, "lens.txt")

        subfolders = sorted(
            [f for f in os.listdir(self.output_root)
            if os.path.isdir(os.path.join(self.output_root, f))],
            key=lambda x: int(x)
        )

        with open(lens_path, "w", encoding="utf-8") as f:
            for folder in subfolders:
                folder_path = os.path.join(self.output_root, folder)
                jsonl_files = [f2 for f2 in os.listdir(folder_path) if f2.endswith(".jsonl")]
                assert len(jsonl_files) == 1

                file_path = os.path.join(folder_path, jsonl_files[0])

                with open(file_path, "r", encoding="utf-8") as fr:
                    count = sum(1 for _ in fr)

                f.write(f"{count}\n")

        print(f"lens.txt 生成完成: {lens_path}")
        print("全部 shard 替换完成")

    # def ensure_data_keys(self, data):
    #     base_keys = {"category", "conversations", "data_name", "example", "image_tokens", "images", "source", "text_tokens", "total_tokens"}
    #     return set(data.keys()) == base_keys

    # ====================== 构建单行 interleave ======================
    # 新的interleave
    def build_interleave_row(self, item):
        """
        适配 group + meta(list) 格式
        支持任意多图
        自动根据 Image_n 重排 images
        """

        row = {}
        meta_list = item["meta"]
        image_count = len(meta_list)

        row["id"] = meta_list[0]["img_id"]
        row["hash_id"] = row["id"]
        row["category"] = "interleave"
        row["data_name"] = "interleave"
        row["source"] = "interleave"
        row["stack"] = 4
        row["image_patch"] = 17

        # ===================== 生成 prompt =====================
        if image_count == 1:
            # row['category'] = "caption"
            prompt = random.choice([
                "<image>\n请描述这张图",
                "<image>\nGenerate a caption of this image"
            ])
        else:
            # prompt = "<image>\n" * image_count
            # prompt += random.choice([
            #     "请根据多张图片生成一段连贯的故事",
            #     "Generate an interleave story for these images"
            # ])
            # row["category"] = "interleave"
            prompt = random.choice([
                "请根据多张图片生成一段连贯的文本",
                "Generate an interleave story for these images"
            ])    # interleave数据的图像占位符在answer中，

        row["conversations"] = [
            {"from": "human", "value": prompt.strip(), "id": row["id"]},
            {"from": "gpt", "value": item["interleave_new"], "id": row["id"]},
        ]

        # ===================== 构建 images =====================
        images = []

        for meta in meta_list:
            width, height = self.get_image_size_cached(meta["image_path"], meta)
            images.append({
                "path": meta["image_path"],
                "id": meta["img_id"],
                "width": width,
                "height": height,
            })

        # ===================== 根据 image_reorder_indices 重排 =====================
        if "image_reorder_indices" in item and item["image_reorder_indices"]:
            indices = item["image_reorder_indices"]
            images = [images[i] for i in indices]

        row["images"] = images

        return row

    # ====================== 图片尺寸缓存 ======================
    def get_image_size_cached(self, image_path, meta, pair_key="a"):
        # if image_path in self.image_size_cache:
        #     return self.image_size_cache[image_path]

        # 尝试用 PIL 获取
        try:
            with Image.open(self.disk_mapping(image_path)) as img:
                size = img.size
        except (UnidentifiedImageError, OSError, ValueError):
            # fallback: 从 vqa jsonl 获取
            size = self.get_size_from_vqa(meta["jsonl_path"], meta["line_index"], meta["struct_index"], meta["img_id"])
        if size is None:
            raise RuntimeError(f"Image {pair_key} size missing: {meta}")
        # self.image_size_cache[image_path] = size
        return size

    # ====================== interleave generator ======================
    def interleave_generator(self):
        interleave_files = sorted(
            [f for f in os.listdir(self.train_interleave_root) if f.endswith(".jsonl")],
            key=lambda x: self.extract_num_interleave_pair(x)
        )
        for file in interleave_files:
            file_path = os.path.join(self.train_interleave_root, file)
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)

    # ====================== 追加剩余 interleave ======================
    def append_remaining_interleave(self, interleave_iter, output_file_paths):
        writers = [open(path, "a", encoding="utf-8") for path in output_file_paths]
        writer_cycle = cycle(writers)

        extra_count = 0
        while True:
            try:
                interleave = next(interleave_iter)
            except StopIteration:
                break   # 没有剩余 interleave，直接退出

            fw = next(writer_cycle)
            fw.write(json.dumps(interleave, ensure_ascii=False) + "\n")
            extra_count += 1

        for fw in writers:
            fw.close()
        print(f"额外追加 interleave 数量：{extra_count}")

    # ====================== vqa 获取尺寸 ======================
    def get_size_from_vqa(self, jsonl_path, line_index, struct_index, img_id):
        jsonl_path = self.path_replace(jsonl_path)
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i == line_index:
                        d = json.loads(line)
                        img_meta = d["images"][struct_index]
                        assert img_id == img_meta["id"]
                        # if img_id != img_meta["id"]:
                        #     print(f"[WARN] img_id mismatch: {img_id} != {img_meta['id']}")
                        return int(img_meta["width"]), int(img_meta["height"])
        except Exception as e:
            print(f"[WARN] failed to read vqa meta: {jsonl_path}, idx={line_index}, err={e}")
        return None

    # ====================== 文件名排序 ======================
    def extract_num_interleave_pair(self, filename):
        m = re.search(r"batch(\d+)_group_interleave(?:_(\d+))?\.jsonl", filename)
        if m:
            batch_num = int(m.group(1))
            suffix_num = int(m.group(2)) if m.group(2) else -1
            return (batch_num, suffix_num)
        else:
            return (float('inf'), float('inf'))

    # def extract_num(self, f):
    #     match = re.search(r'(\d+).jsonl', f)
    #     return int(match.group(1)) if match else -1

# ====================== 时间格式化 ======================
def format_duration(seconds):
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{days}天 {hours}小时 {minutes}分钟 {seconds}秒"


# ====================== 主程序 ======================
if __name__ == "__main__":
    start = time.time()
    builder = BuildDataset()

    # print("Step1: 预处理占位符（多进程）")
    # builder.preprocess_interleave_files()

    # print("Step2: 构建 interleave stacked 数据")
    # builder.build_interleave_data()

    print("Step3: 构建训练集")
    builder.build_train_dataset()
    print(f"完成, 用时 {format_duration(time.time()-start)}")
