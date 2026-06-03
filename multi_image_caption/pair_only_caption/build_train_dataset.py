import argparse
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

# 将pair caption数据构建为可用于训练的数据：
# self-pair为False的..，self-pair为True的... --> 样本拼接
# 遍历baseline数据，去掉vqa和caption，然后一比一替换为新构建的数据


class BuildDataset:
    "将构造的pair-caption数据格式规范化、function_stack拼接、多进程替换baseline中的vqa、caption数据"
    
    def __init__(self, input_root, caption_root, train_caption_root, output_root):
        self.input_root = input_root
        self.caption_root = caption_root
        self.train_caption_root = train_caption_root
        self.output_root = output_root

        os.makedirs(self.train_caption_root, exist_ok=True)
        os.makedirs(self.output_root, exist_ok=True)

    # ====================== 多进程处理单个文件 ======================
    def process_caption_file(self, file):

        file_path = os.path.join(self.caption_root, file)
        new_file_path = os.path.join(self.train_caption_root, file)

        bs = 5000

        vqa_batch = []
        caption_batch = []

        total_rows = 0
        total_written = 0

        with open(file_path, "r", encoding="utf-8") as fr, \
            open(new_file_path, "w", encoding="utf-8") as fw:

            for line in fr:
                if not line.strip():
                    continue

                d = json.loads(line)
                total_rows += 1

                # ===== 补必要字段 =====
                d["image_patch"] = d.get("image_patch", 17)
                d["stack"] = d.get("stack", 4)
                d["id"] = d["conversations"][0]['id']
                d["hash_id"] = d.get("hash_id", d["id"])
                # for img in d.get("images", []):
                #     img["path"] = img["path"]
                #     img["width"] = int(img["width"])
                #     img["height"] = int(img["height"])

                # ===== 分类进桶 =====
                if d["category"] == "vqa":
                    vqa_batch.append(d)
                    if len(vqa_batch) >= bs:
                        stacked = function_stack(vqa_batch)
                        for item in stacked:
                            item["total_tokens"] = int(
                                sum(item.get("image_tokens", [])) +
                                sum(item.get("text_tokens", []))
                            )

                        for item in stacked:
                            fw.write(json.dumps(item, ensure_ascii=False) + "\n")

                        total_written += len(stacked)
                        vqa_batch.clear()

                elif d["category"] == "caption":
                    caption_batch.append(d)
                    if len(caption_batch) >= bs:
                        stacked = function_stack(caption_batch)
                        for item in stacked:
                            item["total_tokens"] = int(
                                sum(item.get("image_tokens", [])) +
                                sum(item.get("text_tokens", []))
                            )
                        for item in stacked:
                            fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                        total_written += len(stacked)
                        caption_batch.clear()

            # ===== 处理最后剩余 =====
            if vqa_batch:
                stacked = function_stack(vqa_batch)
                for item in stacked:
                    item["total_tokens"] = int(
                        sum(item.get("image_tokens", [])) +
                        sum(item.get("text_tokens", []))
                    )
                for item in stacked:
                    fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                total_written += len(stacked)

            if caption_batch:
                stacked = function_stack(caption_batch)
                for item in stacked:
                    item["total_tokens"] = int(
                        sum(item.get("image_tokens", [])) +
                        sum(item.get("text_tokens", []))
                    )
                for item in stacked:
                    fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                total_written += len(stacked)

        return file, total_rows, total_written

    # ====================== 构建 caption 数据 (多进程) ======================
    def build_caption_data(self):
        caption_files = [f for f in os.listdir(self.caption_root) if f.endswith("_caption.jsonl")]
        caption_files = sorted(caption_files, key=lambda x: self.extract_num_caption_pair(x))

        print(f"caption files to process: {caption_files}")

        # 多进程 pool
        with Pool(min(64, cpu_count())) as pool:
            results = pool.map(self.process_caption_file, caption_files)

        for file, total_rows, total_written in results:
            print(f"{file} 完成：读取 {total_rows} 条 row，写出 {total_written} 条 stacked 样本")

    # ====================== 构建训练集 ======================
    def build_train_dataset(self):
        # 排序 caption 文件
        caption_files = sorted(
            [f for f in os.listdir(self.train_caption_root) if f.endswith(".jsonl")],
            key=lambda x: self.extract_num_caption_pair(x)
        )

        # 排序 baseline shard
        subfolders = sorted(
            [f for f in os.listdir(self.input_root)
            if os.path.isdir(os.path.join(self.input_root, f))],
            key=lambda x: int(x)
        )

        assert len(caption_files) == len(subfolders), \
            f"caption 文件数 {len(caption_files)} != shard 数 {len(subfolders)}"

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

            # 对应 caption 文件
            caption_path = os.path.join(
                self.train_caption_root,
                caption_files[idx]
            )

            print(f"\n==== shard {folder} ====")
            print(f"baseline:   {input_path}")
            print(f"caption: {caption_path}")

            # 读取 caption 数据
            with open(caption_path, "r", encoding="utf-8") as f:
                caption_data = [json.loads(line) for line in f]

            caption_iter = iter(caption_data)
            caption_total = len(caption_data)
            caption_used = 0

            with open(input_path, "r", encoding="utf-8") as fr, \
                open(output_path, "w", encoding="utf-8") as fw:

                for line in fr:
                    data = json.loads(line)

                    if data.get("category") in ("vqa", "caption"):
                        try:
                            new_item = next(caption_iter)
                            fw.write(json.dumps(new_item, ensure_ascii=False) + "\n")
                            caption_used += 1
                        except StopIteration:
                            # caption 不够 → 删除原数据
                            continue
                    else:
                        fw.write(json.dumps(data, ensure_ascii=False) + "\n")

                # 追加剩余 caption
                remaining = caption_total - caption_used
                for item in caption_iter:
                    fw.write(json.dumps(item, ensure_ascii=False) + "\n")

            print(
                f"替换完成：使用 {caption_used} 条，"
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

    # ====================== 文件名排序 ======================
    def extract_num_caption_pair(self, filename):
        m = re.search(r"batch(\d+)_caption(?:_(\d+))?\.jsonl", filename)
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
    parser = argparse.ArgumentParser(description="Build pair-only caption training dataset.")
    parser.add_argument("--input-root", required=True, help="Baseline shard_dir input root.")
    parser.add_argument("--caption-root", required=True, help="Pair-caption jsonl input root.")
    parser.add_argument("--train-caption-root", required=True, help="Intermediate processed caption output dir.")
    parser.add_argument("--output-root", required=True, help="Final training shard_dir output root.")
    args = parser.parse_args()

    start = time.time()
    builder = BuildDataset(
        input_root=args.input_root,
        caption_root=args.caption_root,
        train_caption_root=args.train_caption_root,
        output_root=args.output_root,
    )
    print("开始处理 caption 数据（多进程）")
    builder.build_caption_data()
    print("开始构建训练集")
    builder.build_train_dataset()
    print(f"完成, 用时 {format_duration(time.time()-start)}")
