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

        batch_rows = []
        total_rows = 0
        total_written = 0
        bs = 5000
        printed_once = False
        # print(f"正在处理{file_path}")
        with open(file_path, "r", encoding="utf-8") as fr, open(new_file_path, "w", encoding="utf-8") as fw:
            for idx, line in enumerate(fr):
                # if idx > 50:    # deubg
                #     break
                if not line.strip():
                    continue
                d = json.loads(line)

                row = self.build_caption_row(d)
                batch_rows.append(row)
                total_rows += 1

                if total_rows <= 3:
                    print(f"{file}sample row:", row)

                # 满一个 batch，立刻 stack + 写盘
                if len(batch_rows) >= bs:
                    stacked = function_stack(batch_rows)    # function_stack函数支持多图row
                    for item in stacked:
                        item["total_tokens"] = int(sum(item.get("image_tokens", [])) + sum(item.get("text_tokens", [])))

                    if not printed_once:
                        print(f"{file}stacked sample:", stacked[:3])
                        printed_once = True

                    for item in stacked:
                        fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                    fw.flush()
                    total_written += len(stacked)
                    batch_rows.clear()

            # 写最后一批不满 bs 的
            if batch_rows:
                stacked = function_stack(batch_rows)
                for item in stacked:
                    fw.write(json.dumps(item, ensure_ascii=False) + "\n")
                total_written += len(stacked)
                batch_rows.clear()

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
        caption_iter = self.caption_generator()

        subfolders = sorted(
            [f for f in os.listdir(self.input_root)
             if os.path.isdir(os.path.join(self.input_root, f))],
            key=lambda x: int(x)
        )

        output_files = []

        for folder in subfolders:
            input_folder = os.path.join(self.input_root, folder)
            output_folder = os.path.join(self.output_root, folder)
            os.makedirs(output_folder, exist_ok=True)

            jsonl_files = [f for f in os.listdir(input_folder) if f.endswith(".jsonl")]
            assert len(jsonl_files) == 1, f"{input_folder} 中 jsonl 数量 != 1"

            file_name = jsonl_files[0]
            input_path = os.path.join(input_folder, file_name)
            output_path = os.path.join(output_folder, file_name)
            output_files.append(output_path)

            print(f"processing shard {folder}: {input_path} -> {output_path}")

            with open(input_path, "r", encoding="utf-8") as fr, open(output_path, "w", encoding="utf-8") as fw:
                for line in fr:
                    data = json.loads(line)
                    if data.get("category") in ("vqa", "caption"):
                        try:
                            fw.write(json.dumps(next(caption_iter), ensure_ascii=False) + "\n")
                        except StopIteration:
                            continue
                    else:
                        fw.write(json.dumps(data, ensure_ascii=False) + "\n")

            print(f"{folder} 写入完成")

        # 追加剩余 caption
        self.append_remaining_captions(caption_iter, output_files)

        # 行数统计
        lens_path = os.path.join(self.output_root, "lens.txt")
        with open(lens_path, "w", encoding="utf-8") as f:
            for path in output_files:
                with open(path, "r", encoding="utf-8") as fw:
                    f.write(f"{sum(1 for _ in fw)}\n")

        print(f"全部 shard 处理完成，lens.txt 已生成")
    
    # def ensure_data_keys(self, data):
    #     base_keys = {"category", "conversations", "data_name", "example", "image_tokens", "images", "source", "text_tokens", "total_tokens"}
    #     return set(data.keys()) == base_keys

    # ====================== 构建单行 caption ======================
    def build_caption_row(self, pair):
        """
        返回一条可以直接送进 function_stack 的 row
        """

        row = {}
        row["id"] = pair["meta_a"]["img_id"]
        row["hash_id"] = pair.get("hash_id", row["id"])
        row["category"] = "caption"
        row["data_name"] = "pair_caption"
        row["source"] = "pair_caption"
        row["stack"] = 4
        row["image_patch"] = 17

        # conversations 
        # 单图
        prompt = random.choice([
                "<image>\n请描述这张图",
                "<image>\nGenerate a caption of this image"
            ])
        # 多图
        if not pair['self_pair']:         
            prompt = random.choice([
                "<image>\n<image>\n请描述这两张图",
                "<image>\n<image>\nGenerate a caption for these two images"
            ])

        row["conversations"] = [
            {"from": "human", "value": prompt, "id": row['id']},
            {"from": "gpt", "value": pair["caption"], "id": row['id']},
        ]

        images = []
        # 图片 A
        meta_a = pair["meta_a"]
        width_a, height_a = self.get_image_size_cached(meta_a["image_path"], meta_a, pair_key="a")
        images.append({
            "path": meta_a["image_path"],
            "id": meta_a["img_id"],
            "width": width_a,
            "height": height_a,
        })

        # 图片 B
        if not pair["self_pair"]:
            meta_b = pair["meta_b"]
            width_b, height_b = self.get_image_size_cached(meta_b["image_path"], meta_b, pair_key="b")
            images.append({
                "path": meta_b["image_path"],
                "id": meta_b["img_id"],
                "width": width_b,
                "height": height_b,
            })
        row["images"] = images
        return row

    # ====================== 图片尺寸缓存 ======================
    def get_image_size_cached(self, image_path, meta, pair_key="a"):
        # if image_path in self.image_size_cache:
        #     return self.image_size_cache[image_path]

        # 尝试用 PIL 获取
        try:
            with Image.open(image_path) as img:
                size = img.size
        except (UnidentifiedImageError, OSError, ValueError):
            # fallback: 从 vqa jsonl 获取
            size = self.get_size_from_vqa(meta["jsonl_path"], meta["line_index"], meta["struct_index"], meta["img_id"])
        if size is None:
            raise RuntimeError(f"Image {pair_key} size missing: {meta}")
        # self.image_size_cache[image_path] = size
        return size

    # ====================== caption generator ======================
    def caption_generator(self):
        caption_files = sorted(
            [f for f in os.listdir(self.train_caption_root) if f.endswith(".jsonl")],
            key=lambda x: self.extract_num_caption_pair(x)
        )
        for file in caption_files:
            file_path = os.path.join(self.train_caption_root, file)
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)

    # ====================== 追加剩余 caption ======================
    def append_remaining_captions(self, caption_iter, output_file_paths):
        writers = [open(path, "a", encoding="utf-8") for path in output_file_paths]
        writer_cycle = cycle(writers)

        extra_count = 0
        while True:
            try:
                caption = next(caption_iter)
            except StopIteration:
                break   # 没有剩余 caption，直接退出

            fw = next(writer_cycle)
            fw.write(json.dumps(caption, ensure_ascii=False) + "\n")
            extra_count += 1

        for fw in writers:
            fw.close()
        print(f"额外追加 caption 数量：{extra_count}")

    # ====================== vqa 获取尺寸 ======================
    def get_size_from_vqa(self, jsonl_path, line_index, struct_index, img_id):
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
    parser = argparse.ArgumentParser(description="Build pair caption training dataset.")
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
