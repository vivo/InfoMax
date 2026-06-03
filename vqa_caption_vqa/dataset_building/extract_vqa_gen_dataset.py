import json
import os
from tqdm import tqdm
import random
import re
import copy
from collections import defaultdict


# 从数据集中提取vqa数据，2w条为一个文件
def main():
    files = []
    for root, dirs, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith(".jsonl"):
                files.append(os.path.join(root, f))
    
    batch_size = 20000     
    count = 0             
    file_index = 1        
    
    # 打开第一个输出文件
    current_save_path = os.path.join(save_dir, f"vqa_{file_index}.jsonl")
    fw = open(current_save_path, "w", encoding="utf-8")

    total_vqa = 0

    for file in tqdm(files, desc="Processing files", total=len(files)):
        # file_path = os.path.join(root_dir, file)

        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get('category') == 'vqa':
                    fw.write(line)
                    count += 1
                    total_vqa += 1

                    # 如果达到 batch_size，切换到下一个文件
                    if count >= batch_size:
                        fw.close()
                        file_index += 1
                        current_save_path = os.path.join(save_dir, f"vqa_{file_index}.jsonl")
                        fw = open(current_save_path, "w", encoding="utf-8")
                        count = 0

    fw.close()
    print(f"完成，共 {total_vqa} 条 vqa 数据，生成 {file_index} 个文件。")


# ---这次不2w为一个文件，而是生成与原文件同名的vq文件，同时写入语言-----
def detect_language(text):
    """包含中文字符则判定为中文，否则英文"""
    return "中文" if re.search(r'[\u4e00-\u9fff]', text) else "英文"

def extract_vqa_jsonl(target_category, root_dir, save_dir):
    """
    1. 递归读取 root_dir 下所有 jsonl 文件
    2. 提取 category == 'vqa' 的数据
    3. 为每条 vqa 数据新增 lang 字段（按 conversation id）
    4. 保持原始目录结构和文件名，写入 save_dir
    5. 统计每个文件 total / vqa 行数
    6. 统计整体 total / vqa 行数，写入 lens_count.txt
    """
    jsonl_files = []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".jsonl"):
                jsonl_files.append(os.path.join(root, f))

    os.makedirs(save_dir, exist_ok=True)
    lens_path = os.path.join(save_dir, "lens_count.txt")

    all_total_lines = 0
    all_vqa_lines = 0

    with open(lens_path, "w", encoding="utf-8") as lens_fw:
        for src_path in tqdm(jsonl_files, desc="Processing jsonl files"):
            rel_path = os.path.relpath(src_path, root_dir)
            dst_path = os.path.join(save_dir, rel_path)

            os.makedirs(os.path.dirname(dst_path), exist_ok=True)

            total_lines = 0
            vqa_lines = 0

            with open(src_path, "r", encoding="utf-8") as fr, \
                 open(dst_path, "w", encoding="utf-8") as fw:

                for line in fr:
                    total_lines += 1
                    data = json.loads(line)

                    if data.get("category") not in target_category:
                        continue

                    # ===== 语言检测逻辑 =====
                    id_to_text = defaultdict(str)
                    for conv in data.get("conversations", []):
                        cid = conv.get("id")
                        val = conv.get("value", "")
                        if cid is None:
                            continue

                        if cid not in id_to_text or len(id_to_text[cid]) < 50:
                            id_to_text[cid] += val[:50]

                    id_to_lang = {
                        cid: detect_language(text)
                        for cid, text in id_to_text.items()
                    }

                    # 写入 lang 字段（不覆盖已有字段可按需改）
                    data["language"] = id_to_lang

                    fw.write(json.dumps(data, ensure_ascii=False) + "\n")
                    vqa_lines += 1

            # 累加整体统计
            all_total_lines += total_lines
            all_vqa_lines += vqa_lines

            # 若该文件没有 vqa，删除空文件
            if vqa_lines == 0:
                os.remove(dst_path)

            # 单文件统计
            lens_fw.write(
                f"{rel_path}\ttotal={total_lines}\tvqa={vqa_lines}\n"
            )

        # 整体统计
        lens_fw.write("\n" + "=" * 20 + "\n")
        lens_fw.write("ALL_FILES\n")
        lens_fw.write(f"total={all_total_lines}\n")
        lens_fw.write(f"vqa={all_vqa_lines}\n")

    print("处理完成")
    print(f"整体 total 行数: {all_total_lines}")
    print(f"整体 vqa 行数:   {all_vqa_lines}")
    print(f"统计信息已写入: {lens_path}")

# ------------------------------------------------------------------------------------
# 根据现在已经构造出caption/vqa的数据，寻找对应的原baseline数据
def extract_number(f):
    match = re.search(r'vqa_(\d+).jsonl', f)  # vqa_249_caption-qwen3-30b_points-qwen3-30b
    return int(match.group(1)) if match else -1

def freeze_images(images):
    """
    把 images(list[dict]) 转成可 hash、顺序无关、值稳定的 key
    """
    frozen = []
    for img in images:
        # dict → 排序后的 tuple
        frozen.append(tuple(sorted(img.items())))
    # 多张图 → 排序后再 tuple，保证顺序无关
    return tuple(sorted(frozen))

# 收集前108个vqa文件的id
def vqa_data_select_ids():
    selected_dir = "/home/user/workspace/data/caption_to_vqa_20251224/vqa_2w"  #  [1,108]
    id_to_vqa_file = dict()  # key: id, value: vqa文件名
    for fname in os.listdir(selected_dir):
        if extract_number(fname) > 108:
            continue
        print(f"开始收集{fname}的id---")
        path = os.path.join(selected_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                img_paths = freeze_images(data['images'])
                # img_paths = frozenset(img['path'] for img in data['images'])
                # img_ids = frozenset(img['id'] for img in data['images'])
                # img_id = set()
                # for i in data['images']:
                #     img_id.add(i['id'])
                id_to_vqa_file[img_paths] = fname
                # print(id_to_vqa_file)
    return id_to_vqa_file

# 找到每条id对应的baseline文件名和行索引，并写入jsonl
def find_baseline_dataset(save_path):
    id_to_vqa_file = vqa_data_select_ids()
    baseline_dir = "/home/user/workspace/data/vqa_to_caption/baseline_100B_20251224/shard_dir"

    # 存储结果: key=baseline文件名, value=list of (line_index, img_id)
    baseline_matches = defaultdict(list)

    # 遍历baseline文件
    files = []
    for root, dirs, filenames in os.walk(baseline_dir):
        for f in filenames:
            if f.endswith(".jsonl"):
                files.append(os.path.join(root, f))

    print(f"找到 {len(files)} 个 baseline 文件，开始匹配...")
    
    for fp in tqdm(files, desc="Processing baseline files"):
        bf_name = os.path.basename(fp)
        with open(fp, "r", encoding="utf-8") as fr:
            for idx, line in enumerate(fr):
                data = json.loads(line)
                img_paths = freeze_images(data['images'])
                # img_paths = frozenset(img['path'] for img in data['images'])
                # img_ids = frozenset(img['id'] for img in data['images'])
                # img_id = set()
                # for i in data['images']:
                #     img_id.add(i['id'])
                # img_id = data['images'][0]['id']
                if img_paths in id_to_vqa_file:
                    baseline_matches[bf_name].append((idx, img_paths))

    # 写入jsonl文件，每条记录包含baseline文件名、行号和对应vqa文件
    with open(save_path, "w", encoding="utf-8") as fw:
        for bf, matches in baseline_matches.items():
            for line_idx, img_id in matches:
                record = {
                    "baseline_file": bf,
                    "line_index": line_idx,
                    "img_id": list(img_id),
                    "vqa_file": id_to_vqa_file[img_id]
                }
                fw.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 输出分布统计
    print(f"总匹配条数: {sum(len(v) for v in baseline_matches.values())}")
    print(f"匹配的 baseline 文件数量: {len(baseline_matches)}")
    print("每个baseline文件匹配条目数分布：")
    for bf, matches in baseline_matches.items():
        print(f"{bf}: {len(matches)} 条匹配")

    return baseline_matches

# --------------------------------------------------------------------------------------
# 统计baseline_100B前50个文件中的数据量
def extract_number_v2(f):
    match = re.search(r'(\d+).jsonl', f)  
    return int(match.group(1)) if match else -1

def count_baseline_100B_partial_data():
    root_dir = "/home/user/workspace/data/vqa_to_caption/baseline_100B_20251224/shard_dir"
    files = []
    for root, dirs, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith(".jsonl") and extract_number_v2(f) > 49:
                files.append(os.path.join(root, f))
    
    # 按数字排序
    files.sort(key=lambda x: extract_number_v2(os.path.basename(x)))

    print(f"统计到{len(files)}个文件")
    # print(files)

    all_num = 0
    vqa_num = 0
    for f in tqdm(files, total=len(files)):
        fr = open(f, "r", encoding="utf-8")
        # all_num += sum(1 for line in fr if line.strip())
        for line in fr:
            if not line.strip():
                continue
            all_num += 1 
            data = json.loads(line)
            if data['category'] == "vqa":
                vqa_num += 1
    print(f"共vqa:{vqa_num}; all_num:{all_num}")
    return

def count_vqa_2w_108_data():
    path = "/home/user/workspace/data/caption_to_vqa_20251224/vqa_2w"
    # path = "/home/user/workspace/data/caption_to_vqa_20251224/vqa_caption_qwen25_32B_qa_with_lang_fixed"
    vqa_num = 0
    for fname in os.listdir(path):
        if extract_number(fname) > 108:
            continue
        f_path = os.path.join(path, fname)
        fr = open(f_path, "r", encoding="utf-8")
        for line in fr:
            if not line.strip():
                continue
            vqa_num += 1

    print(f"共{vqa_num}条数据")


# baseine_100B的前50个文件[0,49]：共vqa:2160202; all_num:14006139。 【后50个文件：共vqa:2158232; all_num:14004451】 
# vqa_2w的前108个文件[1,108]：2160000条数据  【后108个文件：2158434条数据】
# 如果只是替换vqa数据，不需要考虑token一致，vqa 1对1替换即可

# 替换数据，构建数据集---------------------------------------------------
# 替换逻辑：读取baseline_100B的前50个文件，把vqa数据1对1替换为合成的vqa数据，由于原vqa数量大于合成的vqa数据，多余的原vqa数据删除，生成新的lens.txt文件。【后面如果想要另一半50B数据，直接后50个文件1对1替换后面合成的108个vqa文件, 此时新合成vqa数据多余原vqa数据，多余的直接加入】
# 替换时，生成三个文件：vqa，vqa_caption,vqa_caption_vqa
# vqa：删除language字段和captions字段
# vqa_caption：将captions中的caption构建成问答对，替换conversations；删除language字段和captions字段
# vqa_caption_vqa: 将captions中的qa字段替换conversations; 删除language字段和captions字段
class GenVQAData():
    def __init__(self):
        self.baseline_50B_path = "/home/user/workspace/data/caption_to_vqa_20251224/baseline_former_50B_20251224/shard_dir"
        # self.vqa_synthesis_path = "/home/user/workspace/data/caption_to_vqa_20251224/vqa_caption_qwen25_32B_qa_with_lang_fixed_fixed_v"
        # self.vqa_synthesis_path = "/home/user/workspace/data/caption_to_vqa_20260104/vqa_caption_qwen25_32B_with_lang"
        self.vqa_synthesis_path = "/home/user/workspace/data/caption_to_vqa_20260104/vqa_caption_qwen25_32B_qa_with_lang_fixed_fixed_filter-secondary-info"
        self.save_vqa_path = "/home/user/workspace/data/caption_to_vqa_20251224/train_dataset_20251224/50B_with_vqa/shard_dir"
        # self.save_vqa_caption_path = "/home/user/workspace/data/caption_to_vqa_20251224/train_dataset_20251224/50B_with_vqa_caption/shard_dir"
        self.save_vqa_caption_path = "/home/user/workspace/data/caption_to_vqa_20260104/train_dataset_20260104/50B_with_vqa_caption/shard_dir"
        # self.save_vqa_caption_vqa_path = "/home/user/workspace/data/caption_to_vqa_20251224/train_dataset_20251224/50B_with_vqa_caption_vqa_v/shard_dir"
        self.save_vqa_caption_vqa_path = "/home/user/workspace/data/caption_to_vqa_20260104/train_dataset_20260104/50B_with_vqa_caption_vqa/shard_dir"

    def ensure_data_keys(self, data):
        base_keys = {"category", "conversations", "data_name", "example", "image_tokens", "images", "source", "text_tokens", "total_tokens"}
        return set(data.keys()) == base_keys

    def process_vqa(self, data):  # 输入单条数据(已替换的新vqa数据)
        data.pop('language', None)
        data.pop('captions', None)
        data.pop('_original_index', None)
        data.pop('_original_file', None)
        if not self.ensure_data_keys(data):
            print(f"process_vqa_error: ensure_data_keys: {data}")
        return data

    def process_vqa_caption(self, data):
        new_conversations = []
        # id,caption
        for item in data['captions']:
            d_id, caption, lang = item['id'], item['caption'], data['language'][item['id']]
            conv = [{
                "from": "human",
                "id": d_id,
                "value": random.choice(["<image>\n请描述这张图", "<image>\nGenerate the caption in Chinese:"]) if lang == "中文" else "<image>\nGenerate the caption in English:"
            },
            {
                "from": "gpt",
                "id": d_id,
                "value": caption
            }]
            new_conversations.extend(conv)

        data['category'] = "caption"
        data['conversations'] = new_conversations
        data.pop('language', None)
        data.pop('captions', None)
        data.pop('_original_index', None)
        data.pop('_original_file', None)

        if not self.ensure_data_keys(data):
            print(f"process_vqa_error: ensure_data_keys: {data}")
        return data

    def process_vqa_caption_vqa(self, data):
        new_conversations = []
        # id, qa
        for item in data['captions']:
            d_id, qa = item['id'], item['qa']
            if not qa:
                continue
            for idx, v in enumerate(qa):
                if "question" not in v or "answer" not in v:
                    print("v error:\n")
                    print(f"{d_id}:{v}")
                    return
                conv = [{
                    "from": "human",
                    "id": d_id,
                    "value": "<image>\n"+v['question'] if idx == 0 else v['question']
                },
                {
                    "from": "gpt",
                    "id": d_id,
                    "value": v['answer']
                }]
                new_conversations.extend(conv)

        data['conversations'] = new_conversations
        data.pop('language', None)
        data.pop('captions', None)
        data.pop('_original_index', None)
        data.pop('_original_file', None)

        if not self.ensure_data_keys(data):
            print(f"process_vqa_error: ensure_data_keys: {data}")
        return data

    def extract_vqa_num(self, f):
        match = re.search(r'vqa_(\d+)_caption.jsonl', f)   # vqa_1_caption_qa.jsonl
        return int(match.group(1)) if match else -1
    
    def extract_baseline_num(self, f):
        match = re.search(r'(\d+).jsonl', f)   # vqa_1_caption_qa.jsonl
        return int(match.group(1)) if match else -1
    
    def iter_replacement_vqa(self, vqa_root):   # vqa_synthesis_path
        files = [
            os.path.join(vqa_root, f)
            for f in os.listdir(vqa_root)
            if f.endswith(".jsonl")
        ]
        files.sort(key=lambda x: self.extract_vqa_num(os.path.basename(x)))

        for fp in files:
            with open(fp, "r", encoding="utf-8") as fr:
                for line in fr:
                    line = line.strip()
                    if not line:
                        continue
                    yield json.loads(line)


    def process_jsonl_with_vqa_replace(self, 
        input_root: str,    # baseline_50B_path
        output_root: str,    # save_vqa_path
        vqa_replace_root: str,     # vqa_synthesis_path
        process_func
    ):
        vqa_iter = self.iter_replacement_vqa(vqa_replace_root)

        vqa_replaced = 0
        vqa_dropped = 0
        total_lines = 0
        c = 0

        # 获取所有 jsonl 文件
        all_files = []
        for root, dirs, files in os.walk(input_root):
            for fname in files:
                if fname.endswith(".jsonl"):
                    all_files.append(os.path.join(root, fname))

        # 按文件名排序，确保顺序一致
        all_files.sort(key=lambda x:  self.extract_baseline_num(os.path.basename(x))) 

        for input_path in tqdm(all_files, total=50):
            # if c == 1:   # debug
            #     break 
            rel_path = os.path.relpath(input_path, input_root)
            output_path = os.path.join(output_root, rel_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            print(f"Processing: {rel_path}")
            with open(input_path, "r", encoding="utf-8") as fr, \
                open(output_path, "w", encoding="utf-8") as fw:

                for line in fr:
                    line = line.strip()
                    if not line:
                        continue

                    total_lines += 1
                    data = json.loads(line)

                    # 非 vqa：原样写
                    if data.get("category") != "vqa":
                        fw.write(json.dumps(data, ensure_ascii=False) + "\n")  # debug
                        continue

                    # vqa：尝试替换
                    try:
                        new_data = copy.deepcopy(next(vqa_iter))
                        fw.write(json.dumps(process_func(new_data), ensure_ascii=False) + "\n")
                        vqa_replaced += 1
                    except StopIteration:
                        # 没有替换数据了 → 直接丢弃该 vqa
                        vqa_dropped += 1
                        continue
            c += 1

        print("\n处理完成统计：")
        print(f"  总行数: {total_lines}")
        print(f"  vqa 被替换: {vqa_replaced}")
        print(f"  vqa 被丢弃: {vqa_dropped}")

    def pipeline(self, data_name=None):
        if data_name == "vqa":
            print(f"-----生成vqa数据集------")
            self.process_jsonl_with_vqa_replace(input_root=self.baseline_50B_path, output_root=self.save_vqa_path,  vqa_replace_root=self.vqa_synthesis_path, process_func=self.process_vqa)
            print(f"vqa数据保存至{self.save_vqa_path}")

        elif data_name == "vqa_caption":
            print(f"-----生成vqa_caption数据集------")
            self.process_jsonl_with_vqa_replace(input_root=self.baseline_50B_path, output_root=self.save_vqa_caption_path,  vqa_replace_root=self.vqa_synthesis_path, process_func=self.process_vqa_caption)
            print(f"vqa_caption数据保存至{self.save_vqa_caption_path}")
        elif data_name == "vqa_caption_vqa":
            print(f"-----生成vqa_caption_vqa数据集------")
            self.process_jsonl_with_vqa_replace(input_root=self.baseline_50B_path, output_root=self.save_vqa_caption_vqa_path,  vqa_replace_root=self.vqa_synthesis_path, process_func=self.process_vqa_caption_vqa)
            print(f"vqa_caption_vqa数据保存至{self.save_vqa_caption_vqa_path}")

        return

if __name__ == '__main__':
    # root_dir = "/home/user/workspace/data/vqa_to_caption/baseline_100B/shard_dir"
    # root_dir = "/home/user/workspace/data/vqa_to_caption/baseline_100B_20251224/shard_dir"
    # root_dir = "/home/user/workspace/data/caption_to_vqa_20260109/200B_baseline_dataset/shard_dir"
    # root_dir = "/home/user/workspace/data/caption_to_vqa_20260109/100B/baseline_100B/shard_dir"
    # # # 保存目录（注意这里是目录不是文件路径）
    # # # save_dir = "/home/user/workspace/data/caption_to_vqa_20251224/vqa_2w"  
    # # save_dir = "/home/user/workspace/data/caption_to_vqa_20260109/vqa"
    # save_dir = "/home/user/workspace/data/caption_to_vqa_20260109/100B/ori_vqa_and_caption"
    # os.makedirs(save_dir, exist_ok=True)
    # # main()
    # target_category=["vqa", "caption"]
    # extract_vqa_jsonl(target_category, root_dir, save_dir)

    # ----------------------------------------------------------------
    # save_path = "/home/user/workspace/data/caption_to_vqa_20251224/train_dataset_20251230/vqa_2w_former108_to_baseline_mapping.jsonl"
    # result = find_baseline_dataset(save_path)

    # count_baseline_100B_partial_data()
    # count_vqa_2w_108_data()

    # ----------------------------------------------------------------
    # 构建训练集
    generator = GenVQAData()
    generator.pipeline(data_name='vqa')
    generator.pipeline(data_name='vqa_caption')
    generator.pipeline(data_name='vqa_caption_vqa')