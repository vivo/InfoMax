import os
import json
from collections import defaultdict


# os.makedirs(output_dir, exist_ok=True)

def split_record(record):
    new_records = []

    examples = record.get("example", [])
    images = record.get("images", [])
    conversations = record.get("conversations", [])
    image_tokens = record.get("image_tokens", [])
    text_tokens = record.get("text_tokens", [])

    # --- 建立 image 索引映射 ---
    images_by_id = defaultdict(list)
    image_token_by_id = defaultdict(list)

    for idx, img in enumerate(images):
        img_id = img["id"]
        images_by_id[img_id].append(img)

        if idx < len(image_tokens):
            image_token_by_id[img_id].append(image_tokens[idx])

    # --- 建立 conversation 映射 ---
    conv_by_id = defaultdict(list)
    for conv in conversations:
        conv_by_id[conv["id"]].append(conv)

    # --- 按 example 顺序拆分 ---
    for idx, id_ in enumerate(examples):

        new_images = images_by_id.get(id_, [])
        new_image_tokens = image_token_by_id.get(id_, [])

        new_convs = conv_by_id.get(id_, [])

        # text_tokens 按 example 顺序一一对应
        new_text_tokens = []
        if idx < len(text_tokens):
            new_text_tokens = [text_tokens[idx]]

        total_tokens = sum(new_image_tokens) + sum(new_text_tokens)

        new_item = {
            "category": record.get("category"),
            "data_name": record.get("data_name"),
            "source": record.get("source"),
            "example": [id_],
            "images": new_images,
            "conversations": new_convs,
            "image_tokens": new_image_tokens,
            "text_tokens": new_text_tokens,
            "total_tokens": total_tokens
        }

        new_records.append(new_item)

    return new_records

def split_train_caption():
    input_dir = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train"     # 原始jsonl文件夹
    output_dir = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pair_caption_train_split"   # 拆分后的输出文件夹

    # 遍历文件夹中所有jsonl
    for filename in os.listdir(input_dir):
        if not filename.endswith(".jsonl"):
            continue

        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        with open(input_path, "r", encoding="utf-8") as fin, \
            open(output_path, "w", encoding="utf-8") as fout:

            for line in fin:
                record = json.loads(line.strip())
                split_records = split_record(record)

                for new_record in split_records:
                    fout.write(json.dumps(new_record, ensure_ascii=False) + "\n")

    print("拆分完成 ✅")



def count_images_in_file(file_path):
    """统计 jsonl 文件中 images 的总数量"""
    total_images = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line.strip())
            images = record.get("images", [])
            total_images += len(images)
    return total_images

def check_split_train_data():
    "检查拆分后的图片数量与占位符数量是否一致"
    input_dir = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train"
    output_dir = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pair_caption_train_split"

    # 遍历原始文件夹
    for filename in os.listdir(input_dir):
        if not filename.endswith(".jsonl"):
            continue

        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        if not os.path.exists(output_path):
            print(f"拆分后的文件不存在: {output_path}")
            continue

        original_count = count_images_in_file(input_path)
        split_count = count_images_in_file(output_path)

        if original_count == split_count:
            print(f"[✅] {filename}: 图片数量一致 → {original_count} 张")
        else:
            print(f"[❌] {filename}: 拆分前 {original_count} 张, 拆分后 {split_count} 张")
    

if __name__ == "__main__":
    split_train_caption()


