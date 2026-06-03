import json
from collections import defaultdict


def debug_original(file_path):
    missing_conv_ids = []
    extra_image_ids = []
    duplicate_examples = 0

    with open(file_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            record = json.loads(line)

            examples = record.get("example", [])
            conversations = record.get("conversations", [])
            images = record.get("images", [])

            example_set = set(examples)
            conv_id_set = set(c["id"] for c in conversations)
            image_id_set = set(img["id"] for img in images)

            # 1️⃣ example里有，但对话里没有
            for eid in example_set:
                if eid not in conv_id_set:
                    missing_conv_ids.append((line_no, eid))

            # 2️⃣ image里有，但example里没有
            for iid in image_id_set:
                if iid not in example_set:
                    extra_image_ids.append((line_no, iid))

            # 3️⃣ example重复
            if len(examples) != len(example_set):
                duplicate_examples += 1

    print("=== 诊断结果 ===")
    print(f"缺少对话的 example 数量: {len(missing_conv_ids)}")
    print(f"image中存在但不在example里的id数量: {len(extra_image_ids)}")
    print(f"example重复的行数: {duplicate_examples}")

    return missing_conv_ids[:5], extra_image_ids[:5]


import json

def check_conversations(sample):
    conversations = sample.get("conversations", [])

    if not conversations:
        return True

    if len(conversations) % 2 != 0:
        return True

    if conversations[0].get("from") != "human":
        return True

    for i, conv in enumerate(conversations):
        role = conv.get("from")

        if role not in ["human", "gpt"]:
            return True

        if i % 2 == 0 and role != "human":
            return True

        if i % 2 == 1 and role != "gpt":
            return True

    return False

def main(file_path):
    "检查对话是否human、gpt交替且偶数"
    bad_samples = []
    total = 0

    with open(file_path, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(f, 1):
            total += 1
            try:
                sample = json.loads(line)
            except Exception as e:
                bad_samples.append({
                    "example_id": f"json_error_line_{line_id}",
                    "data": line.strip()
                })
                continue

            if check_conversations(sample):
                example_ids = sample.get("example", [])
                if example_ids:
                    bad_samples.append({
                        "example_id": example_ids,
                        "data": sample
                    })
                else:
                    bad_samples.append({
                        "example_id": f"line_{line_id}",
                        "data": sample
                    })

    print("错误样本数量:", len(bad_samples))
    print("\n错误样本详情：")
    for entry in bad_samples:
        print("====")
        print("Example ID:", entry["example_id"])
        print("Data:", json.dumps(entry["data"], ensure_ascii=False))


def check_image_placeholders(jsonl_path):
    "检查占位符<image>的数量与图片的数量是否一致：当images字段中两个连续位置id相等时（ch），可能会后一张图覆盖前一张图"
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"Line {line_num}: JSON decode error")
                continue

            # 统计 conversations 中 <image> 出现的次数
            convs = data.get("conversations", [])
            image_count_in_text = sum(conv.get("value", "").count("<image>") for conv in convs)

            # images 字段中图片数量
            images_field_count = len(data.get("images", []))

            if image_count_in_text != images_field_count:
                print(f"Line {line_num} mismatch!")
                print(f"Data Name: {data.get('data_name')}")
                print(f"<image> placeholders in conversation: {image_count_in_text}")
                print(f"images field count: {images_field_count}")
                print("Full data:", json.dumps(data, ensure_ascii=False, indent=2))
                print("-" * 80)
    print(f"占位符数量一致")


if __name__ == "__main__":
    for i in range(100):
        file_path = f"/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pairs_caption_train_split_add_vqa/pairs_batch{i}_caption.jsonl"
        print(f"file_path: {file_path}")
        main(file_path)
        check_image_placeholders(file_path)

    # 使用示例
    # f = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pairs_caption_train_split_add_vqa/pairs_batch1_caption.jsonl"
    # # f = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pairs_caption_train_split_add_vqa_train/pairs_batch1_caption.jsonl"
    # # f = "/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pair_caption_train_split/pairs_batch0_caption.jsonl"
    # check_image_placeholders(f)