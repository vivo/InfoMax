# ori文件中vqa数据保留 # /home/user/workspace/data/caption_to_vqa_20260109/100B/ori_vqa_and_caption/00000/0.jsonl

# 新caption中，如果是单图caption，含有vqa图片路径则去掉这条数据；两图caption,只含有一张vqa图片路径则去掉这条数据，但是相应的另一个caption图片路径将原caption数据补充上去；两张都是vqa图片路径则直接去掉；否则保留

# 两种数据一起组成新的文件，保存
from collections import defaultdict
import json

def main(x):
    string_num = f"{x:05d}"
    ori_file = f"/home/user/workspace/data/caption_to_vqa_20260109/100B/ori_vqa_and_caption/{string_num}/{x}.jsonl"
    pair_caption_file = f"/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pair_caption_train_split/pairs_batch{x}_caption.jsonl"
    output_file = f"/home/user/workspace/data/caption_to_vqa_20260109/100B/pair_caption_train_split_vqa_0303/pairs_caption_train_split_add_vqa/pairs_batch{x}_caption.jsonl"

    print(f"开始处理 {ori_file}")

    # ----------------------------
    # 拆分原 ori_file 文件
    # ----------------------------
    vqa_image_paths = set()
    split_vqa_records = []

    caption_image_paths = set()
    split_caption_records_dict = {}

    with open(ori_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            category = data.get("category")
            images = data.get("images", [])
            text_tokens = data.get("text_tokens", [])
            image_tokens = data.get("image_tokens", [])

            if category == "vqa":
                convs = data.get("conversations", [])
                img_map = defaultdict(list)
                text_tokens_map = defaultdict(list)
                image_tokens_map = defaultdict(list)
                for i, img in enumerate(images):
                    img_map[img["id"]].append(img)
                    text_tokens_map[img["id"]].append(text_tokens[i])
                    image_tokens_map[img["id"]].append(image_tokens[i])

                # current_id = None
                # current_block = []

                # for conv in convs:
                #     conv_id = conv["id"]
                #     if conv_id != current_id:
                #         # 保存上一块
                #         if current_block and current_id in img_map:
                #             if len(current_block) % 2 != 0:
                #                 print(f"对话非偶数轮数：{current_id}")
                #                 return
                #             # 对每个重复图片都生成一条记录
                #             for idx, img in enumerate(img_map[current_id]):
                #                 rec = {
                #                     "category": "vqa",
                #                     "data_name": data.get("data_name", ""),
                #                     "source": data.get("source",""),
                #                     "images": [img],
                #                     "conversations": current_block,
                #                     "text_tokens": [text_tokens_map[current_id][idx]],
                #                     "image_tokens": [image_tokens_map[current_id][idx]],
                #                     "total_tokens": text_tokens_map[current_id][idx] + image_tokens_map[current_id][idx]
                #                 }
                #                 split_vqa_records.append(rec)
                #                 vqa_image_paths.add(img["path"])
                #         current_block = [conv]
                #         current_id = conv_id
                #     else:
                #         current_block.append(conv)

                # # 保存最后一条连续块
                # if current_block and current_id in img_map:
                #     if len(current_block) % 2 != 0:
                #         print(f"对话非偶数轮数：{current_id}")
                #         return
                #     for idx, img in enumerate(img_map[current_id]):
                #         rec = {
                #             "category": "vqa",
                #             "data_name": data.get("data_name", ""),
                #             "source": data.get("source",""),
                #             "images": [img],
                #             "conversations": current_block,
                #             "text_tokens": [text_tokens_map[current_id][idx]],
                #             "image_tokens": [image_tokens_map[current_id][idx]],
                #             "total_tokens": text_tokens_map[current_id][idx] + image_tokens_map[current_id][idx]
                #         }
                #         split_vqa_records.append(rec)
                #         vqa_image_paths.add(img["path"])

                # 假设每个 data 里只有一个 id（和原逻辑一致）
                if not img_map:
                    continue

                # current_id = list(img_map.keys())[0]
                # imgs = img_map[current_id]
                for current_id, imgs in img_map.items():

                    # 1️⃣ 只取当前 id 的对话
                    convs_for_id = [c for c in convs if c.get("id") == current_id]

                    if not convs_for_id:
                        continue

                    image_blocks = []
                    current_block = []

                    for conv in convs_for_id:

                        # 如果是新的图片开始
                        if (
                            conv["from"] == "human"
                            and "<image>" in conv["value"]
                        ):
                            # 保存上一个 block
                            if current_block:
                                image_blocks.append(current_block)
                            current_block = [conv]
                        else:
                            current_block.append(conv)

                    if current_block:
                        image_blocks.append(current_block)

                    # 2️⃣ 严格校验 block 结构
                    valid_blocks = []

                    for block in image_blocks:

                        # 必须偶数轮
                        if len(block) % 2 != 0:
                            print(f"❌ 非偶数轮 id={current_id}")
                            continue

                        # 必须 human/gpt 交替
                        ok = True
                        for i, turn in enumerate(block):
                            if i % 2 == 0 and turn["from"] != "human":
                                ok = False
                            if i % 2 == 1 and turn["from"] != "gpt":
                                ok = False
                        if not ok:
                            print(f"❌ 角色未交替 id={current_id}")
                            continue

                        # 只有第一句 human 含 <image>
                        if "<image>" not in block[0]["value"]:
                            print(f"❌ 首句无 <image> id={current_id}")
                            continue

                        for t in block[1:]:
                            if "<image>" in t["value"]:
                                print(f"❌ 非首句出现 <image> id={current_id}")
                                ok = False
                                break
                        if not ok:
                            continue

                        valid_blocks.append(block)

                    # 3️⃣ 数量匹配校验
                    if len(valid_blocks) != len(imgs):
                        print(
                            f"⚠ 图片数和合法 block 数不匹配: "
                            f"id={current_id}, imgs={len(imgs)}, blocks={len(valid_blocks)}"
                        )
                        continue

                    # 4️⃣ 一一对应生成 record
                    for idx, block in enumerate(valid_blocks):

                        img = imgs[idx]

                        rec = {
                            "category": "vqa",
                            "data_name": data.get("data_name", ""),
                            "source": data.get("source", ""),
                            "images": [img],
                            "conversations": block,
                            "text_tokens": [text_tokens_map[current_id][idx]],
                            "image_tokens": [image_tokens_map[current_id][idx]],
                            "total_tokens": text_tokens_map[current_id][idx] + image_tokens_map[current_id][idx]
                        }

                        split_vqa_records.append(rec)
                        vqa_image_paths.add(img["path"])

            elif category == "caption":
                img_map = defaultdict(list)
                text_tokens_map = defaultdict(list)
                image_tokens_map = defaultdict(list)
                for i, img in enumerate(images):
                    img_map[img["id"]].append(img)
                    text_tokens_map[img["id"]].append(text_tokens[i])
                    image_tokens_map[img["id"]].append(image_tokens[i])

                current_id = None
                current_block = []

                convs = data.get("conversations", [])
                for conv in convs:
                    conv_id = conv.get("id")
                    if conv_id != current_id:
                        # 保存上一块
                        if current_block and current_id in img_map:
                            if len(current_block) % 2 != 0:
                                print(f"对话非偶数轮数：{current_id}")
                                return
                            for idx, img in enumerate(img_map[current_id]):
                                record = {
                                    "category": "caption",
                                    "data_name": data.get("data_name", ""),
                                    "source": data.get("source", ""),
                                    "images": [img],
                                    "conversations": current_block,
                                    "text_tokens": [text_tokens_map[current_id][idx]],
                                    "image_tokens": [image_tokens_map[current_id][idx]],
                                    "total_tokens": text_tokens_map[current_id][idx] + image_tokens_map[current_id][idx]
                                }
                                split_caption_records_dict[img["path"]] = record
                                caption_image_paths.add(img["path"])
                        current_block = [conv]
                        current_id = conv_id
                    else:
                        current_block.append(conv)

                # 保存最后一条连续块
                if current_block and current_id in img_map:
                    if len(current_block) % 2 != 0:
                        print(f"对话非偶数轮数：{current_id}")
                        return
                    for idx, img in enumerate(img_map[current_id]):
                        record = {
                            "category": "caption",
                            "data_name": data.get("data_name", ""),
                            "source": data.get("source", ""),
                            "images": [img],
                            "conversations": current_block,
                            "text_tokens": [text_tokens_map[current_id][idx]],
                            "image_tokens": [image_tokens_map[current_id][idx]],
                            "total_tokens": text_tokens_map[current_id][idx] + image_tokens_map[current_id][idx]
                        }
                        split_caption_records_dict[img["path"]] = record
                        caption_image_paths.add(img["path"])

    print(f"拆分后的 VQA 记录数: {len(split_vqa_records)}, 图片数: {len(vqa_image_paths)}")
    print(f"原 Caption 图片数: {len(caption_image_paths)}")

    # ----------------------------
    # 处理 pair_caption_file
    # ----------------------------
    final_records = []

    with open(pair_caption_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            images = data.get("images", [])
            paths = [img["path"] for img in images]

            if len(paths) == 1:
                if paths[0] in vqa_image_paths:
                    continue
                final_records.append(data)
            elif len(paths) == 2:
                path0_in_vqa = paths[0] in vqa_image_paths
                path1_in_vqa = paths[1] in vqa_image_paths
                path0_in_caption = paths[0] in caption_image_paths
                path1_in_caption = paths[1] in caption_image_paths

                if path0_in_vqa and path1_in_vqa:
                    continue
                elif (path0_in_vqa and path1_in_caption):
                    final_records.append(split_caption_records_dict[paths[1]])
                elif (path1_in_vqa and path0_in_caption):
                    final_records.append(split_caption_records_dict[paths[0]])
                elif path0_in_caption and path1_in_caption:
                    final_records.append(data)

    # ----------------------------
    # 合并 VQA + 处理后的 pair_caption → 输出
    # ----------------------------
    all_records = split_vqa_records + final_records

    with open(output_file, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ----------------------------
    # 最终统计
    # ----------------------------
    single_caption_count = sum(1 for r in final_records if len(r["images"]) == 1)
    two_image_count = sum(1 for r in final_records if len(r["images"]) == 2)
    multi_image_count = sum(1 for r in final_records if len(r["images"]) > 2)

    final_image_paths = set()
    for r in all_records:
        for img in r["images"]:
            final_image_paths.add(img["path"])

    print("\n=== 最终统计 ===")
    print(f"拆分后的 VQA 记录数: {len(split_vqa_records)}, 图片数: {len(vqa_image_paths)}")
    print(f"处理后的 pair_caption 记录数: {len(final_records)}, 图片数: {len(final_image_paths) - len(vqa_image_paths)}")
    print(f"新数据中单图 caption 数量: {single_caption_count}")
    print(f"新数据中两图 caption 数量: {two_image_count}")
    print(f"新数据中多图 caption 数量: {multi_image_count}")
    print(f"总记录数 (VQA + pair_caption): {len(all_records)}")
    print(f"成功保存：{output_file}")


if __name__ == "__main__":
    for i in range(100):
        main(i)
    print("完成")

    # vqa数据保持原样，只修改caption数据