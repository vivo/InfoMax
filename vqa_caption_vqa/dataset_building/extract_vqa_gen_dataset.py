"""
Build VQA / VQA-caption / VQA-caption-VQA training datasets by replacing the
``vqa`` entries of a baseline shard with synthesised data.

Sub-commands
------------
extract-shards        Extract ``vqa`` records from a baseline shard directory
                      into fixed-size jsonl files (default 20000 lines each).
extract-with-lang     Extract records of given categories, attach a per-turn
                      language field, preserving the original directory tree.
find-baseline         Locate which baseline file/line each selected vqa record
                      came from (image-path based matching).
count-vqa             Count total / vqa lines in a shard directory.
build                 Replace baseline vqa entries with synthesised data and
                      emit the three training variants (vqa / vqa_caption /
                      vqa_caption_vqa).

All paths are passed via CLI arguments; no internal paths are hard-coded.
"""

import argparse
import copy
import json
import os
import random
import re
from collections import defaultdict

from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def detect_language(text: str) -> str:
    """Return ``"中文"`` if any CJK character is present, else ``"英文"``."""
    return "中文" if re.search(r"[\u4e00-\u9fff]", text) else "英文"


def extract_vqa_index(name: str) -> int:
    m = re.search(r"vqa_(\d+)\.jsonl", name)
    return int(m.group(1)) if m else -1


def extract_shard_index(name: str) -> int:
    m = re.search(r"(\d+)\.jsonl", name)
    return int(m.group(1)) if m else -1


def extract_vqa_caption_index(name: str) -> int:
    m = re.search(r"vqa_(\d+)_caption\.jsonl", name)
    return int(m.group(1)) if m else -1


def freeze_images(images):
    """Convert ``images`` (list[dict]) into a hashable, order-independent key."""
    frozen = [tuple(sorted(img.items())) for img in images]
    return tuple(sorted(frozen))


def iter_jsonl_files(root_dir: str):
    out = []
    for root, _dirs, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith(".jsonl"):
                out.append(os.path.join(root, f))
    return out


# ---------------------------------------------------------------------------
# Sub-command: extract-shards
# ---------------------------------------------------------------------------

def cmd_extract_shards(root_dir: str, save_dir: str, batch_size: int = 20000):
    """Extract ``vqa`` records and pack them into ``vqa_<i>.jsonl`` files."""
    os.makedirs(save_dir, exist_ok=True)
    files = iter_jsonl_files(root_dir)

    count = 0
    file_index = 1
    current_save_path = os.path.join(save_dir, f"vqa_{file_index}.jsonl")
    fw = open(current_save_path, "w", encoding="utf-8")
    total_vqa = 0

    for file in tqdm(files, desc="Processing files", total=len(files)):
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("category") == "vqa":
                    fw.write(line)
                    count += 1
                    total_vqa += 1

                    if count >= batch_size:
                        fw.close()
                        file_index += 1
                        current_save_path = os.path.join(
                            save_dir, f"vqa_{file_index}.jsonl"
                        )
                        fw = open(current_save_path, "w", encoding="utf-8")
                        count = 0

    fw.close()
    print(f"Done. {total_vqa} vqa records written to {file_index} files.")


# ---------------------------------------------------------------------------
# Sub-command: extract-with-lang
# ---------------------------------------------------------------------------

def cmd_extract_with_lang(target_category, root_dir: str, save_dir: str):
    """
    Recursively read ``root_dir``, keep records whose ``category`` is in
    ``target_category``, attach a per-conversation-id ``language`` field, and
    mirror the directory tree into ``save_dir``. Per-file and overall stats
    are written to ``<save_dir>/lens_count.txt``.
    """
    jsonl_files = iter_jsonl_files(root_dir)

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

                    # Per-conversation-id language detection (first 50 chars).
                    id_to_text = defaultdict(str)
                    for conv in data.get("conversations", []):
                        cid = conv.get("id")
                        val = conv.get("value", "")
                        if cid is None:
                            continue
                        if cid not in id_to_text or len(id_to_text[cid]) < 50:
                            id_to_text[cid] += val[:50]

                    data["language"] = {
                        cid: detect_language(t) for cid, t in id_to_text.items()
                    }

                    fw.write(json.dumps(data, ensure_ascii=False) + "\n")
                    vqa_lines += 1

            all_total_lines += total_lines
            all_vqa_lines += vqa_lines

            if vqa_lines == 0:
                os.remove(dst_path)

            lens_fw.write(
                f"{rel_path}\ttotal={total_lines}\tvqa={vqa_lines}\n"
            )

        lens_fw.write("\n" + "=" * 20 + "\n")
        lens_fw.write("ALL_FILES\n")
        lens_fw.write(f"total={all_total_lines}\n")
        lens_fw.write(f"vqa={all_vqa_lines}\n")

    print(f"Done. total={all_total_lines}, vqa={all_vqa_lines}")
    print(f"Stats written to: {lens_path}")


# ---------------------------------------------------------------------------
# Sub-command: find-baseline
# ---------------------------------------------------------------------------

def collect_selected_vqa_ids(selected_dir: str, max_vqa_index: int):
    """Collect ``frozen-images -> vqa_filename`` from selected vqa shards."""
    id_to_vqa_file = {}
    for fname in os.listdir(selected_dir):
        if extract_vqa_index(fname) > max_vqa_index:
            continue
        print(f"Collecting ids from {fname} ...")
        path = os.path.join(selected_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                id_to_vqa_file[freeze_images(data["images"])] = fname
    return id_to_vqa_file


def cmd_find_baseline(selected_vqa_dir: str, baseline_dir: str,
                      save_path: str, max_vqa_index: int):
    """
    For every record in ``selected_vqa_dir`` (limited to ``max_vqa_index``),
    locate its source baseline file/line by matching the ``images`` field.
    """
    id_to_vqa_file = collect_selected_vqa_ids(selected_vqa_dir, max_vqa_index)

    baseline_matches = defaultdict(list)
    files = iter_jsonl_files(baseline_dir)
    print(f"Scanning {len(files)} baseline files ...")

    for fp in tqdm(files, desc="Processing baseline files"):
        bf_name = os.path.basename(fp)
        with open(fp, "r", encoding="utf-8") as fr:
            for idx, line in enumerate(fr):
                data = json.loads(line)
                img_paths = freeze_images(data["images"])
                if img_paths in id_to_vqa_file:
                    baseline_matches[bf_name].append((idx, img_paths))

    with open(save_path, "w", encoding="utf-8") as fw:
        for bf, matches in baseline_matches.items():
            for line_idx, img_id in matches:
                record = {
                    "baseline_file": bf,
                    "line_index": line_idx,
                    "img_id": list(img_id),
                    "vqa_file": id_to_vqa_file[img_id],
                }
                fw.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Total matches: {sum(len(v) for v in baseline_matches.values())}")
    print(f"Matched baseline files: {len(baseline_matches)}")
    for bf, matches in baseline_matches.items():
        print(f"  {bf}: {len(matches)}")
    return baseline_matches


# ---------------------------------------------------------------------------
# Sub-command: count-vqa
# ---------------------------------------------------------------------------

def cmd_count_vqa(root_dir: str, min_shard_index: int = -1):
    """Count total and vqa-category lines in shards with index > min_shard_index."""
    files = [
        fp for fp in iter_jsonl_files(root_dir)
        if extract_shard_index(os.path.basename(fp)) > min_shard_index
    ]
    files.sort(key=lambda x: extract_shard_index(os.path.basename(x)))
    print(f"Counting over {len(files)} files ...")

    all_num = 0
    vqa_num = 0
    for f in tqdm(files, total=len(files)):
        with open(f, "r", encoding="utf-8") as fr:
            for line in fr:
                if not line.strip():
                    continue
                all_num += 1
                data = json.loads(line)
                if data.get("category") == "vqa":
                    vqa_num += 1
    print(f"vqa={vqa_num}, total={all_num}")


# ---------------------------------------------------------------------------
# Sub-command: build
# ---------------------------------------------------------------------------

class GenVQAData:
    """Replace baseline vqa entries with synthesised data; emit 3 variants:

    * ``vqa``               – plain replacement (drops language/captions fields)
    * ``vqa_caption``       – conversations rebuilt from caption text
    * ``vqa_caption_vqa``   – conversations rebuilt from synthesised QA pairs
    """

    BASE_KEYS = {
        "category", "conversations", "data_name", "example",
        "image_tokens", "images", "source", "text_tokens", "total_tokens",
    }

    def __init__(self, baseline_path: str, vqa_synthesis_path: str,
                 save_vqa_path: str, save_vqa_caption_path: str,
                 save_vqa_caption_vqa_path: str):
        self.baseline_path = baseline_path
        self.vqa_synthesis_path = vqa_synthesis_path
        self.save_vqa_path = save_vqa_path
        self.save_vqa_caption_path = save_vqa_caption_path
        self.save_vqa_caption_vqa_path = save_vqa_caption_vqa_path

    def ensure_data_keys(self, data):
        return set(data.keys()) == self.BASE_KEYS

    @staticmethod
    def _strip_aux(data):
        for k in ("language", "captions", "_original_index", "_original_file"):
            data.pop(k, None)

    def process_vqa(self, data):
        self._strip_aux(data)
        if not self.ensure_data_keys(data):
            print(f"process_vqa key mismatch: {data.keys()}")
        return data

    def process_vqa_caption(self, data):
        new_conversations = []
        for item in data["captions"]:
            d_id = item["id"]
            caption = item["caption"]
            lang = data["language"][d_id]
            if lang == "中文":
                prompt = random.choice([
                    "<image>\n请描述这张图",
                    "<image>\nGenerate the caption in Chinese:",
                ])
            else:
                prompt = "<image>\nGenerate the caption in English:"
            new_conversations.extend([
                {"from": "human", "id": d_id, "value": prompt},
                {"from": "gpt",   "id": d_id, "value": caption},
            ])

        data["category"] = "caption"
        data["conversations"] = new_conversations
        self._strip_aux(data)
        if not self.ensure_data_keys(data):
            print(f"process_vqa_caption key mismatch: {data.keys()}")
        return data

    def process_vqa_caption_vqa(self, data):
        new_conversations = []
        for item in data["captions"]:
            d_id = item["id"]
            qa = item.get("qa") or []
            for idx, v in enumerate(qa):
                if "question" not in v or "answer" not in v:
                    print(f"malformed qa entry for {d_id}: {v}")
                    return None
                question = ("<image>\n" + v["question"]) if idx == 0 else v["question"]
                new_conversations.extend([
                    {"from": "human", "id": d_id, "value": question},
                    {"from": "gpt",   "id": d_id, "value": v["answer"]},
                ])

        data["conversations"] = new_conversations
        self._strip_aux(data)
        if not self.ensure_data_keys(data):
            print(f"process_vqa_caption_vqa key mismatch: {data.keys()}")
        return data

    def iter_replacement_vqa(self, vqa_root):
        files = [
            os.path.join(vqa_root, f)
            for f in os.listdir(vqa_root)
            if f.endswith(".jsonl")
        ]
        files.sort(key=lambda x: extract_vqa_caption_index(os.path.basename(x)))

        for fp in files:
            with open(fp, "r", encoding="utf-8") as fr:
                for line in fr:
                    line = line.strip()
                    if not line:
                        continue
                    yield json.loads(line)

    def process_jsonl_with_vqa_replace(self, input_root, output_root,
                                       vqa_replace_root, process_func):
        vqa_iter = self.iter_replacement_vqa(vqa_replace_root)

        vqa_replaced = 0
        vqa_dropped = 0
        total_lines = 0

        all_files = iter_jsonl_files(input_root)
        all_files.sort(key=lambda x: extract_shard_index(os.path.basename(x)))

        for input_path in tqdm(all_files, total=len(all_files)):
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

                    if data.get("category") != "vqa":
                        fw.write(json.dumps(data, ensure_ascii=False) + "\n")
                        continue

                    try:
                        new_data = copy.deepcopy(next(vqa_iter))
                        out = process_func(new_data)
                        if out is None:
                            vqa_dropped += 1
                            continue
                        fw.write(json.dumps(out, ensure_ascii=False) + "\n")
                        vqa_replaced += 1
                    except StopIteration:
                        vqa_dropped += 1
                        continue

        print("\nSummary:")
        print(f"  total lines:   {total_lines}")
        print(f"  vqa replaced:  {vqa_replaced}")
        print(f"  vqa dropped:   {vqa_dropped}")

    def pipeline(self, data_name):
        if data_name == "vqa":
            print("--- building vqa dataset ---")
            self.process_jsonl_with_vqa_replace(
                self.baseline_path, self.save_vqa_path,
                self.vqa_synthesis_path, self.process_vqa,
            )
            print(f"vqa dataset saved to {self.save_vqa_path}")
        elif data_name == "vqa_caption":
            print("--- building vqa_caption dataset ---")
            self.process_jsonl_with_vqa_replace(
                self.baseline_path, self.save_vqa_caption_path,
                self.vqa_synthesis_path, self.process_vqa_caption,
            )
            print(f"vqa_caption dataset saved to {self.save_vqa_caption_path}")
        elif data_name == "vqa_caption_vqa":
            print("--- building vqa_caption_vqa dataset ---")
            self.process_jsonl_with_vqa_replace(
                self.baseline_path, self.save_vqa_caption_vqa_path,
                self.vqa_synthesis_path, self.process_vqa_caption_vqa,
            )
            print(f"vqa_caption_vqa dataset saved to {self.save_vqa_caption_vqa_path}")
        else:
            raise ValueError(f"unknown data_name: {data_name}")


def cmd_build(args):
    gen = GenVQAData(
        baseline_path=args.baseline_path,
        vqa_synthesis_path=args.vqa_synthesis_path,
        save_vqa_path=args.save_vqa_path,
        save_vqa_caption_path=args.save_vqa_caption_path,
        save_vqa_caption_vqa_path=args.save_vqa_caption_vqa_path,
    )
    for variant in args.variants:
        gen.pipeline(variant)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("extract-shards", help="extract vqa records into fixed-size shards")
    p1.add_argument("--root-dir", required=True)
    p1.add_argument("--save-dir", required=True)
    p1.add_argument("--batch-size", type=int, default=20000)

    p2 = sub.add_parser("extract-with-lang", help="extract records with language tagging")
    p2.add_argument("--root-dir", required=True)
    p2.add_argument("--save-dir", required=True)
    p2.add_argument("--categories", nargs="+", default=["vqa", "caption"])

    p3 = sub.add_parser("find-baseline", help="match selected vqa records back to baseline shards")
    p3.add_argument("--selected-vqa-dir", required=True)
    p3.add_argument("--baseline-dir", required=True)
    p3.add_argument("--save-path", required=True)
    p3.add_argument("--max-vqa-index", type=int, default=10**9)

    p4 = sub.add_parser("count-vqa", help="count total/vqa lines in a shard directory")
    p4.add_argument("--root-dir", required=True)
    p4.add_argument("--min-shard-index", type=int, default=-1)

    p5 = sub.add_parser("build", help="build training datasets by replacing vqa entries")
    p5.add_argument("--baseline-path", required=True)
    p5.add_argument("--vqa-synthesis-path", required=True)
    p5.add_argument("--save-vqa-path", required=True)
    p5.add_argument("--save-vqa-caption-path", required=True)
    p5.add_argument("--save-vqa-caption-vqa-path", required=True)
    p5.add_argument("--variants", nargs="+",
                    default=["vqa", "vqa_caption", "vqa_caption_vqa"],
                    choices=["vqa", "vqa_caption", "vqa_caption_vqa"])

    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "extract-shards":
        cmd_extract_shards(args.root_dir, args.save_dir, args.batch_size)
    elif args.cmd == "extract-with-lang":
        cmd_extract_with_lang(args.categories, args.root_dir, args.save_dir)
    elif args.cmd == "find-baseline":
        cmd_find_baseline(args.selected_vqa_dir, args.baseline_dir,
                          args.save_path, args.max_vqa_index)
    elif args.cmd == "count-vqa":
        cmd_count_vqa(args.root_dir, args.min_shard_index)
    elif args.cmd == "build":
        cmd_build(args)


if __name__ == "__main__":
    main()
