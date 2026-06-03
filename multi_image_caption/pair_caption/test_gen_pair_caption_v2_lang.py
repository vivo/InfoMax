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
from test_gen_pair_caption_prompt import zh_caption_prompt_single, en_caption_prompt_single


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
    if clean_img is None:
        return {}

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": clean_img},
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

def build_multimodal_input_pair(processor, img_a, img_b, text_prompt):
    clean_a = safe_image_path(img_a)
    clean_b = safe_image_path(img_b)
    if clean_a is None or clean_b is None:
        return {}

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": clean_a},
                {"type": "image", "image": clean_b},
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
        print(f"[警告] pair 图像解析失败: {e}")
        return {}

class CaptionGenerator:
    """封装 caption 推理"""

    def __init__(self, model_path, parallel_size=4, temperature=0.1, max_tokens=2048):
        self.processor = AutoProcessor.from_pretrained(model_path)
        # self.llm = LLM(model=model_path, tensor_parallel_size=parallel_size)
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=parallel_size,
            disable_mm_preprocessor_cache=True   # 关闭多模态缓存
        )
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    def prompt(self, lang, low_value_info=None):
        low_value_text = ""
        val = random.random()
        if low_value_info:
            if val < 0.3:   # 英文占比0.3
            # if lang == "英文":
                low_value_text = (
                        "\n-- The following are low-value, superficial details that should be avoided and must not be reflected in the caption:\n"
                        + "、".join(low_value_info)
                )
            else:
                low_value_text = (
                        "\n-- 以下是应避免关注的低价值表面信息（不要在 caption 中体现）：\n"
                        + "、".join(low_value_info)
                )

        # return zh_caption_prompt_pair_v4
        if val < 0.3:
        # if lang == "英文":
            return f"""
You will be given two images. Please generate a single, complete, logically coherent **English caption** that provides a joint description of both images.

**[Core Principles and Scope of Information]**  
Your task is to conduct a high-level comparative and relational analysis of the two images while ensuring extremely high information density and completeness of details.

1. **Focus on the core; ignore non-essential elements**:  
The description must focus **entirely and exclusively** on the **primary content itself** that conveys the core information in the images, such as main textual content, primary titles, key data, central arguments, or critical facts.  
For webpage or interface screenshots, **strictly ignore and never mention** the following elements, even if they appear structurally similar:
- Page framework elements (such as top navigation bars, menus, footer areas)  
- Standardized informational modules (such as registration records, copyright notices, auxiliary function areas)  
- Statistical and interactive elements (such as page view counts, edit counts, or links like “Beginner’s Guide,” “I Have a Question,” “Feedback,” etc.)  
- Any layout features, column names, or formatting characteristics unrelated to the core content (such as labels like “Table of Contents,” “Gallery,” “References,” etc.).

**Key requirement**: **It is strictly forbidden to treat superficial formal similarities—such as “similar page structure,” “both contain title/author/introduction modules,” or “both are entries from the same platform”—as core similarities or key differences in the content comparison.** All comparisons must be based on **substantive content**, not presentation form.

2. **Detailed informational grounding**: When describing each image’s core content, you must:
- **Provide detailed transcription**: For key textual information in the main content area (such as titles of works, names of people, core definitions, data, key assertions), transcribe them in detail. Do not use vague expressions like “for example,” “etc.,” or generalized summaries that omit original text.  
- **Explain relationships**: Clearly describe the logical relationships among core elements (e.g., “the work introduction explains…,” “the content is divided into the following aspects…”), but **do not redundantly mention the section or column names that merely serve as containers**.

3. **Objective description**: Only state objectively observable facts present in the images. Do not speculate or evaluate.

{low_value_text}

**[Caption Generation Structure Requirements]**  
Please generate a fluent paragraph following the structure below:

1. **High-level overview and common positioning**: Begin by identifying the **macro-level theme, field, or concept** to which the core content of both images belongs. This serves as the starting point for the joint analysis, based on substantive content.

2. **Detailed description of Image A**: Naturally introduce with phrasing such as “One of the materials involves…” and provide a **complete, detailed, objective description** of the first image’s core content. Focus on:
- What the **core subject or theme** is (e.g., a specific novel, person, or event).  
- **Transcription of key textual information** (e.g., book titles, personal names, core viewpoints, specific data).  
- The **main aspects or components** of the content (based on the content itself, not page sections).  
- (If applicable) its **primary nature, stance, or historical role**.

3. **Detailed description of Image B**: Naturally introduce with phrasing such as “The other material involves…” and provide an **equally complete and detailed objective description** of the second image. The descriptive dimensions should parallel those of Image A to facilitate substantive comparison.

4. **In-depth comparative and relational analysis (core section)**: Based on the detailed descriptions of substantive content above, conduct a deep analysis:
- **Core similarities**: Clearly identify the fundamental commonalities between the two in terms of **the essence of their subject matter, the historical/cultural/academic field they belong to, or the type of core issues they address**. Why are they comparable at the content level?  
- **Key differences and contrasts**: Analyze in depth the significant differences in **specific subject matter, historical context, character roles, core narratives/events, ideological themes, authorial style, or intended audience**, supporting each point with **content details** cited in the descriptions.  
- **Internal connections and complementarity**: Explain how these **content-based differences** together reveal a richer structure, lineage, or evolutionary trajectory within the overarching theme. For example, do they represent different branches of the same literary movement, different facets of the same historical period, or different manifestations of the same social issue? How do they **complement each other at the content level**, jointly constructing a more complete cognitive picture?

5. **Conclusion**: Based on the content comparison, briefly indicate the significance of this juxtaposition for understanding the **diversity and depth of the macro theme at the content level**, avoiding vague or empty summaries.

**[Language and Output]**  
- The language should be objective, concise, and information-dense, seamlessly integrating single-image details with comparative analysis.  
- Avoid sequential references such as “the first image” or “the left image”; distinguish them by content instead.  
- **Absolutely avoid** mentioning page layout, colors, column structures, or platform attributes and other non-core formal information. **Do not** treat formatting consistency as an analytical point.  
- The output must be **one coherent paragraph of English text**, containing only the final generated description.

**[Example]**  
“These two materials both focus on exploring key figures in the transformation of modern Chinese history.  
One of the materials centers on the book *The Great Transformation of the Ages: Eleven Key Figures Who Influenced Modern China*, written by Zeng Jixin and published by Guangxi Normal University Press in 2008. The book systematically analyzes eleven individuals—Hong Xiuquan, Zeng Guofan, Li Hongzhang, Zhang Zhidong, Yan Fu, Cixi, Kang Youwei, Liang Qichao, Sun Yat-sen, Yuan Shikai, and Song Jiaoren—aiming to reveal the dramatic transformations in Chinese society, politics, and intellectual life through their multidimensional life trajectories.  
The other material is a biographical encyclopedia entry whose core subject is **Bao Guangyou (1733–1790)**, a Qing-dynasty salt merchant. The entry provides a detailed account of his background, his business activities as a salt merchant, and his role and contributions within the Qing salt industry, offering a concrete case for understanding commercial capital and social structure in mid-Qing China.

The core similarity between the two lies in their historical examination of **active agents within the social structures of specific periods in Chinese history (from the Qing dynasty to the modern era)**.  
However, they differ in crucial ways: *The Great Transformation of the Ages* focuses on **national-level political and intellectual leaders** whose decisions and actions directly shaped the fate of the state, with a temporal focus on the turbulent period from the late Qing to the early Republic; the entry on Bao Guangyou, by contrast, concentrates on a **local commercial elite in the economic sphere**, whose influence was primarily confined to a specific industry and economic network in mid-Qing China.  
This contrast reveals two important dimensions of Chinese historical narrative: macro-level “grand history” emphasizes figures who altered national trajectories, while micro-level social and economic history highlights individuals and industries that formed the structural foundations of the era. The two form a **complementary relationship between macro and micro perspectives, and between political history and socio-economic history**.  
Placed side by side, they help illuminate that China’s modern transformation was not only a succession of elite political changes, but also the result of deeper socio-economic structural evolution; the commercial class represented by Bao Guangyou constituted part of the social foundation that figures such as Zeng Guofan and Li Hongzhang sought to preserve and reform through the Self-Strengthening Movement.”

Note: Output only the generated caption. Do not add any explanation or analysis.
"""
        else:
            return f"""
你将收到两张图片，请生成一段单一、完整、逻辑连贯的中文caption，对两张图片进行联合描述。

**【核心原则与信息范围】**
你的任务是：在对两张图片进行高层次对比与关联分析的同时，确保描述具有极高的信息密度和细节完整性。
1.  **聚焦核心，忽略非必要元素**：
描述重点应**完全且仅限**于图片中用于传达核心信息的**主体内容本身**，例如正文内容、主要标题、主要数据、核心论点或关键事实。
对于网页或界面截图，**严格忽略并绝不提及**以下内容，即使它们结构相似：
-- 页面框架元素（如顶部导航栏、菜单栏、页脚区域）
-- 标准化信息模块（如备案信息、版权声明、辅助功能区）
-- 统计与互动元素（如“词条统计”的浏览次数、编辑次数、“新手上路”、“我有疑问”、“投诉建议”等链接）
-- 任何与核心内容无关的版面布局、栏目名称（如“目录”、“图册”、“参考资料”等标签本身）或格式化特征。
**关键要求**：**严禁将“页面结构相似”、“都包含标题、作者、简介等模块”或“都属于同一平台的词条”等表面形式特征，作为内容对比分析中的“核心相同点”或“关键差异”**。对比必须基于**实质内容**，而非呈现形式。

2.  **详实的信息基础**：在对每张图片进行描述时，必须做到：
  -- **详细转写**：对于主体区域内的关键文字信息（如作品/人物名称、核心定义、数据、关键论断），应进行详细转写，不得使用“例如”、“等”或概括性语句省略原文。
  -- **说明关系**：清晰描述核心元素间的逻辑关系（如“作品简介阐述了...”、“内容分为以下几个部分...”），但**不赘述作为容器的栏目名称**。

3.  **客观描述**：仅陈述图像内容中可见的客观事实。不推测、不评价。

{low_value_text}

**【Caption 生成结构要求】**
请按以下结构生成一段流畅的段落：

1.  **高阶概括与共性定位**：开篇即点明两张图片的**核心内容**所共同归属的宏观主题、领域或概念。这是基于内容实质的联合分析起点。

2.  **对图A的详实描述**：以“其中一份内容/材料涉及...”或类似方式自然引入，对第一张图片的**核心内容进行完整、细致的客观描述**。重点包括：
  -- **核心对象/主题**是什么（如具体的小说、人物、事件）。
  -- **关键文本信息**的转写（如书名、人名、核心观点、具体数据）。
  -- 内容阐述的**主要方面或组成部分**（基于内容本身，而非页面板块）。
  -- （若适用）其**主要性质、主张或历史角色**。

3.  **对图B的详实描述**：以“另一份内容/材料则涉及...”或类似方式自然引入，对第二张图片进行**同样完整、细致的客观描述**。描述维度应与图A保持平行，便于进行实质内容对比。

4.  **深入的对比与关联分析（核心部分）**：基于前述对**实质内容**的详实描述，进行深度剖析：
  -- **核心相同点**：明确指出两者在**内容主题的本质、所属的历史/文化/学术领域、探讨的核心问题类型**等方面的根本共性。它们为何在内容上具有可比性？
  -- **关键差异与对比**：深入分析两者在**具体题材、时代背景、角色设定、核心情节/事迹、思想主旨、作者风格、受众定位**等方面的显著不同。差异点应具体，引用描述中的**内容细节**作为支撑。
  -- **内在联系与互补性**：阐述这些**内容上**的差异如何共同揭示了该宏观主题下更丰富的脉络、谱系或演变趋势。例如，它们是否代表了同一文学流派下的不同分支、同一历史时期的不同侧面、同一社会问题的不同呈现？它们如何从内容上**互补**，共同构建了一个更完整的认知图景？

5.  **收束**：可以基于内容对比，简要指出这种并置对于理解所述宏观主题在**内容层面**的多样性与深度的意义，但需基于前述分析，避免空泛总结。

**【语言与输出】**
-- 语言需客观、精炼、信息密集。将单图内容细节与对比分析无缝融合。
-- 避免使用“第一张图”、“左图”等顺序性指代，用内容本身来区分。
-- **绝对避免**提及页面布局、颜色、栏目结构、平台属性等非核心形式信息。**禁止**将页面格式一致性作为分析要点。
-- 输出应为一段**连贯的中文文本**，仅包含最终生成的描述。

**【示例】**
“这两份材料均聚焦于探讨中国近代历史变迁中的关键角色。
其中一份材料的核心是著作《千古大变局：影响近代中国的十一个关键人物》，该书由曾纪鑫所著，广西师范大学出版社于2008年出版。其内容系统地分析了洪秀全、曾国藩、李鸿章、张之洞、严复、慈禧、康有为、梁启超、孙中山、袁世凯、宋教仁这十一位人物，旨在通过他们多维度的生涯揭示近代中国社会、政治与思想领域的剧烈转型。
另一份材料则是一份人物传记词条，其核心对象是**鲍光猷（1733-1790）**，一位清代的盐商。词条详细介绍了他的生平背景、作为盐商的经营活动及其在清代盐业经济中的角色与贡献，为理解清代中期商业资本与社会结构提供了具体个案。

二者的核心相同点在于，它们都是对**中国特定历史时期（清代至近代）社会结构中的活跃分子**进行的历史性审视与研究。
然而，它们存在关键差异：前者《千古大变局》选取的是**全国性、高层级的政治与思想领袖**，他们的决策与行动直接塑造了国家命运，时间跨度集中于**晚清至民国初年**的剧变时代；后者鲍光猷的词条则聚焦于一位**地方性、经济领域的商业精英**，其影响主要在于**清代中期的特定行业与经济网络**。
这种差异揭示了中国历史叙事的两个重要维度：宏观的“大历史”叙事关注改变国家走向的巨人，而微观的社会经济史则关注构成时代基石的个体与行业。二者形成了一种**宏观与微观、政治史与社会经济史的互补关系**。
并置二者，有助于理解近代中国的转型不仅是精英政治的更迭，也是深层社会经济结构演变的结果，鲍光猷所代表的商业阶层实际上是曾国藩、李鸿章等人所推行洋务运动试图维系与改造的社会基础之一。
”

注意，最终只输出生成的 caption，不要添加任何解释或分析。
"""
    def prompt_single(self, lang, low_value_info=None):
        val = random.random()
        if val < 0.3:
        # if lang == "英文":
            return en_caption_prompt_single

        else:
            return zh_caption_prompt_single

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

def extract_low_value_info(meta):
    "递归获取，将非字符串元素转为字符串形式"
    try:
        raw = (
            meta.get("struct", {})
                .get("层级语义信息", {})
                .get("低价值表面信息", [])
        )

        def flatten(x):
            result = []
            if isinstance(x, list):
                for item in x:
                    result.extend(flatten(item))
            elif x is not None:
                result.append(str(x))
            return result

        return flatten(raw)

    except Exception:
        return []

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

# =========================
# pair batch 推理
# =========================
def gen_caption_batch_pair(generator, batch_inputs):
    inputs = []
    mapping = []
    results = []

    for item in batch_inputs:
        rec_idx = item["rec_idx"]
        meta_a = item["meta_a"]
        meta_b = item["meta_b"]
        self_pair = item.get("self_pair", False)
        lang = item.get("lang", "中文")

        res_idx = len(results)
        results.append({
            "rec_idx": rec_idx,
            "caption": ""
        })

        img_a = disk_mapping(meta_a["image_path"])
        img_b = disk_mapping(meta_b["image_path"])

        if not os.path.exists(img_a):
            print(f"[跳过] 图片不存在 path={img_a}")
            continue

        low_a = extract_low_value_info(meta_a)
        low_b = extract_low_value_info(meta_b)
        low_value_info = list(dict.fromkeys(low_a + low_b))

        # ===== 核心分支 =====
        if self_pair:
            # 单图 caption
            mm_input = build_multimodal_input_single(
                generator.processor,
                img_a,
                generator.prompt_single(lang, low_value_info)
            )
        else:
            # 双图 caption
            if not os.path.exists(img_b):
                print(f"[跳过] 图片不存在 path={img_b}")
                continue

            mm_input = build_multimodal_input_pair(
                generator.processor,
                img_a,
                img_b,
                generator.prompt(lang, low_value_info)
            )

        if not mm_input:
            print(f"[跳过] multimodal 构建失败")
            continue

        inputs.append(mm_input)
        mapping.append(res_idx)

    if inputs:
        outputs = generator.llm.generate(inputs, generator.sampling_params)
        for res_idx, out in zip(mapping, outputs):
            results[res_idx]["caption"] = out.outputs[0].text.strip()

    return results

# =========================
# 主流程（pair-only）
# =========================
def count_done_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)

def gen_caption_pair(input_jsonl, save_path, start_line=None, batch_size=32):    
    done_lines = count_done_lines(save_path)
    if start_line is not None:
        done_lines = start_line
    print(f"[Resume] 已完成 {done_lines} 行，将从第 {done_lines} 行继续")

    generator = CaptionGenerator(MODEL_PATH)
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
            batch_inputs.append({
                "rec_idx": rec_idx,
                "meta_a": record["meta_a"],
                "meta_b": record["meta_b"],
                "self_pair": record.get("self_pair", False),
                "lang": record.get("meta_a", {}).get("lang", "中文")
            })

            if len(batch_inputs) >= batch_size:
                batch_out = gen_caption_batch_pair(generator, batch_inputs)
                cap_map = {x["rec_idx"]: x["caption"] for x in batch_out}

                for idx, rec in batch_records:
                    rec["caption"] = cap_map.get(idx, "")
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")

                batch_records.clear()
                batch_inputs.clear()

    if batch_inputs:
        batch_out = gen_caption_batch_pair(generator, batch_inputs)
        cap_map = {x["rec_idx"]: x["caption"] for x in batch_out}
        for idx, rec in batch_records:
            rec["caption"] = cap_map.get(idx, "")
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

    gen_caption_pair(
        input_jsonl=args.input_jsonl,
        save_path=args.save_path,
        batch_size=4096
    )
