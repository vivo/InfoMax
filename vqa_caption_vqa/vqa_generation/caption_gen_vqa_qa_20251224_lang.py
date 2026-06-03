from openai import OpenAI
from policy_model_service_models import Model_policy
import re
import ast
import json
import argparse
from sentence_transformers import SentenceTransformer
import numpy as np
from vllm import LLM, SamplingParams

"直接生成qa再验证qa合理性"


def extract_list(str_list):
    global parse_fail_count
    if str_list is None:
        return []
    str_list = str_list.strip()
    if str_list == "[]":
        return []

    str_list = str_list.strip()
    str_list = re.sub(r'^\s*输出[:：]\s*', '', str_list)
    str_list = str_list.strip()
    if str_list.startswith("```json"):
        str_list = str_list[8:]
    if str_list.endswith("```"):
        str_list = str_list[:-3]

    match = re.search(r"\[\s*{[\s\S]*?}\s*]", str_list)
    if match:
        json_str = match.group(0)
        try:
            return json.loads(json_str)
        except Exception:
            print("JSON 解析失败：", json_str)
            return []
    else:
        print("未找到 JSON 列表！")   
        return []

class VQAGenerator:
    """基于 caption 生成 VQA"""
    def __init__(self, model_name, parallel_size, temperature=0.7, max_tokens=2048):
        # self.llm = LLM(model=model_path, tensor_parallel_size=parallel_size)
        self.mp = Model_policy(llm_name=model_name, parallel_size=parallel_size)
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    def gen_qa(self, captions, langs):
        # step1:生成qa对
        prompts = []
        results = []
        empty_index = set()

        for i, (cap, lang) in enumerate(zip(captions, langs)):
            if cap is None or str(cap).strip() == "" or str(cap).strip() == "[]":
                empty_index.add(i)
                results.append("[]")  # 占位
                continue
# 【全局问题要求】
# 1. 全局问题不少于 1 条，用于引导对整张图片主要内容的整体概述。
# 2. 问题是对图片的概括性提问，答案像百科或说明性文字，信息集中、表述完整，可根据图片实际情况综合概述：
# --图片展示的主体对象
# --主体的核心属性或基本背景
# --图片的主要信息模块或内容重点
# --图片整体用途或所表达的核心信息
# 3. 答案应为1个自然段，明显短于原描述但显著长于一句话概括，避免逐条罗列。
            if lang == "中文":
                prompt_all = f"""
请根据给定的【图片描述】生成高质量的中文视觉问答（VQA）数据，问题与答案必须完全基于图片描述中明确给出的客观信息，不得引入任何主观判断、推测性内容或描述中未出现的信息。

【通用约束（适用于所有问答）】
1. 所有问题必须能够从图片描述中直接推导出唯一且明确的答案，不得依赖常识补充或隐含推理。
2. 允许使用的信息类型仅限于：
--明确提到的物体
--可直接观察到的属性（如颜色、形状、材质、状态等）
--明确给出的数量、位置关系、空间关系或交互关系（如“在……旁边”“位于……前面”）
3. 严禁生成以下内容：
--情绪、氛围、审美评价
--意图、心理状态、未来行为
--含有不确定性的表述（如“可能”“似乎”“推测”等）
4. 对于网页或界面截图，默认不对以下信息进行问答，除非它们本身构成主要信息：
--顶部导航栏、菜单栏
--页脚区域
--备案信息、版权声明、法律条款
--辅助功能区、统计信息、装饰性元素
--页面底部的“词条统计”区域，如“浏览次数”和“编辑次数”等信息
--页面底部的“新手上路”“我有疑问”“投诉建议”等链接
--链接内容“条注销信息”、“国家企业信用信息公示系统”
--参考资料链接、参考资料的引用日期
--词条图册、词条内容
--按钮如“播报、讨论、上传视频”
--互动图标如“收藏、分享、点赞”
--编辑提示框的内容如“本词条缺少信息栏，补充相关内容使词条更完整，还能快速升级，赶紧来编辑吧！”

【问答数量与结构要求】
1. 总问答对数量控制在 5–15 条，优先保证质量，不强行凑数。
2. 问题需同时包含 全局问题 和 细节问题，其中细节问题数量应显著多于全局问题。

【全局问题要求】
1. 全局问题不少于 1 条，用于引导对整张图片主要内容的整体概述。
2. 问题是对图片的概括性提问，答案可以理解为【图片描述】的简述版。
3. 答案应为1个自然段，短于原描述但显著长于一句话概括，避免逐条罗列。

【细节问题要求】
1. 细节问题应针对图片描述中具体且明确的细节信息进行提问，如：
--单个物体的属性、状态或数量
--明确描述的空间位置或相对关系
--明确出现的人物、物体之间的交互关系
2. 细节问题应尽量覆盖图片描述中的不同关键信息，但不要求穷举所有细节。
3. 细节问题应优先关注对理解图片内容具有信息价值的关键信息，避免不必要或训练价值较低的细节询问；
例如：对于页面类图片，应重点围绕页面的主要文字或核心信息提问，而非页面布局或装饰性元素。
4. 不同细节问题应尽量对应不同的信息点或属性维度，避免信息重复或高度重叠。
5. 细节问题的答案必须准确、简洁，以名词、数量或明确关系为主，不添加额外解释、修饰或推断性内容。
6. 避免生成以下细节问题：
--信息重复或高度相似的问题
--训练价值低、仅为凑数量的问题

【输出格式】
请以JSON列表格式输出，每个元素包含 "question" 和 "answer" 字段: [{{"question": "具体的问题", "answer": "对应的回答"}}]
请仅返回JSON列表，不要添加任何额外说明、标题或解释。

【图片描述】
{cap}

【示例】
图片描述："一株高约60厘米的仙人掌，茎呈绿色圆柱状，表面有明显的刺状结构，顶部开着三朵粉色小花，花瓣向外展开，花蕊为黄色。仙人掌生长在一片广阔的沙漠中，沙地呈浅黄色，散布着大小不一的岩石，靠近仙人掌的一块岩石呈灰色，表面有些粗糙和裂纹。远处可以看到缓缓起伏的沙丘，天色为浅蓝色，阳光从左上方照射下来，投射出长长的影子。整个环境干燥、空旷，没有其他植被，但空气中可见微小的沙尘漂浮，营造出典型的沙漠景观。"
输出：
[
    {{"question": "这张图片展示了怎样的自然环境和整体景观？", "answer": "图片展示了一片干燥、空旷的沙漠环境，中间是一株高约60厘米的绿色仙人掌，顶部开着三朵粉色小花，周围散布着灰色岩石，远处有缓缓起伏的沙丘，天空浅蓝，阳光从左上方照射，整体表现为一幅沙漠景观。"}},
    {{"question": "图片中仙人掌的高度和形状是什么？", "answer": "高约60厘米，茎呈绿色圆柱状"}},
    {{"question": "仙人掌的顶部有什么特征？", "answer": "开着三朵粉色小花，花瓣向外展开，花蕊为黄色"}},
    {{"question": "仙人掌表面有什么特征？", "answer": "表面有明显的刺状结构"}},
    {{"question": "靠近仙人掌的岩石是什么颜色及表面特征？", "answer": "灰色，表面粗糙，有裂纹"}},
    {{"question": "远处的地形是什么？", "answer": "缓缓起伏的沙丘"}},
    {{"question": "沙漠环境中沙地的颜色是什么？", "answer": "浅黄色"}},
    {{"question": "阳光从哪个方向照射？", "answer": "从左上方照射"}},
    {{"question": "空气中有什么明显现象？", "answer": "微小沙尘漂浮"}}
]
"""
            else:
                prompt_all = f"""
Please generate high-quality English Visual Question Answering (VQA) data based on the given [Image Description]. All questions and answers must be strictly grounded in the explicit, objective information provided in the image description. Do not introduce any subjective judgments, speculative content, or information not present in the description.

[General Constraints (Applicable to All Q&A)]
1. All questions must be answerable with a single, clear, and unambiguous answer that can be directly derived from the image description, without relying on common sense supplementation or implicit reasoning.
2. The only allowed information types are:
-- Explicitly mentioned objects
-- Directly observable attributes (such as color, shape, material, state, etc.)
-- Explicitly stated quantities, positional relationships, spatial relationships, or interaction relationships (e.g., “next to…”, “in front of…”)
3. The following content is strictly prohibited:
-- Emotions, atmosphere, or aesthetic evaluations
-- Intentions, psychological states, or future behaviors
-- Uncertain expressions (such as “may”, “seems”, “speculates”, etc.)
4. For web pages or interface screenshots, do not answer questions about the following information by default, unless they themselves constitute main content:
-- Top navigation bar, menu bar
-- Footer area
-- Registration information, copyright notices, legal disclaimers
-- Auxiliary function areas, statistics, decorative elements
-- The "entry statistics" area at the bottom of the page, such as "view count" and "edit count"
-- Links at the bottom of the page, such as "Getting Started," "I have a question," "Complaints and Suggestions"
-- Link contents like "Registration information," "National Enterprise Credit Information Publicity System"
-- Reference links, reference dates
-- Entry galleries, entry content
-- Buttons such as "Broadcast," "Discuss," "Upload Video"
-- Interactive icons such as "Favorite," "Share," "Like"
-- Editing prompt content such as "This entry lacks an information section. Add relevant content to make the entry more complete and quickly level up. Start editing now!"

[Number and Structure Requirements]
1. The total number of Q&A pairs should be controlled between 5 and 15, prioritizing quality over quantity.
2. Questions must include both global questions and detail-oriented questions, with detail-oriented questions significantly outnumbering global questions.

[Global Question Requirements]
1. Include **at least one global question** to prompt an overall description of the main content of the entire image.
2. The questions should be **general and summarizing**, with answers that can be understood as a concise version of the image description.
3. Answers should be **one natural paragraph**, shorter than the original description but significantly longer than a single-sentence summary, avoiding a bullet-point or itemized format.

[Detail Question Requirements]
1. Detail questions should target specific and explicit details in the image description, such as:
-- Attributes, states, or quantities of individual objects
-- Clearly described spatial positions or relative relationships
-- Explicitly appearing interactions between people or objects
2. Detail questions should aim to cover different key information points in the image description, without requiring exhaustive coverage of all details.
3. Detail questions should prioritize information that is valuable for understanding the image content, and avoid unnecessary or low training-value details;
   For example, for page-like images, focus on the main text or core information rather than layout or decorative elements.
4. Different detail questions should correspond to different information points or attribute dimensions, avoiding repetition or high overlap.
5. Answers to detail questions must be accurate and concise, mainly consisting of nouns, quantities, or explicit relationships, without additional explanation, modification, or inference.
6. Avoid generating the following types of detail questions:
-- Repetitive or highly similar questions
-- Low-value questions generated merely to increase quantity

[Output Format]
Please output a JSON list format, where each element contains "question" and "answer" fields:
[{{"question": "specific question", "answer": "corresponding answer"}}]
Please return only the JSON list, without any additional explanation, title, or commentary.

[Image Description]
{cap}

[Example]
Image description:
"A cactus approximately 60 centimeters tall, with a green cylindrical stem covered in prominent spines. At the top, three small pink flowers are blooming, with petals spreading outward and yellow stamens. The cactus grows in a vast desert, where the sand is light yellow and scattered with rocks of varying sizes. A rock near the cactus is gray, with a rough surface and visible cracks. In the distance, gently rolling sand dunes can be seen under a light blue sky. Sunlight shines from the upper left, casting long shadows. The entire environment is dry and open, with no other vegetation, while tiny grains of sand can be seen floating in the air, creating a typical desert landscape."

Output:
[
    {{"question": "What kind of natural environment and overall landscape does this image show?", "answer": "The image shows a dry and open desert environment featuring a green cactus about 60 centimeters tall with three pink flowers on top, surrounded by gray rocks, gently rolling sand dunes in the distance, a light blue sky, and sunlight shining from the upper left, forming a typical desert landscape."}},
    {{"question": "What are the height and shape of the cactus in the image?", "answer": "Approximately 60 centimeters tall, with a green cylindrical stem"}},
    {{"question": "What features are present at the top of the cactus?", "answer": "Three pink flowers with outward-spreading petals and yellow stamens"}},
    {{"question": "What features are present on the surface of the cactus?", "answer": "Prominent spines"}},
    {{"question": "What is the color and surface characteristic of the rock near the cactus?", "answer": "Gray, with a rough surface and cracks"}},
    {{"question": "What is the terrain in the distance?", "answer": "Gently rolling sand dunes"}},
    {{"question": "What color is the sand in the desert environment?", "answer": "Light yellow"}},
    {{"question": "From which direction does the sunlight shine?", "answer": "From the upper left"}},
    {{"question": "What visible phenomenon is present in the air?", "answer": "Tiny grains of sand floating in the air"}}
]
"""
#             prompt_0 = f"""
# 请根据给定的【图片描述】，生成1轮问答对数据。

# 【生成目标】
# - 通过问答，对整张图片所表达的核心内容进行整体概述
# - 答案应像百科或说明性文字，信息集中、表述完整

# 【问题要求】
# 1. 问题必须是全局性概述问题，用于引导对整张图片主要内容的总结
# 2. 问题不得包含具体数值、专有名词列表或直接暴露答案的信息
# 3. 问题之间不得语义重复

# 【答案要求】
# 1. 答案必须完全基于图片描述中的客观信息
# 2. 答案需包含以下信息要素（按图片实际情况选取）：
#    - 图片展示的主体对象或页面类型
#    - 主体的核心属性或基本背景
#    - 页面或画面的主要信息模块或内容重点
#    - 整体用途或所表达的核心信息
# 3. 答案应为**1–2 个自然段**，信息密度高，但避免逐条罗列
# 4. 答案长度应明显短于原始图片描述，但显著长于一句话概括
# 5. 不允许加入主观评价、推测性描述或图片描述中未出现的信息

# 【输出格式】
# 请以JSON列表格式输出，每个元素包含 "question" 和 "answer" 字段: [{{"question": "具体的问题", "answer": "对应的回答"}}]
# 请仅返回JSON列表，不要添加任何额外说明、标题或解释。

# 【图片描述】
# {cap}
# """
#             prompt_1 = f"""
# 请根据给定的【图片描述】生成高质量的视觉问答（VQA）数据。

# 【核心要求】
# 1. 所有问题必须基于图片描述中明确给出的客观事实，例如：
# --物体类别
# --可直接观察到的属性（如颜色、形状、材质等）
# --数量、状态或明确描述的动作
# --物体之间明确描述的空间或相对关系（如“在……旁边”“位于……前面”）
# --人物与人物、人物与物体之间明确描述的交互关系
# 2. 禁止生成任何主观、推测性或无法从描述中唯一确定的问题，包括但不限于：
# --情绪、氛围、审美评价
# --意图、心理状态、未来行为
# --含有“不确定性”的表达，如“觉得、可能、似乎、推测”等
# 3. 每个问题必须能够从图片描述中直接推导出唯一、明确的答案，不得依赖常识补充或隐含推理。

# 【问答数量与覆盖要求】
# 1. 问答对数量控制在5-15条，优先保证质量，不强行凑数。
# 2. 问题应尽量覆盖图片描述中的不同关键信息，但不要求穷举所有细节。
# 3. 不同问题尽量对应不同的信息点或属性维度，避免信息重叠。
# 3. 避免生成以下问题：
# --信息重复或高度相似的问题
# --训练价值低、仅为凑数量的问题

# 【问题类型要求】
# 生成的问题应包含以下两类，并且细节问题的数量显著多于全局问题，细节问题和全局问题所传达的信息允许重复：
# 1. 全局问题，不少于2条
# --针对整个图片描述进行概括性提问
# --答案应体现对整体场景或主要内容的理解，全局问题的答案可以更加详细，字数更多，约为图片描述的1/3字数。
# --示例："图像传达了什么样的关键内容？"、"概述一下图像中的信息。"、"从图像中我们可以知道什么？"等。
# 2. 细节问题
# --针对具体物体、属性、数量或关系等明确提到的细节信息进行提问

# 【问答质量规范】
# 1. 问题中不得直接或间接包含答案信息。
# 2. 问题之间不得重复或高度相似。
# 3. 答案必须：
# --准确、简洁
# --以名词、数量或明确关系为主
# --不添加额外解释或修饰
# 4. 问答语言必须与图片描述语言保持一致：
# --图片描述为中文 → 输出中文问答
# --图片描述为英文 → 输出英文问答
# 5. 所有问答对的总字数控制在 500-1500 字之间，优先保证质量，不强行凑数。

# 【图片描述】
# {cap}

# 【输出格式】
# 请以JSON列表格式输出，每个元素包含 "question" 和 "answer" 字段: [{{"question": "具体的问题", "answer": "对应的关键点"}}]
# 请仅返回JSON列表，不要添加任何额外说明、标题或解释。

# 【示例】
# 图片描述："一株高约60厘米的仙人掌，茎呈绿色圆柱状，表面有明显的刺状结构，顶部开着三朵粉色小花，花瓣向外展开，花蕊为黄色。仙人掌生长在一片广阔的沙漠中，沙地呈浅黄色，散布着大小不一的岩石，靠近仙人掌的一块岩石呈灰色，表面有些粗糙和裂纹。远处可以看到缓缓起伏的沙丘，天色为浅蓝色，阳光从左上方照射下来，投射出长长的影子。整个环境干燥、空旷，没有其他植被，但空气中可见微小的沙尘漂浮，营造出典型的沙漠景观。"
# 输出：
# [
#     {{"question": "这张图片展示了怎样的自然环境和整体景观？", "answer": "图片展示了一片干燥、空旷的沙漠环境，中间是一株高约60厘米的绿色仙人掌，顶部开着三朵粉色小花，周围散布着灰色岩石，远处有缓缓起伏的沙丘，天空浅蓝，阳光从左上方照射，整体表现为一幅沙漠景观。"}},
#     {{"question": "图片中仙人掌的高度和形状是什么？", "answer": "高约60厘米，茎呈绿色圆柱状"}},
#     {{"question": "仙人掌的顶部有什么特征？", "answer": "开着三朵粉色小花，花瓣向外展开，花蕊为黄色"}},
#     {{"question": "仙人掌表面有什么特征？", "answer": "表面有明显的刺状结构"}},
#     {{"question": "靠近仙人掌的岩石是什么颜色及表面特征？", "answer": "灰色，表面粗糙，有裂纹"}},
#     {{"question": "远处的地形是什么？", "answer": "缓缓起伏的沙丘"}},
#     {{"question": "沙漠环境中沙地的颜色是什么？", "answer": "浅黄色"}},
#     {{"question": "阳光从哪个方向照射？", "answer": "从左上方照射"}},
#     {{"question": "空气中有什么明显现象？", "answer": "微小沙尘漂浮"}}
# ]"""
            prompts.append(prompt_all)
            results.append(None)
            print(f"prompt:{prompt_all}")
        if prompts:
            outputs = self.mp.llm.generate(prompts, self.sampling_params)
            outputs = [out.outputs[0].text for out in outputs]
            print(f"qa【{len(outputs)}】:{outputs}")
        else:
            outs = []

        j = 0
        for i in range(len(results)):
            if i in empty_index:
                continue
            results[i] = outputs[j]
            j += 1
        
        return results

def main(model_name, caption_path, save_path, batch_size, parallel_size):
    out = open(save_path, "w", encoding="utf-8")

    gen = VQAGenerator(model_name, parallel_size=parallel_size)
    
    batch_data = []
    batch_captions = []
    batch_langs = []
    batch_index_map = []  # 用索引绑定每条 caption -> (batch_data_idx, captions_idx)

    with open(caption_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            batch_data.append(data)
            data_idx = len(batch_data) - 1  # 当前 record 在 batch_data 的索引

            # 遍历每条 caption，用索引绑定
            for cidx, item in enumerate(data.get("captions", [])):
                batch_captions.append(item.get("caption", ""))
                lang = data.get("language", {}).get(item["id"], "中文")
                batch_langs.append(lang)
                batch_index_map.append((data_idx, cidx))

            # 达到 batch_size，就生成 QA
            if len(batch_captions) >= batch_size:
                raw_qas = gen.gen_qa(batch_captions, batch_langs)
                extract_qas = [extract_list(rq) for rq in raw_qas]

                # 按索引回填，不用 id
                for (data_idx, cidx), rq, eq in zip(batch_index_map, raw_qas, extract_qas):
                    batch_data[data_idx]["captions"][cidx]["raw_qa"] = rq
                    batch_data[data_idx]["captions"][cidx]["qa"] = eq

                # 写出
                for d in batch_data:
                    out.write(json.dumps(d, ensure_ascii=False) + "\n")

                # 清空 batch
                batch_data = []
                batch_captions = []
                batch_langs = []
                batch_index_map = []

    # 处理剩余未满 batch
    if batch_captions:
        raw_qas = gen.gen_qa(batch_captions, batch_langs)
        extract_qas = [extract_list(rq) for rq in raw_qas]

        for (data_idx, cidx), rq, eq in zip(batch_index_map, raw_qas, extract_qas):
            batch_data[data_idx]["captions"][cidx]["raw_qa"] = rq
            batch_data[data_idx]["captions"][cidx]["qa"] = eq

        for d in batch_data:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")

    out.close()
    print("qa完成！写入：", save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--caption_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    args = parser.parse_args()

    main(
        model_name="Qwen2.5-32B-Instruct",  # Qwen3-30B-A3B-Instruct-2507
        caption_path=args.caption_path,
        save_path=args.save_path,
        batch_size=2048,
        parallel_size=4
    )