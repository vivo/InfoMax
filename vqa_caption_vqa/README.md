# 实验：VQA → Caption → VQA

## 概述

本实验探索一种数据增强策略：基于原始VQA数据的图片，先生成高质量Caption，再基于Caption重新构造VQA问答对。通过这种"VQA→Caption→VQA"的循环，验证合成数据对多模态模型训练的增益效果。

## 核心原理

```
原始VQA图片 → VLM生成Caption → LLM基于Caption生成新QA对 → 构建训练集（三组对照实验）
```

### 关键思路

1. **Caption生成**：利用VLM（Qwen2.5-VL-32B-Instruct）为VQA图片生成客观、详尽的文本描述，聚焦主体内容区域，逐字转录文字，描述空间关系
2. **VQA重构**：利用纯文本LLM（Qwen2.5-32B-Instruct）基于Caption生成新的问答对，包括全局概览问题和细节事实问题
3. **对照实验**：构建三组训练集对比效果：
   - 原始VQA（Baseline）
   - 用Caption替换原VQA的回答
   - 用重新生成的QA对替换原VQA

## 流程详解

### 阶段1：筛选VQA数据

从Baseline数据集中筛选出所有VQA类别的数据，检测每条数据的语言（中文/英文），按20k行分片存储。

**代码**：`dataset_building/extract_vqa_gen_dataset.py`

### 阶段2：生成Caption

对每张VQA图片，使用Qwen2.5-VL-32B-Instruct生成描述性文本：
- 中英文Prompt分别处理（基于原数据语言标注）
- 安全图像处理（清除EXIF，转PNG避免vLLM崩溃）
- 批量推理，支持断点续跑

**代码**：`caption_generation/`

**Prompt要点**（v3版本）：
- 聚焦主体内容区域，忽略导航栏、页脚等装饰元素
- 逐字转录图片中出现的文字
- 描述空间布局关系
- 避免主观推测

### 阶段3：基于Caption生成VQA

使用Qwen2.5-32B-Instruct纯文本LLM，根据Caption生成新的问答对：
- **全局问题**：概括性的理解和总结
- **细节问题**：针对具体事实的提问和回答
- 输出格式为JSON列表 `[{"question": ..., "answer": ...}]`

**代码**：`vqa_generation/`

### 阶段4：构建训练数据集

将不同阶段的数据替换到Baseline训练集中，形成三组对照实验：

| 训练集 | 说明 |
|--------|------|
| `50B_with_vqa` | 原始VQA数据（Baseline） |
| `50B_with_vqa_caption` | 用生成的Caption替换原VQA回答 |
| `50B_with_vqa_caption_vqa` | 用重新生成的QA对替换原VQA |

**代码**：`dataset_building/extract_vqa_gen_dataset.py`（`GenVQAData`类）

## 目录结构

```
vqa_caption_vqa/
├── README.md                              # 本文档
├── caption_generation/                    # 阶段2：Caption生成
│   ├── test_gen_caption_v2_lang.py        # 主脚本：VLM生成Caption
│   └── test_gen_caption_prompt.py         # 中英文Prompt模板（v3）
├── vqa_generation/                        # 阶段3：VQA重构
│   ├── caption_gen_vqa_qa_20251224_lang.py  # 主脚本：LLM生成QA对
│   └── policy_model_service_models.py       # vLLM推理封装工具
├── dataset_building/                      # 阶段1&4：数据筛选与训练集构建
│   └── extract_vqa_gen_dataset.py         # VQA筛选 + 训练集构建
└── samples/                               # 各阶段输出样例
    ├── vqa_input_sample.json              # 原始VQA数据样例
    ├── vqa_caption_sample.json            # 附加Caption后的数据样例
    └── vqa_caption_qa_sample.json         # 附加生成QA后的数据样例
```

## 输出数据样例

### 原始VQA数据

```json
{
  "category": "vqa",
  "conversations": [
    {"from": "human", "value": "<image>\n该网页图片的主题思想是什么？"},
    {"from": "gpt", "value": "萧家坝电排站，萧家坝电排站是历史地名，1965年命名..."}
  ],
  "images": [{"path": "/.../10a1155d34fad0cf1bb17cc4e65979b9.png", "width": "1139", "height": "1581"}],
  "language": {"0c55dc5e-...": "中文"}
}
```

### 附加Caption后的数据

在原数据基础上增加 `captions` 字段：

```json
{
  "category": "vqa",
  "conversations": [...],
  "images": [...],
  "captions": [{
    "id": "0c55dc5e-...",
    "caption": "图片展示了一个百度百科词条页面，主要内容如下：\n\n### 标题与基本信息\n- **标题**：萧家坝电排站\n- **分类**：历史地名\n..."
  }]
}
```

### 附加生成QA后的数据

在Caption基础上进一步增加 `raw_qa` 字段：

```json
{
  "category": "vqa",
  "conversations": [...],
  "images": [...],
  "captions": [{
    "id": "54692930-...",
    "caption": "页面主体内容展示的是关于"重庆月凡火欧商贸有限公司"的词条信息...",
    "raw_qa": "[{\"question\": \"页面主要展示了什么内容？\", \"answer\": \"页面主要展示了重庆月凡火欧商贸有限公司...\"}, ...]"
  }]
}
```

## 依赖

- Python 3.8+
- vllm（用于VLM和LLM推理）
- Qwen2.5-VL-32B-Instruct（Caption生成）
- Qwen2.5-32B-Instruct（QA对生成）
- Flask（模型服务封装，可选）
