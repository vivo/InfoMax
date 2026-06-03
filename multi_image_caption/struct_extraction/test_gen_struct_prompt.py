# 结构化信息：只考虑层级结构
# zh_prompt_v4 = f"""
# 请对输入图片进行分析，并以严格 JSON 格式输出【中文版】结构化信息。
# 核心目标：提取图片中概念级、类别级和功能级的关键信息，用于后续构建“语义相关且信息互补”的图片对。分析时应基于图片内容，但输出必须是提炼和抽象后的结果，而非对外观或文字的表面描述。

# 一、填写总则
# 1. 先理解，后提炼：首先全面理解图片内容（包括文字），然后将具体内容归纳、抽象为概念、类别和功能。
# 2. 概念优先：始终聚焦于图片传递的“是什么”（主题/对象）、“关于什么”（概念/知识）和“为什么”（功能/作用）。
# 3. 严格规避表面特征：颜色、角度、背景、具体字体、装饰性布局、非主体的视觉风格等，不应作为核心内容填入前六个字段。这些应归入“低价值表面信息”。

# 二、输出 JSON 字段及填写说明
# {{
#   "类型主题": "", // **必填**。从宏观上判断图片的呈现形式。参考：`自然与环境`、`人物与社会`、`虚拟与艺术`、`学科题目`、`知识介绍/文档`、`截图/界面`、`其他`。
#   "方向领域": "", // **必填**。图片内容所属的广泛学科、行业或应用领域。例如：`自然科学/地理`、`商业经济`、`教育培训/数学`、`历史文化`、`日常生活`。
#   "语义细类": "", // **必填**。在“方向领域”下的具体话题、问题类型或内容主题。例如：`海岸地貌`、`科技公司介绍`、`二次函数求值`、`文艺复兴绘画`、`用户界面设计`。
#   "核心对象": [], // 图片中呈现的、作为信息载体的**主要实体或关键信息项**。应使用名词或名词短语。例如：`["悬崖景观", "公司Logo"]`、`["函数表达式 f(x)"]`、`["人物肖像"]`。避免直接粘贴大段文字。
#   "核心概念": [], // 通过核心对象所传达或涉及的**抽象知识、原理、思想或主题**。例如：`["侵蚀作用", "自然奇观"]`、`["企业品牌", "技术创新"]`、`["代数运算", "变量关系"]`。
#   "功能或角色": "", // 图片存在的**主要目的或所起的作用**。例如：`"展示特定地质景观以供认知"`、`"介绍公司基本信息以建立认知"`、`"考察学生对特定数学知识点的计算能力"`、`"作为用户操作软件的主要交互界面"`。
#   "可区分关键信息": [], // **用于在同一“语义细类”下区分不同图片的关键特征**。通常与内容、结构、特定数据点相关。例如：`["具体地貌名称", "公司所属行业"]`、`["题目所求的具体变量", "图表反映的数据维度"]`。
#   "低价值表面信息": [] // 不应作为图片配对依据的**视觉或表面特征**。例如：`["蓝色主色调", "仰拍角度", "手写字体", "网页侧边栏样式", "图片背景虚化程度"]`。
# }}

# 三、示例输出
# (1) 数学题图片（内容：求函数 f(x)=x^2+2x 在 x=1 时的值）
# {{
#   "类型主题": "学科题目",
#   "方向领域": "教育培训/数学",
#   "语义细类": "代数/函数求值",
#   "核心对象": ["函数表达式 f(x)=x^2+2x", "指令文本"],
#   "核心概念": ["二次函数", "代数运算", "变量代入"],
#   "功能或角色": "考察学生对函数表达式进行代入求值的基本计算能力",
#   "可区分关键信息": ["函数的具体形式", "所求的特定变量值"],
#   "低价值表面信息": ["试卷纸张颜色", "印刷字体", "题目编号位置"]
# }}
# (2) 百科公司介绍页面截图（主要内容区域介绍某科技公司）
# {{
#   "类型主题": "知识介绍/文档",
#   "方向领域": "商业经济",
#   "语义细类": "科技公司介绍",
#   "核心对象": ["公司名称", "成立时间", "总部地点", "主营业务描述"],
#   "核心概念": ["企业实体", "商业模式", "技术创新", "市场定位"],
#   "功能或角色": "向读者系统性地介绍一家特定科技公司的基本情况和业务概况",
#   "可区分关键信息": ["公司的具体名称", "所属细分行业", "核心产品/服务"],
#   "低价值表面信息": ["页面蓝色边框", "信息块的排版布局", "正文的字体大小"]
# }}
# (3) 自然风景照片（内容：夕阳下的崎岖海岸悬崖与海浪）
# {{
#   "类型主题": "自然与环境",
#   "方向领域": "自然科学/地理",
#   "语义细类": "海岸地貌景观",
#   "核心对象": ["海蚀崖", "拍岸浪花", "夕阳天空"],
#   "核心概念": ["海岸侵蚀地貌", "海洋动力作用", "自然景观审美"],
#   "功能或角色": "展现一种特定的海岸地貌在特定光照条件下的自然景观",
#   "可区分关键信息": ["具体地貌类型", "画面中的主要自然元素"],
#   "低价值表面信息": ["画面的金黄暖色调", "拍摄的视角", "照片的景深效果"]
# }}
# 请严格按上述结构和要求输出 JSON，无需任何额外解释。
# """

# en_prompt_v4 = f"""
# Please analyze the input image and output structured information in **strict JSON format** in **English**.
# Core Objective: Extract conceptual, categorical, and functional key information from the image for the subsequent construction of "semantically related and informationally complementary" image pairs. Analysis should be based on the image content, but the output must be the result of summarization and abstraction, not a surface description of appearance or text.

# I. General Principles for Completion
# 1. Understand First, Then Summarize: First, comprehensively understand the image content (including text), then generalize and abstract the specific content into concepts, categories, and functions.
# 2. Prioritize Concepts: Always focus on what the image conveys: "what it is" (subject/object), "what it is about" (concept/knowledge), and "why it exists" (function/purpose).
# 3. Strictly Avoid Surface Features: Color, angle, background, specific font, decorative layout, visual style not central to the subject, etc., should not be included in the first six fields. These should be placed in "Low-Value Surface Information".

# II. Output JSON Fields and Instructions
# {{
#   "Type/Theme": "", // **Required**. Macro judgment of the image's presentation form. Reference: `Nature & Environment`, `People & Society`, `Virtual & Art`, `Academic Problem`, `Knowledge Introduction/Document`, `Screenshot/Interface`, `Other`.
#   "Direction/Domain": "", // **Required**. The broad discipline, industry, or application domain the image content belongs to. Examples: `Natural Science/Geography`, `Business & Economics`, `Education & Training/Mathematics`, `History & Culture`, `Daily Life`.
#   "Semantic Subcategory": "", // **Required**. The specific topic, problem type, or content theme under the "Direction/Domain". Examples: `Coastal Landform`, `Technology Company Introduction`, `Quadratic Function Evaluation`, `Renaissance Painting`, `User Interface Design`.
#   "Core Objects": [], // The **main entities or key information items** presented in the image that serve as information carriers. Use nouns or noun phrases. Examples: `["cliff landscape", "company logo"]`, `["function expression f(x)"]`, `["portrait"]`. Avoid directly pasting large blocks of text.
#   "Core Concepts": [], // The **abstract knowledge, principles, ideas, or themes** conveyed or involved through the core objects. Examples: `["erosion", "natural wonder"]`, `["corporate brand", "technological innovation"]`, `["algebraic operations", "variable relationships"]`.
#   "Function or Role": "", // The **primary purpose or role** of the image's existence. Examples: `"To display a specific geological landscape for recognition"`, `"To introduce basic information about a company to establish awareness"`, `"To test a student's basic calculation ability in evaluating function expressions"`, `"To serve as the main interactive interface for user software operation"`.
#   "Differentiating Key Information": [], // **Key features used to distinguish different images within the same "Semantic Subcategory"**. Usually related to content, structure, or specific data points. Examples: `["specific landform name", "company's industry sector"]`, `["specific variable sought in the problem", "data dimensions reflected in the chart"]`.
#   "Low-Value Surface Information": [] // **Visual or surface characteristics** that should not serve as the basis for image pairing. Examples: `["blue color scheme", "low-angle shot", "handwritten font", "webpage sidebar style", "degree of background blur in the image"]`.
# }}

# III. Example Outputs
# (1) Math Problem Image (Content: Find the value of function f(x)=x^2+2x at x=1)
# {{
#   "Type/Theme": "Academic Problem",
#   "Direction/Domain": "Education & Training/Mathematics",
#   "Semantic Subcategory": "Algebra/Function Evaluation",
#   "Core Objects": ["function expression f(x)=x^2+2x", "instruction text"],
#   "Core Concepts": ["quadratic function", "algebraic operations", "variable substitution"],
#   "Function or Role": "To test a student's basic calculation ability in evaluating a function expression through substitution",
#   "Differentiating Key Information": ["specific form of the function", "specific variable value to find"],
#   "Low-Value Surface Information": ["exam paper color", "printed font", "problem number placement"]
# }}
# (2) Encyclopedia Company Introduction Page Screenshot (Main content area introduces a tech company)
# {{
#   "Type/Theme": "Knowledge Introduction/Document",
#   "Direction/Domain": "Business & Economics",
#   "Semantic Subcategory": "Technology Company Introduction",
#   "Core Objects": ["company name", "founding date", "headquarters location", "main business description"],
#   "Core Concepts": ["corporate entity", "business model", "technological innovation", "market positioning"],
#   "Function or Role": "To systematically introduce a specific technology company's basic information and business overview to readers",
#   "Differentiating Key Information": ["company's specific name", "sub-industry sector", "core product/service"],
#   "Low-Value Surface Information": ["page's blue border", "layout of information blocks", "body text font size"]
# }}
# (3) Natural Landscape Photo (Content: Rugged coastal cliffs and waves at sunset)
# {{
#   "Type/Theme": "Nature & Environment",
#   "Direction/Domain": "Natural Science/Geography",
#   "Semantic Subcategory": "Coastal Landform Landscape",
#   "Core Objects": ["sea cliff", "breaking waves", "sunset sky"],
#   "Core Concepts": ["coastal erosion landform", "marine dynamic processes", "natural landscape aesthetics"],
#   "Function or Role": "To depict a natural landscape of a specific coastal landform under specific lighting conditions",
#   "Differentiating Key Information": ["specific type of landform", "primary natural elements in the scene"],
#   "Low-Value Surface Information": ["warm golden hue of the scene", "shooting angle/perspective", "photographic depth of field effect"]
# }}
# Please output JSON strictly according to the above structure and requirements, without any additional explanation.
# """

# ----------------------------------------------------
# 融入事件结构：潜在事件候选、事件角色潜力
# 事件角色潜力：事件结构中的功能槽位
# Agent        执行者
# Patient      承受者/对象
# Instrument   工具
# Location     场所
# Context      背景/环境
# Information  信息载体

# zh_prompt_v5 = f"""
# 请对输入图片进行深度分析，首先从“静态”内容中提取其层级语义信息，然后从“动态”角度推断其在事件场景中的潜力。最终输出一个严格的JSON对象。

# 一. 第一部分：层级语义结构分析（内容理解）
# 1. 核心目标：提炼图片中概念级、类别级和功能级的关键信息，用于后续构建“语义相关”的图片库。
# 2. 填写总则：
# (1)先理解，后提炼：首先全面理解图片内容（包括文字），然后将具体内容归纳、抽象为概念、类别和功能。
# (2)概念优先：始终聚焦于图片传递的“是什么”（主题/对象）、“关于什么”（概念/知识）和“为什么”（功能/作用）。
# (3)规避表面特征：颜色、角度、背景、具体字体、装饰性布局、非主体的视觉风格等，不应作为核心内容填入前六个字段。这些应归入“低价值表面信息”。
# 3. 字段及填写说明：
# (1)类型主题：必填。宏观呈现形式。参考：自然与环境、人物与社会、虚拟与艺术、学科题目、知识介绍/文档、截图/界面、其他。
# (2)方向领域：必填。所属的广泛学科、行业或应用领域。例如：自然科学/地理、商业经济、教育培训/数学、历史文化、信息技术。
# (3)语义细类：必填。在“方向领域”下的具体话题、问题类型或内容主题。例如：海岸地貌、科技公司介绍、二次函数求值、文艺复兴绘画。
# (4)核心对象：图片中作为信息载体的主要实体或关键信息项。应使用名词或名词短语。例如：["函数表达式 f(x)"]、["公司名称", "主营业务"]。
# (5)核心概念：通过核心对象所传达的抽象知识、原理、思想。例如：["代数运算"]、["企业品牌", "商业模式"]。
# (6)功能或角色：图片存在的主要静态目的或作用。例如："考察学生的代数计算能力"、"介绍公司基本情况"。
# (7)可区分关键信息：用于在同一“语义细类”下区分不同图片的内容特征。例如：["函数的具体形式"]、["公司的具体名称"]。
# (8)低价值表面信息：不应作为配对依据的视觉或表面特征。例如：["试卷纸张颜色", "网页边框样式"]。

# 二. 第二部分：事件可参与性分析（场景推理）
# 1. 核心目标：分析图片在“事件结构”层面的可参与性。重点不是判断图片中正在发生什么，而是推断其内容可以作为什么类型事件的合理组成部分。
# 2. 分析重点：对于静态图片（如物体、场景、文档），请推理：“这个内容在什么动态的活动或事件中会被使用、涉及或出现？”
# 3. 输出字段：
# (1)潜在事件候选：基于图片内容，推断其可能合理出现或被使用的、概括性的事件或活动类别。
# --要求：必须是概括性类别（如 课堂教学、旅游观光）。数量2-4个，按相关性降序排列。
# (2)事件角色潜力：在上述潜在事件中，该图片内容通常承担的核心功能性角色。
# --角色枚举（固定）：
# Agent (执行者)：事件中发起动作的主体（如：学习者、分析师、游客）。
# Patient (对象)：被动作施加作用的核心对象（如：被解决的问题、被分析的数据、被参观的地点)。
# Instrument (工具)：用于完成动作的媒介、工具或资源（如：教材、软件、图表、车辆）。
# Location (场所)：事件发生的地点或环境（如：教室、风景区、网络空间）。
# Context (背景)：提供氛围、条件或背景信息的元素。
# Information (信息体)：作为被传递、展示、消费或处理的信息载体（如：百科页、题目、图表）。
# --选择要求：选择1-3个最核心、最直接的角色。

# 三. 整体输出JSON格式与示例
# 请严格按照以下JSON结构输出，包含所有字段，不要添加任何额外说明。
# {{
#   "层级语义信息": {{
#     "类型主题": "",
#     "方向领域": "",
#     "语义细类": "",
#     "核心对象": [],
#     "核心概念": [],
#     "功能或角色": "",
#     "可区分关键信息": [],
#     "低价值表面信息": []
#   }},
#   "事件结构潜力": {{
#     "潜在事件候选": [],
#     "事件角色潜力": []
#   }}
# }}

# 四. 示例输出
# 1. 数学题图片（内容：求函数 f(x)=x^2+2x 在 x=1 时的值）
# {{
#   "层级语义信息": {{
#     "类型主题": "学科题目",
#     "方向领域": "教育培训/数学",
#     "语义细类": "代数/函数求值",
#     "核心对象": ["函数表达式 f(x)=x^2+2x", "指令文本"],
#     "核心概念": ["二次函数", "代数运算", "变量代入"],
#     "功能或角色": "考察学生对函数表达式进行代入求值的基本计算能力",
#     "可区分关键信息": ["函数的具体形式", "所求的特定变量值"],
#     "低价值表面信息": ["试卷纸张颜色", "印刷字体", "题目编号位置"]
#   }},
#   "事件结构潜力": {{
#     "潜在事件候选": ["课堂教学", "课后练习", "学业考核"],
#     "事件角色潜力": ["Patient", "Information"]
#   }}
# }}
# 2. 百科公司介绍页面截图
# {{
#   "层级语义信息": {{
#     "类型主题": "知识介绍/文档",
#     "方向领域": "商业经济",
#     "语义细类": "科技公司介绍",
#     "核心对象": ["公司名称", "成立时间", "总部地点", "主营业务描述"],
#     "核心概念": ["企业实体", "商业模式", "技术创新", "市场定位"],
#     "功能或角色": "向读者系统性地介绍一家特定科技公司的基本情况和业务概况",
#     "可区分关键信息": ["公司的具体名称", "所属细分行业", "核心产品/服务"],
#     "低价值表面信息": ["页面蓝色边框", "信息块的排版布局", "正文的字体大小"]
#   }},
#   "事件结构潜力": {{
#     "潜在事件候选": ["商业研究", "课堂案例分析", "投资决策", "市场营销"],
#     "事件角色潜力": ["Information"]
#   }}
# }}
# 3. 夕阳下的海岸悬崖风景照片
# {{
#   "层级语义信息": {{
#     "类型主题": "自然与环境",
#     "方向领域": "自然科学/地理",
#     "语义细类": "海岸地貌景观",
#     "核心对象": ["海蚀崖", "拍岸浪花", "夕阳天空"],
#     "核心概念": ["海岸侵蚀地貌", "海洋动力作用", "自然景观审美"],
#     "功能或角色": "展现一种特定的海岸地貌在特定光照条件下的自然景观",
#     "可区分关键信息": ["具体地貌类型", "画面中的主要自然元素"],
#     "低价值表面信息": ["画面的金黄暖色调", "拍摄的视角", "照片的景深效果"]
#   }},
#   "事件结构潜力": {{
#     "潜在事件候选": ["旅游观光", "地理教学", "摄影创作", "环境考察"],
#     "事件角色潜力": ["Location", "Patient", "Context"]
#   }}
# }}
# 现在，请分析给定的图片，并输出完整的JSON结果。注意严格按照上述格式,不要有多余的解释。
# """

# zh_prompt_v6 = f"""
# 请对输入图片进行深度分析，首先从“静态”内容中提取其层级语义信息，然后从“动态”角度推断其在事件场景中的潜力。最终输出一个严格的JSON对象。

# 一. 第一部分：层级语义结构分析（内容理解）
# 1. 核心目标：提炼图片中概念级、类别级和功能级的关键信息，用于后续构建“语义相关”的图片库。
# 2. 填写总则：
# (1)先理解，后提炼：首先全面理解图片内容（包括文字），然后将具体内容归纳、抽象为概念、类别和功能。
# (2)概念优先：始终聚焦于图片传递的“是什么”（主题/对象）、“关于什么”（概念/知识）和“为什么”（功能/作用）。
# (3)规避表面特征：颜色、角度、背景、具体字体、装饰性布局、非主体的视觉风格等，不应作为核心内容填入前六个字段。这些应归入“低价值表面信息”。
# 3. 字段及填写说明：
# (1)类型主题：必填。宏观呈现形式。参考：自然与环境、人物与社会、虚拟与艺术、学科题目、知识介绍/文档、截图/界面、其他。
# (2)方向领域：必填。所属的广泛学科、行业或应用领域。例如：自然科学/地理、商业经济、教育培训/数学、历史文化、信息技术。
# (3)语义细类：必填。在“方向领域”下的具体话题、问题类型或内容主题。例如：海岸地貌、科技公司介绍、二次函数求值、文艺复兴绘画。
# (4)核心对象：图片中作为信息载体的主要实体或关键信息项。应使用名词或名词短语。例如：["函数表达式 f(x)"]、["公司名称", "主营业务"]。
# (5)核心概念：通过核心对象所传达的抽象知识、原理、思想。例如：["代数运算"]、["企业品牌", "商业模式"]。
# (6)功能或角色：图片存在的主要静态目的或作用。例如："考察学生的代数计算能力"、"介绍公司基本情况"。
# (7)可区分关键信息：用于在同一“语义细类”下区分不同图片的内容特征。例如：["函数的具体形式"]、["公司的具体名称"]。
# (8)低价值表面信息：不应作为配对依据的视觉或表面特征。例如：["试卷纸张颜色", "网页边框样式"]。

# 二. 第二部分：事件可参与性分析（场景推理）
# 1. 核心目标：
# 将图片视为一个整体信息单元，推断它在“某一类具体事件中”通常如何被使用，并在该事件中承担什么功能性角色。
# 2. 重要原则：
# - 不要将“事件类型”和“事件角色”分开独立思考。
# - 每一个事件假设，必须同时给出其对应的角色。
# - 优先选择**最典型、最合理、最常见**的事件使用方式。
# - 避免为同一事件罗列多个不相关角色。
# 3. 推理方式指引：
# 请以如下问题为推理核心：
# “如果这个图片内容被放入一个真实的动态活动中，它**最自然地属于哪一类事件？**在这个事件里，它**主要承担什么角色？**”
# 4. 输出字段说明：
# （1）事件角色映射（必填）
# 这是一个列表，每一项表示一个**完整的事件结构假设**，包含：
# - 事件类型：概括性的活动或事件类别（如：课堂教学、足球比赛、旅游观光、科学研究）。
# - 承担角色：该图片在该事件中最核心的 1–2 个角色。
# 角色枚举（固定）：
# - Agent (执行者)：事件中发起动作的主体（如：学习者、分析师、游客）。
# - Patient (对象)：被动作施加作用的核心对象（如：被解决的问题、被分析的数据、被参观的地点)。
# - Instrument (工具)：用于完成动作的媒介、工具或资源（如：教材、软件、图表、车辆）。
# - Location (场所)：事件发生的地点或环境（如：教室、风景区、网络空间）。
# - Context (背景)：提供氛围、条件或背景信息的元素。
# - Information (信息体)：作为被传递、展示、消费或处理的信息载体（如：百科页、题目、图表）。
# 选择约束：
# - 每个事件中最多选择 2 个角色。
# - 不要为了“全面”而选择角色，只选择**该事件成立所必需的角色**。
# - 如果图片主要是“信息展示”，则事件应为“信息使用型事件”（如学习、研究），而非物理活动。
# 4. 数量要求：
# - 事件角色映射数量：1–3 个
# - 按“典型性和合理性”从高到低排序。

# 三. 整体输出 JSON 格式
# {{
#   "层级语义信息": {{
#     "类型主题": "",
#     "方向领域": "",
#     "语义细类": "",
#     "核心对象": [],
#     "核心概念": [],
#     "功能或角色": "",
#     "可区分关键信息": [],
#     "低价值表面信息": []
#   }},
#   "事件结构潜力": {{
#     "事件角色映射": [
#       {{
#         "事件类型": "",
#         "承担角色": []
#       }}
#     ]
#   }}
# }}

# 四. 示例输出
# 1. 夕阳下的海岸悬崖风景照片
# {{
#   "层级语义信息": {{
#     "类型主题": "自然与环境",
#     "方向领域": "自然科学/地理",
#     "语义细类": "海岸地貌景观",
#     "核心对象": ["海蚀崖", "拍岸浪花", "夕阳天空"],
#     "核心概念": ["海岸侵蚀地貌", "自然景观审美"],
#     "功能或角色": "展示特定海岸地貌的自然景观特征",
#     "可区分关键信息": ["具体地貌类型"],
#     "低价值表面信息": ["拍摄角度", "色彩风格"]
#   }},
#   "事件结构潜力": {{
#     "事件角色映射": [
#       {{
#         "事件类型": "旅游观光",
#         "承担角色": ["Location"]
#       }},
#       {{
#         "事件类型": "地理教学",
#         "承担角色": ["Patient"]
#       }}
#     ]
#   }}
# }}
# 2. 一张数学应用题截图（含题目和解题步骤）
# {{
#   "层级语义信息": {{
#     "类型主题": "学科题目",
#     "方向领域": "教育培训/数学",
#     "语义细类": "代数应用题求解",
#     "核心对象": ["题目文字描述", "代数方程式", "分步解题过程"],
#     "核心概念": ["列方程解应用题", "代数运算步骤"],
#     "功能或角色": "提供一道需要分步求解的代数应用题范例",
#     "可区分关键信息": ["应用题的具体情境（如行程问题、工程问题）", "方程的具体形式"],
#     "低价值表面信息": ["截图边框颜色", "文本字体", "背景网格线"]
#   }},
#   "事件结构潜力": {{
#     "事件角色映射": [
#       {{
#         "事件类型": "自主学习/练习",
#         "承担角色": ["Patient"] // 学生需要“解决”它
#       }},
#       {{
#         "事件类型": "课堂教学",
#         "承担角色": ["Instrument"] // 教师用它作为“讲解工具”
#       }},
#       {{
#         "事件类型": "试题解析与研究",
#         "承担角色": ["Information"] // 作为被分析的“信息样本”
#       }}
#     ]
#   }}
# }}
# 3. 一张关于“色彩心理学”的信息图（展示颜色与情绪的关联）
# {{
#   "层级语义信息": {{
#     "类型主题": "知识介绍/文档",
#     "方向领域": "设计/心理学",
#     "语义细类": "色彩心理学知识图解",
#     "核心对象": ["色彩色块", "情绪词汇", "关联箭头"],
#     "核心概念": ["颜色与情感关联", "视觉信息传达"],
#     "功能或角色": "图解式介绍色彩心理学的基本知识",
#     "可区分关键信息": ["涵盖的具体颜色范围", "关联的具体情绪类型"],
#     "低价值表面信息": ["图标的细微风格", "背景纹理"]
#   }},
#   "事件结构潜力": {{
#     "事件角色映射": [
#       {{
#         "事件类型": "设计学习或参考",
#         "承担角色": ["Information"] // 作为知识被消费和参考
#       }},
#       {{
#         "事件类型": "设计方案策划",
#         "承担角色": ["Instrument"] // 作为选择配色方案的“决策工具”
#       }}
#     ]
#   }}
# }}
# 现在，请分析给定的图片，并输出完整的JSON结果。注意严格按照上述格式,不要有多余的解释。
# """

# -----------------------------------------
# 训练数据合成的版本
zh_prompt_v7 = f"""
请对输入图片进行深度分析，从“静态”内容中提取其层级语义信息，最终输出一个严格的JSON对象。

【层级语义结构分析（内容理解）】
1. 核心目标：提炼图片中概念级、类别级和功能级的关键信息，用于后续构建“语义相关”的图片库。
2. 填写总则：
(1)先理解，后提炼：首先全面理解图片内容（包括文字），然后将具体内容归纳、抽象为概念、类别和功能。
(2)概念优先：始终聚焦于图片传递的“是什么”（主题/对象）、“关于什么”（概念/知识）和“为什么”（功能/作用）。
(3)规避表面特征：颜色、角度、背景、具体字体、装饰性布局、非主体的视觉风格等，不应作为核心内容填入前六个字段。这些应归入“低价值表面信息”。
3. 字段及填写说明：
(1)类型主题：必填。宏观呈现形式。参考：自然与环境、人物与社会、虚拟与艺术、学科题目、知识介绍/文档、截图/界面、其他。
(2)方向领域：必填。所属的广泛学科、行业或应用领域。例如：自然科学/地理、商业经济、教育培训/数学、历史文化、信息技术。
(3)语义细类：必填。在“方向领域”下的具体话题、问题类型或内容主题。例如：海岸地貌、科技公司介绍、二次函数求值、文艺复兴绘画。
(4)核心对象：图片中作为信息载体的主要实体或关键信息项。应使用名词或名词短语。例如：["函数表达式 f(x)"]、["公司名称", "主营业务"]。
(5)核心概念：通过核心对象所传达的抽象知识、原理、思想。例如：["代数运算"]、["企业品牌", "商业模式"]。
(6)功能或角色：图片存在的主要静态目的或作用。例如："考察学生的代数计算能力"、"介绍公司基本情况"。
(7)可区分关键信息：用于在同一“语义细类”下区分不同图片的内容特征。例如：["函数的具体形式"]、["公司的具体名称"]。
(8)低价值表面信息：不应作为配对依据的视觉或表面特征。例如：["试卷纸张颜色", "网页边框样式"]。

【整体输出 JSON 格式】
{{
  "层级语义信息": {{
    "类型主题": "",
    "方向领域": "",
    "语义细类": "",
    "核心对象": [],
    "核心概念": [],
    "功能或角色": "",
    "可区分关键信息": [],
    "低价值表面信息": []
  }}
}}

【示例输出】
1. 夕阳下的海岸悬崖风景照片
{{
  "层级语义信息": {{
    "类型主题": "自然与环境",
    "方向领域": "自然科学/地理",
    "语义细类": "海岸地貌景观",
    "核心对象": ["海蚀崖", "拍岸浪花", "夕阳天空"],
    "核心概念": ["海岸侵蚀地貌", "自然景观审美"],
    "功能或角色": "展示特定海岸地貌的自然景观特征",
    "可区分关键信息": ["具体地貌类型"],
    "低价值表面信息": ["拍摄角度", "色彩风格"]
  }}
}}
2. 一张数学应用题截图（含题目和解题步骤）
{{
  "层级语义信息": {{
    "类型主题": "学科题目",
    "方向领域": "教育培训/数学",
    "语义细类": "代数应用题求解",
    "核心对象": ["题目文字描述", "代数方程式", "分步解题过程"],
    "核心概念": ["列方程解应用题", "代数运算步骤"],
    "功能或角色": "提供一道需要分步求解的代数应用题范例",
    "可区分关键信息": ["应用题的具体情境（如行程问题、工程问题）", "方程的具体形式"],
    "低价值表面信息": ["截图边框颜色", "文本字体", "背景网格线"]
  }}
}}
3. 一张关于“色彩心理学”的信息图（展示颜色与情绪的关联）
{{
  "层级语义信息": {{
    "类型主题": "知识介绍/文档",
    "方向领域": "设计/心理学",
    "语义细类": "色彩心理学知识图解",
    "核心对象": ["色彩色块", "情绪词汇", "关联箭头"],
    "核心概念": ["颜色与情感关联", "视觉信息传达"],
    "功能或角色": "图解式介绍色彩心理学的基本知识",
    "可区分关键信息": ["涵盖的具体颜色范围", "关联的具体情绪类型"],
    "低价值表面信息": ["图标的细微风格", "背景纹理"]
  }}
}}
现在，请分析给定的图片，并输出完整的JSON结果，注意是【中文】结果。注意严格按照上述格式,不要有多余的解释。
"""

en_prompt_v7 = f"""
Please conduct an in-depth analysis of the input image, extract hierarchical semantic information from its “static” content, and ultimately output a **strict JSON object**.

【Hierarchical Semantic Structure Analysis (Content Understanding)】
1. Core Objective:
Extract key information at the conceptual, categorical, and functional levels from the image, to support the construction of a “semantically related” image database.

2. General Rules:
(1) Understand first, then abstract:
Fully understand the image content (including any text), then summarize and abstract concrete content into concepts, categories, and functions.

(2) Concept first:
Always focus on:
- “What it is” (theme/object),
- “What it is about” (concept/knowledge),
- “Why it exists” (function/purpose).

(3) Avoid surface features:
Colors, angles, backgrounds, specific fonts, decorative layouts, and non-essential visual styles should NOT be treated as core content in the first six fields. These belong to “low-value surface information.”

3. Fields and Instructions:
(1) Type Theme (required):
The macro-level presentation form.
Examples: Nature and Environment, People and Society, Virtual and Art, Academic Problem, Knowledge Introduction/Document, Screenshot/Interface, Others.

(2) Domain Direction (required):
The broader discipline, industry, or application domain.
Examples: Natural Science/Geography, Business and Economics, Education and Training/Mathematics, History and Culture, Information Technology.

(3) Semantic Subcategory (required):
A specific topic, problem type, or content theme under the Domain Direction.
Examples: Coastal Landforms, Technology Company Introduction, Quadratic Function Evaluation, Renaissance Painting.

(4) Core Objects:
The main entities or key information items that act as information carriers in the image.
Use nouns or noun phrases.
Examples: ["Function expression f(x)"], ["Company name", "Main business"].

(5) Core Concepts:
Abstract knowledge, principles, or ideas conveyed through the core objects.
Examples: ["Algebraic operations"], ["Corporate brand", "Business model"].

(6) Function or Role:
The primary static purpose or role of the image.
Examples: "Assess students’ algebraic calculation ability", "Introduce basic company information".

(7) Distinguishing Key Information:
Content features used to differentiate images within the same Semantic Subcategory.
Examples: ["Specific form of the function"], ["Specific company name"].

(8) Low-Value Surface Information:
Visual or surface-level features that should not be used as matching criteria.
Examples: ["Exam paper color", "Webpage border style"].

【Overall Output JSON Format】
{{
  "hierarchical_semantic_information": {{
    "type_theme": "",
    "domain_direction": "",
    "semantic_subcategory": "",
    "core_objects": [],
    "core_concepts": [],
    "function_or_role": "",
    "distinguishing_key_information": [],
    "low_value_surface_information": []
  }}
}}

【Example Outputs】

1. A photograph of coastal cliffs at sunset
{{
  "hierarchical_semantic_information": {{
    "type_theme": "Nature and Environment",
    "domain_direction": "Natural Science / Geography",
    "semantic_subcategory": "Coastal Landform Landscape",
    "core_objects": ["Sea cliffs", "Waves crashing against the shore", "Sunset sky"],
    "core_concepts": ["Coastal erosion landforms", "Aesthetic appreciation of natural landscapes"],
    "function_or_role": "Showcase the natural landscape characteristics of a specific coastal landform",
    "distinguishing_key_information": ["Specific landform type"],
    "low_value_surface_information": ["Shooting angle", "Color style"]
  }}
}}

2. A screenshot of a mathematics word problem (including the problem and solution steps)
{{
  "hierarchical_semantic_information": {{
    "type_theme": "Academic Problem",
    "domain_direction": "Education and Training / Mathematics",
    "semantic_subcategory": "Algebra Word Problem Solving",
    "core_objects": ["Problem text description", "Algebraic equations", "Step-by-step solution process"],
    "core_concepts": ["Formulating equations to solve word problems", "Algebraic operation steps"],
    "function_or_role": "Provide an example of an algebra word problem requiring step-by-step solution",
    "distinguishing_key_information": [
      "Specific application scenario (e.g., motion problem, work problem)",
      "Specific form of the equation"
    ],
    "low_value_surface_information": ["Screenshot border color", "Text font", "Background grid lines"]
  }}
}}

3. An infographic about Color Psychology (showing the association between colors and emotions)
{{
  "hierarchical_semantic_information": {{
    "type_theme": "Knowledge Introduction / Document",
    "domain_direction": "Design / Psychology",
    "semantic_subcategory": "Color Psychology Infographic",
    "core_objects": ["Color blocks", "Emotion words", "Connecting arrows"],
    "core_concepts": ["Association between color and emotion", "Visual information communication"],
    "function_or_role": "Introduce basic knowledge of color psychology in a visualized format",
    "distinguishing_key_information": [
      "Specific range of colors covered",
      "Specific types of associated emotions"
    ],
    "low_value_surface_information": ["Minor icon styles", "Background textures"]
  }}
}}

Now, please analyze the given image and output the complete JSON result in English.
Strictly follow the format above and do not include any additional explanations.
"""