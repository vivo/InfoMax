# 第1版实验
# zh_prompt_v2 = f"""
# 请根据输入图片，生成一段客观、完整且结构化的[中文]描述（caption）。

# 请严格遵守以下要求：
# 【必须做到】
# 1. 完整性
# 尽可能覆盖图片中的 全部可见信息，包括人物、物体、文字、背景环境、图形元素、标识、界面内容等。
# 描述所有可被辨认的要素，不遗漏显著的细节。注意当某个元素无法准确辨认时，可描述外形，不要猜测。
# 2. 细节性
# 包括颜色、形状、数量、大小、材质、纹理、位置、朝向、表情、动作、状态等可观察的能被确定的属性。
# 若包含界面、表格、地图、示意图等，应描述布局、区块结构及内部元素。
# 3. 关系性（重点强化）
# 清晰描述元素之间的 空间关系（如“左侧”“右上角”“前方”“后方”“相邻”“围绕”“位于……之上”）。
# 若存在互动或动作，说明 谁对什么做了什么。
# 若是地图、界面或结构示意图，描述 方向方位、层级结构、对应关系。
# 4. 文字内容
# 准确记录图中出现的可见文字、数字、符号或标签。
# 保证文字信息与图像一致，不增删信息。
# 5. 行文要求
# 输出为一段自然流畅的连续文字，不分条列。
# 仅叙述事实，不表达主观判断。
# 【必须避免】
# 不要推测人的情绪、意图、身份、社会属性、职业等不可见信息。
# 不要评价物体的价值、品质、好坏。
# 不要加入图中不存在的内容。
# 不要使用“可能、似乎、也许、猜测”等推断性语言。
# 如果无法识别某一物体的具体类别，可以描述其外观或忽略，而不是瞎猜，切记不要输出虚假信息。

# 请输出[中文]描述：
# """

# en_prompt_v2 = f"""
# Please generate an objective, complete, and well-structured [English] description (caption) based on the input image.

# Please strictly follow the requirements below:

# 【Must Do】
# 1. Completeness  
# Cover as much visible information in the image as possible, including people, objects, text, background environments, graphic elements, symbols, and interface content.  
# Describe all recognizable elements without omitting prominent details. If an element cannot be accurately identified, describe its appearance without making guesses.

# 2. Level of Detail  
# Include observable and verifiable attributes such as color, shape, quantity, size, material, texture, position, orientation, expression, action, and state.  
# If the image contains interfaces, tables, maps, or schematic diagrams, describe their layout, structural regions, and internal elements.

# 3. Relationships (Strongly Emphasized)  
# Clearly describe spatial relationships between elements (e.g., “on the left,” “upper right corner,” “in front of,” “behind,” “adjacent to,” “surrounding,” “located above”).  
# If interactions or actions are present, specify who is doing what to whom.  
# For maps, interfaces, or structural diagrams, describe directions, hierarchies, and correspondences.

# 4. Textual Content  
# Accurately record all visible text, numbers, symbols, or labels appearing in the image.  
# Ensure that the textual content strictly matches the image without adding or omitting information.

# 5. Writing Style  
# Output a single, coherent paragraph of continuous natural language; do not use bullet points.  
# State facts only and avoid subjective judgments.

# 【Must Avoid】
# Do not speculate about emotions, intentions, identities, social attributes, or professions that are not directly visible.  
# Do not evaluate the value, quality, or desirability of objects.  
# Do not introduce content that does not exist in the image.  
# Do not use speculative language such as “possibly,” “seems,” “maybe,” or “guess.”  
# If an object cannot be confidently identified, describe its appearance or omit it rather than guessing—never fabricate information.

# Please output the [English] description:
# """

# --------------------------------------------------
# 第2版实验
zh_prompt_v3 = f"""
请根据输入图片，生成一段客观、完整但以主要内容为中心的[中文]描述（caption）。

【信息范围与优先级】
描述重点应放在图片中用于传达核心信息的主体内容区域，例如正文内容、主要标题、主要数据或关键信息块。
对于网页或界面截图，默认不描述、不提及以下内容，除非它们本身构成主要信息：
--顶部导航栏、菜单栏
--页脚区域
--备案信息、版权声明、法律条款
--辅助功能区、统计信息、装饰性元素
--页面底部的“词条统计”区域，如浏览次数和编辑次数等信息
--页面底部的“新手上路”“我有疑问”“投诉建议”等链接
--链接内容“条注销信息”、“国家企业信用信息公示系统”

【必须做到】
在主要内容范围内，尽可能完整地描述所有可辨认的信息，包括文字、对象、结构及其相互关系。
凡属于主要内容区域的文字，应逐字转写，不得使用“如、等、包括、例如”等概括性或省略性表达替代原文。
清楚说明核心元素之间的空间关系（如“左侧”“右上角”“前方”“后方”“相邻”“围绕”“位于……之上”）、层级关系或对应关系。
若存在互动或动作，说明 谁对什么做了什么。
若是地图，描述方向方位、不同地标之间的位置关系。

【必须避免】
不推测不可见信息（身份、情绪、意图等）。
不评价内容价值或质量。
不描述已被明确列为“默认忽略”的页面区域。
输出为一段连续、自然的中文文字，仅陈述图像中主要内容的客观事实，注意无需提及辅助区域，不要在最后进行“总结”。

请输出[中文]描述：
"""

en_prompt_v3 = f"""
Please generate an objective, complete [English] caption based on the input image, focusing on the main content.

【Scope and Priority of Information】
Focus the description on the main content area that conveys the core information in the image, such as text, main titles, key data, or critical information blocks.  
For web pages or interface screenshots, do not describe or mention the following areas unless they themselves constitute main information:  
-- Top navigation bar or menu bar  
-- Footer area  
-- Record filing information, copyright notices, legal terms  
-- Auxiliary functional areas, statistical information, decorative elements  
-- “Entry statistics” at the bottom of the page, such as view count or edit count  
-- Bottom links such as “Getting Started,” “I have questions,” or “Feedback and Complaints”
-- Link content“Deregistration Information,” “National Enterprise Credit Information Publicity System” 

【Mandatory Requirements】
Within the main content area, describe all identifiable information as completely as possible, including text, objects, structures, and their relationships.  
For text in the main content area, transcribe it verbatim; do not use generalized or omitted expressions such as “e.g., including, etc.”  
Clearly describe spatial relationships among core elements (e.g., “left side,” “top right,” “in front of,” “behind,” “adjacent to,” “surrounding,” “located above”), hierarchical relationships, or correspondences.  
If there are interactions or actions, describe who is doing what to what.  
If it is a map, describe directions, orientations, and positional relationships among landmarks.

【Prohibited】
Do not infer unseen information (such as identity, emotions, intentions).  
Do not evaluate the value or quality of content.  
Do not describe areas explicitly listed as “default ignore.”  
Output a continuous, natural English text describing only the objective facts of the main content in the image. Do not mention auxiliary areas or provide a “summary” at the end.

Please output the [English] caption:
"""