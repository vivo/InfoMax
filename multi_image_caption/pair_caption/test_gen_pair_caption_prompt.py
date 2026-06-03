# 单图caption
zh_caption_prompt_single = f"""
根据给定图片，生成一段客观、完整但以主要内容为中心的[中文]描述（caption）。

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

en_caption_prompt_single = f"""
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

# -------------------------------------------------------------
# pair caption
zh_caption_prompt_pair_v4 = f"""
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

【语言与输出】
-- 语言需客观、精炼、信息密集。将单图内容细节与对比分析无缝融合。
-- 避免使用“第一张图”、“左图”等顺序性指代，用内容本身来区分。
-- **绝对避免**提及页面布局、颜色、栏目结构、平台属性等非核心形式信息。**禁止**将页面格式一致性作为分析要点。
-- 输出应为一段**连贯的中文文本**，仅包含最终生成的描述。

【示例】
这两份材料均聚焦于探讨中国近代历史变迁中的关键角色。
其中一份材料的核心是著作《千古大变局：影响近代中国的十一个关键人物》，该书由曾纪鑫所著，广西师范大学出版社于2008年出版。其内容系统地分析了洪秀全、曾国藩、李鸿章、张之洞、严复、慈禧、康有为、梁启超、孙中山、袁世凯、宋教仁这十一位人物，旨在通过他们多维度的生涯揭示近代中国社会、政治与思想领域的剧烈转型。
另一份材料则是一份人物传记词条，其核心对象是**鲍光猷（1733-1790）**，一位清代的盐商。词条详细介绍了他的生平背景、作为盐商的经营活动及其在清代盐业经济中的角色与贡献，为理解清代中期商业资本与社会结构提供了具体个案。

二者的核心相同点在于，它们都是对**中国特定历史时期（清代至近代）社会结构中的活跃分子**进行的历史性审视与研究。
然而，它们存在关键差异：前者《千古大变局》选取的是**全国性、高层级的政治与思想领袖**，他们的决策与行动直接塑造了国家命运，时间跨度集中于**晚清至民国初年**的剧变时代；后者鲍光猷的词条则聚焦于一位**地方性、经济领域的商业精英**，其影响主要在于**清代中期的特定行业与经济网络**。
这种差异揭示了中国历史叙事的两个重要维度：宏观的“大历史”叙事关注改变国家走向的巨人，而微观的社会经济史则关注构成时代基石的个体与行业。二者形成了一种**宏观与微观、政治史与社会经济史的互补关系**。
并置二者，有助于理解近代中国的转型不仅是精英政治的更迭，也是深层社会经济结构演变的结果，鲍光猷所代表的商业阶层实际上是曾国藩、李鸿章等人所推行洋务运动试图维系与改造的社会基础之一。
"""
