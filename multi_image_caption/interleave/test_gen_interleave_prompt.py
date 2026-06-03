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

#------------------------------------------------------
# zh_interleave_prompt = f"""
# 你将收到多张图片（至少两张），请将它们作为一个整体进行理解，然后生成一段**连续、完整、逻辑连贯的文本**。文本可以是故事、现象描述、道理阐述或其他整体叙述形式，但必须将多张图片的信息融合在一起，而不是逐张描述。

# 请使用以下规则生成文本：

# 1. 用 `<image>` 占位符表示图片在文本中的位置，每张图片对应一个 `<image>`，并自然嵌入故事或叙述中。
# 2. 文本应当整体连贯，语句自然流畅，前后逻辑通顺，不出现“第一张图”“第二张图”等提示。
# 3. 在描述时尽量抓住图片中的核心元素、主要对象、重要动作或场景，可适当抽象化，将多张图片信息串联成一个故事或完整叙述。
# 4. 可以适度发挥创意，将不同图片的内容合理联系，但不要编造图片中不存在的主要信息。
# 5. 文本应为自然书面表达，不使用列表、编号或对话框形式。
# 6. 只输出最终文本，不加任何解释、分析或标签。

# 示例输出格式：
# 中山交警：真的！
# <image>
# 酒后可以驾驶电动自行车吗。答：不可以。
# <image>
# 红灯亮起时，车辆停在斑马线上算闯红灯吗。答：视情况而定。
# <image>
# 驾照被注销后，还能恢复吗。答：两种情形可恢复。
# ...
# """

# zh_interleave_prompt_v2 = f"""
# 你将根据给定的一组图片生成一个连贯的故事。请严格按照以下要求：

# 1 **判断图像可用性与组合性**  
# - 仔细观察所有图片内容，判断是否可以作为一组组合生成故事。  
# - 只选择那些能够合理组合在同一段故事中的图片，忽略不适合或信息不足的图片。  
# - 每张选择的图片必须能够在故事中明确体现，不允许模糊猜测或凭想象生成。  

# 2 **选择图像并分配编号**  
# - 为每张选择的图片分配唯一编号，占位符命名规则：Image_1, Image_2, …  
# - 编号顺序与输入图片顺序无关，可以根据故事逻辑自由排列。  
# - 每个编号在故事中只使用一次。
# - 每个占位符在全文中【必须且只能出现一次】。
# - 严禁重复使用同一个占位符。

# 3 **故事生成**  
# - 生成一个完整连贯的故事，将选定图片自然融入场景，不要单独为每张图片写独立段落、不要为每张图片单独写一段“说明”式描述。
# - 在故事中自然嵌入占位符，示例：
# “午后的阳光慵懒地洒进房间，<Image_2>一只橘白色的小猫轻盈地跳上窗台，尾巴悠闲地晃动着。
# 不远处的书桌前，<Image_1>一个戴红帽子的男孩正沉浸在书本的世界里，偶尔抬眼看向窗边的小猫。
# <Image_3>窗外的草地像铺开的绿色绒毯，在阳光下闪着细碎的光。他想，这样的午后真该去外面走走。”
# - 占位符必须在故事中使用，不要全部堆在开头或结尾，要融入到场景描写和故事情节中。  
# - 故事连贯自然，但禁止编造与图片不符的内容。
# - 故事描述应该语言丰富自然、衔接自然，不要加很多关于图片的细节，显得太刻意，图片应像插图一样，自然嵌入情节发展中。
# 占位符必须：
# - 直接嵌入到相关句子中
# - 出现在与该图像内容相关的句子前部
# - 不要集中堆在开头或结尾

# 4 内容限制
# - 禁止编造图片中不存在的具体细节。
# - 禁止过度分析图片细节。
# - 图片内容只作为情节的一部分，不要写成“图像说明书”。
# - 故事应自然、文学性适度，不要过于夸张。
# - 不要重复描述同一画面。
# - 同一图片只允许在一个位置出现。

# 5 **输出格式**  
# - 输出文本中每条图片描述必须使用占位符开头或嵌入到句子中，且放到故事中相关内容的前面。如：<Image_编号> 与图片相关的故事内容
# - 不使用编号的图片描述不应出现在输出中。  
# - 保持占位符与图片的一一对应关系。  
# - 直接输出最终故事正文。
# - 不要输出分析过程。
# - 不要解释你的选择。
# - 不要输出“故事开始/结束”等标题。
# - 不要列出编号说明。
# - 不要添加额外格式。

# 6 **示例**  
# 早上是养胃“黄金期”，常吃3种早餐，或对胃好\n由于现在年轻人的生活不规律，导致出现了各种各样的疾病，其中胃病是比较普遍的，俗话说“10人9胃病”，很多人都出现过胃部不适的症状，有的人会选择去医院做检查，有的人直接去药店买药吃。\n<image>\n对于胃不好的人来说，吃药是一回事儿，在平时也要注意养胃，毕竟胃病三分靠治，7分靠养。\n每一个人都要有一些自己的追求，有一个近一点的追求和远点的追求，而且有追求的人很健康，所以活了这么大，到现在还有追求，这辈子都是靠追求整合身体的灵魂。\n01为什么说早餐对身体很重要呢。\n因为早上七到九点是胃经活跃的时候，也是吃早餐的时候，胃在条件反射作用下，最开始蠕动分泌胃液。\n胃液的主要成分是盐酸和胃蛋白酶能够帮助我们消化吃进去的食物，如果这时候不吃饭的话，胃的分泌功能会逐渐退化，即便以后再吃饭也会引起消化不良，出现各种胃部疾病。\n<image>\n因此对于胃不好的人来说，早餐是非常重要的，一定要及时吃早餐，这也属于养胃的一部分。\n02温馨提醒：早上是养胃“黄金期”，常吃3种早餐，或对胃好\n牛奶\n牛奶里面含有丰富的优质蛋白质，既能给身体补充能量，提高自身抵抗力和免疫力，同时还能有效保护胃黏膜，减轻胃酸对胃黏膜的腐蚀，对于胃不好的人来说，建议早上起床之后喝一杯温牛奶。\n<image>\n鸡蛋\n鸡蛋也被称为最有营养的早餐既能补充机体所需要的蛋白质，还能给身体补充卵磷脂维生素，而且鸡蛋软软糯糯的更容易被消化也能给胃部粘膜形成一层保护膜，有效保护胃部，减少胃酸对胃黏膜的腐蚀。\n蔬菜\n早上的时候一定要增加蔬菜水果的比例，才能让机体补充各种维生素和微量元素，做到营养均衡，为了减轻对肠胃的负担，可以在早餐的时候吃一点蔬菜沙拉或者直接吃水煮菠菜和水煮西兰花，既有营养更有利于清肠道。\n<image>\n03胃不好的人平时可以多吃这些养胃食物，看看有你爱吃的吗。\n南瓜\n南瓜含有丰富的果胶，可以保护胃部粘膜免受刺激，减少溃疡，用南瓜煮粥或者是煲汤，都可以更好的滋养肠胃，适当吃南瓜还能减少肠胃负担。\n山药\n山药有健脾益胃帮助消化的作用，山药当中含有的淀粉酶更有利于脾胃消化吸收，脾胃虚弱的人一定要多吃点山药。\n<image>\n甘蓝\n甘蓝里面含有维生素U维生素K1，不仅能够抗胃溃疡，还能帮助修复胃黏膜，同时还能抑制幽门螺杆菌滋生，保持胃部细胞活跃旺盛。\n生花生\n相信大家也都听说，过胃不好的人可以多吃一点花生米，其中吃生花生米是最好的，生花生米里面含有大量的蛋白质和脂肪，能够帮助中和胃酸同时还能在胃黏膜表面形成一层保护膜。\n<image>
# """

# zh_interleave_prompt_v3 = f"""
# 你将根据给定的一组图片生成一个连贯的故事。请严格按照以下要求：

# 1 **判断图像可用性与组合性**  
# - 仔细观察所有图片内容，判断是否可以作为一组组合生成故事。  
# - 只选择那些能够合理组合在同一段故事中的图片，忽略不适合或信息不足的图片。  
# - 每张选择的图片必须能够在故事中明确体现，不允许模糊猜测或凭想象生成。  

# --------------------------------
# 2 分配占位符（严格唯一）
# - 为每张选中的图片分配唯一占位符：
#   <Image_1>, <Image_2>, <Image_3> …
# - 编号顺序可根据故事逻辑安排，与输入顺序无关。
# - 每个占位符在全文中只能出现一次。
# - 不允许重复、遗漏或新增编号。

# --------------------------------
# 3 生成连贯故事
# - 生成一个自然流畅的完整故事。
# - 图片应像插图一样自然嵌入情节发展中。
# - 不要为每张图片单独写说明段落。
# - 占位符必须嵌入到相关句子中，并出现在与其内容相关的句子前部。
# - 不要将占位符集中堆在开头或结尾。

# 示例嵌入方式：
# “午后的阳光洒进房间，<Image_2>一只小猫跳上窗台。”
# “远处山谷在薄雾中若隐若现，<Image_1>瀑布从峭壁间倾泻而下。”

# --------------------------------
# 4 内容要求
# - 禁止编造图片中不存在的具体细节。
# - 禁止重复描述同一画面。
# - 不要过度分析图片。
# - 不要加入图片的过多细节，显得刻意。
# - 故事语言自然、连贯，不过度夸张。

# --------------------------------
# 5 输出要求
# - 仅输出最终故事正文。
# - 不输出分析或解释。
# - 不添加标题或额外格式。

# --------------------------------
# 6 示例
# “午后的阳光慵懒地洒进房间，<Image_2>一只橘白色的小猫轻盈地跳上窗台，尾巴悠闲地晃动着。
# 不远处的书桌前，<Image_1>一个戴红帽子的男孩正沉浸在书本的世界里，偶尔抬眼看向窗边的小猫。
# <Image_3>窗外的草地像铺开的绿色绒毯，在阳光下闪着细碎的光。他想，这样的午后真该去外面走走。”
# """

# zh_interleave_prompt_v4 = f"""
# 【任务目标】
# 根据提供的图片序列，生成一段自然流畅、信息准确的图文交织（Interleave）内容。内容能够为模型预训练提供高质量的图文对齐语料。

# 【核心规则：严谨与自然】
# 1. 名词/动作锚定（对齐核心）： - 占位符 <Image_n> 必须紧跟在它所描述的核心事物、具体特征或交互动作之后。
# 示例： “这枝系着丝带的白花 <Image_1>” 或 “他直接躺在警车旁 <Image_2>”。
# 2. 绝对禁令（去干扰）：
# 严禁导游词： 禁用“首先、接着、最后、视角转向、画面呈现、如图所示”等生硬衔接。
# 严禁幻觉推测： 仅描述图中清晰可见的元素。禁止编造图中模糊不清、无法辨认的细节（如看不清的文字内容、阴影里的物体）。
# 严禁过度抒情： 避免使用“美不胜收”、“令人心碎”等无法与像素对应的抽象情感词。
# 3. 图片筛选与唯一性：
# 按需取用： 从给定的图片中筛选出逻辑关联最强的几张进行创作（无需全部使用）。
# 单次出现： 每个选中的图片占位符在全文中必须且只能出现一次。
# 逻辑顺序： 占位符的编号顺序应符合叙事的时间或空间动线，不强制要求按输入顺序排列。

# 【撰写风格参考】
# 知识类： 侧重对图中数据、符号、排布的客观解读。
# 纪实类： 侧重对人物动作、环境证据、时间线索的还原。

# 【特别修正指令】
# 拒绝模板化： 严禁出现“第一张图显示了...”、“图片展现了...”这种解说词。
# 直接切入叙事： 想象你正在编写一本名为《视觉史》的书籍或一篇深度推文，直接从内容开始，以内容结束。
# 逻辑缝合技巧： 如果图片间无法强行关联，请使用**“对比”或“转场”**。例如：“从维多利亚时代的着装规范 <Image_1> 跨越到大洋彼岸的权力中心 <Image_3>，仪式感始终是文明的底色。”

# 【应用示例（以“周易取名”为例）：】
# “周易取名并非简单的缺什么补什么。
# 真正的命理分析需要依托严谨的生辰八字排盘 <Image_1>。从这张庚金与亥水交织的命格来看，丁火虽然有比肩相助，但由于月干戊土的阻隔，日主实际上处于一种似有若无的孤立状态。
# 很多人容易被市面上的评分软件误导 <Image_2>。这些软件往往只通过加减法计算五行个数，忽略了“从格”这种特殊的能量流动。在命格气势相对专一的情况下 <Image_3>，盲目补齐所缺的五行，反而会破坏原本清纯的格局。
# ”
# """

# 训练数据合成使用版本
zh_interleave_prompt_v5 = f"""
你将根据给定的一组图片生成一个连贯的[中文]图文故事。请严格遵循以下要求：

1 图片筛选与组合
- 仔细观察所有图片，判断哪些能够合理组合在同一段故事中。  
- 仅选择能够在故事中明确体现的图片，忽略信息不足或不相关的图片。  
- 每张选中的图片必须自然融入故事情节，不允许凭想象编造不存在的细节。

2 占位符规则
- 为每张选中的图片分配唯一占位符：<Image_1>, <Image_2>, <Image_3> …  
- 编号顺序可根据故事逻辑安排，与输入顺序无关。  
- 每个占位符在全文中只能出现一次，不得重复、遗漏或新增。

3 故事生成要求
- 生成自然流畅的完整故事，让图片像插图一样嵌入叙事。  
- 占位符必须紧贴其对应的核心事物、特征或动作，放在句子前部自然出现。  
- 避免模板化表达（如“这张图片展示了…”、“如图所示”等）。  
- 禁止幻觉或过度抒情，只描述图片中清晰可见的元素。  
- 不要单独为每张图片写段落，也不要重复描述同一画面。

4 语言风格
- 可以使用故事化或纪实化语言，但要自然、连贯，不生硬。  
- 可通过环境描写、人物动作或事件发展将图片逻辑串联。  
- 如果图片间关联不明显，可用“对比”“转场”等自然方式衔接。

5 输出要求
- 仅输出最终故事正文，不输出分析或提示。  
- 故事中每个占位符出现一次且仅一次。

示例嵌入方式：
“午后的阳光洒进房间，<Image_2>一只小猫跳上窗台。  
不远处的书桌前，<Image_1>一个戴红帽子的男孩正沉浸在书本世界里。  
<Image_3>窗外的草地像铺开的绿色绒毯，他想，这样的午后真该去外面走走。”
"""

en_interleave_prompt_v5 = f"""
You will generate a coherent [English] illustrated story based on a given set of images. Please strictly follow the requirements below:

1. Image Selection and Combination
* Carefully examine all images and determine which ones can be reasonably combined into the same story.
* Only select images that can be clearly reflected in the narrative; ignore those with insufficient information or irrelevant content.
* Each selected image must be naturally integrated into the storyline. Do not invent details that are not visible in the images.

2. Placeholder Rules
* Assign a unique placeholder to each selected image: <Image_1>, <Image_2>, <Image_3>, …
* The numbering order should follow the story logic and does not need to match the input order.
* Each placeholder must appear exactly once in the entire text—no repetition, omission, or addition is allowed.

3. Story Generation Requirements
* Produce a natural and fluent complete story, embedding the images like illustrations within the narrative.
* Each placeholder must be placed near the core subject, feature, or action it represents, and appear naturally in the earlier part of the sentence.
* Avoid template-like expressions (e.g., “This image shows…”, “As shown in the picture…”).
* Do not hallucinate or add excessive embellishment; only describe elements that are clearly visible in the images.
* Do not write a separate paragraph for each image, and do not repeatedly describe the same scene.

4. Language Style
* You may use a narrative or documentary tone, but ensure the story is natural and coherent, not stiff.
* Connect the images logically through environmental details, character actions, or event progression.
* If the relationship between images is not obvious, use natural transitions such as contrast or scene shifts.

5. Output Requirements
* Output only the final story text; do not include analysis or prompts.
* Each placeholder must appear exactly once and only once in the story.

Example embedding style:
“In the afternoon sunlight streaming into the room, <Image_2> a kitten leaps onto the windowsill.
Not far away at the desk, <Image_1> a boy in a red hat is immersed in his book.
Outside the window, <Image_3> the lawn spreads like a green carpet, and he thinks it might be the perfect afternoon to go out for a walk.”
"""

# 图像信息要确定了才可以，不要模糊猜测使用；image占位符要在文中使用，不要堆在一起，比如最前面或者最后面；
# 先判断能否作为一组图像，选择几个可以组合的图像，能的话再生成文本