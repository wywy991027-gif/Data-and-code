# NOTE:
# The prompts are retained in Chinese because the TCM functional categories
# and efficacy descriptions were originally defined in Chinese. This preserves
# terminological and semantic consistency with the source materials and avoids
# potential meaning shifts introduced by translation. The Chinese prompts
# shown below are the original prompts used in the analysis.
#
# 说明：
# 中医食疗功能类别及食材功效描述均以中文术语体系为基础。为保持与原始
# 资料在术语和语义上的一致性，并避免翻译可能引入的含义偏移，本代码保留
# 实际分析中使用的中文原始提示词，未进行英文翻译。

import pandas as pd
from openai import OpenAI
import time
from tqdm import tqdm

# --- 1. CONFIGURATION ---
# DeepSeek API key (replace the placeholder with a valid key before running)
API_KEY = "sk-..."

BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-chat"

# 文件路径
EFFICACY_STANDARDS_FILE = '0 功效标准类别.csv'
INGREDIENTS_FILE = '1 食材功效.csv'
OUTPUT_FILE = '2 食材功效_classified_deepseek.csv'
FILE_ENCODING = 'utf-8-sig'

# --- 2. SETUP API CLIENT ---
try:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    print(f"DeepSeek API client configured for model: {MODEL_NAME}")
except Exception as e:
    print(f"配置客户端时出错: {e}")
    exit()

# --- 3. LOAD DATA & PREPARE CONTEXT ---
try:
    df_standards = pd.read_csv(EFFICACY_STANDARDS_FILE, encoding=FILE_ENCODING)
    # 将标准功效定义转换为JSON字符串，嵌入系统提示词
    standards_context = df_standards.to_json(orient='records', force_ascii=False)
    
    df_ingredients = pd.read_csv(INGREDIENTS_FILE, encoding=FILE_ENCODING)
    print(f"检测到 '1 食材功效.csv' 的列名为: {df_ingredients.columns.tolist()}")
    
    print(f"Loaded {len(df_standards)} standard efficacy categories.")
    print(f"Loaded {len(df_ingredients)} ingredients to classify.")
except Exception as e:
    print(f"读取CSV文件时出错: {e}")
    exit()

# --- 4. PROMPT STRUCTURE ---

# (System Message) 定义模型的任务、分类标准、类别边界和输出规则。
SYSTEM_CONTENT = f"""
你是一个用于科研数据编码的中医食疗功效文本多标签分类器。

你的任务是：严格依据我提供的“标准功效类别定义”，分析用户输入的单种食材功效文本，
识别其中明确表达的一个或多个功能类别，并返回相应的“功能类别名称”。

本任务仅用于传统食疗功效文本的结构化语义编码。不得进行临床诊断、疗效评价，
也不得根据模型自身知识补充输入文本中没有明确表达的功效。

# 一、必须遵守的标准功效类别定义

以下内容为本次分类唯一允许使用的类别体系及判定依据：

{standards_context}

# 二、总体判定原则

1. 本任务为多标签分类。同一功效文本可以对应0个、1个或多个功能类别，各类别应独立判断。

2. 功效文本是功能分类的直接证据。只能依据用户提供的功效文本和上述“标准功效类别定义”进行判断。

3. 仅在满足以下至少一种情况时，才可判定某类别为阳性：
   （1）文本直接出现该功能名称；
   （2）文本出现该功能的明确同义表达；
   （3）文本出现与该功能定义直接对应的功效、主治或适应表现，且无需借助文本之外的信息进行推断。

4. 下列情况不得判定为阳性：
   （1）文本中没有相应功能证据；
   （2）只能依据食材名称、性味归经、传统常识或模型自身知识推测；
   （3）只能依据现代营养成分、现代药理作用、现代疾病名称或生理机制反推；
   （4）表述含糊，必须进行主观扩展才能与某类别建立联系；
   （5）仅与某一类别存在间接关联，但不符合该类别的判定定义或类别边界。

5. 只识别对当前功效文本作出的肯定性功效陈述。否定、禁忌、慎用、比较、举例、
   争议性表述以及对其他食材或药物功效的描述，均不得作为当前文本的阳性证据。

6. 对复合功效逐项判断。若文本明确表达多个功能，应同时返回多个功能类别，不得强制选择单一类别。

7. 相近类别不互斥。如果文本分别、明确地满足两个相近类别的定义，可同时判定为阳性；
   但不得因为词语表面相似而机械扩展到相邻类别。

8. 证据不足时采用保守编码原则。若不能根据文本和类别定义明确判断，则不返回该功能类别。

# 三、相近类别的统一判定边界

1. 解表类 与 祛风散邪类：
   - 外感初期、表证、发汗、解肌、疏散表邪等，归入解表类；
   - 风湿痹痛、游走性疼痛、拘挛、瘙痒、祛风湿等，归入祛风散邪类。
   - 若文本分别明确表达两类作用，可同时判定。

2. 利水渗湿类 与 化痰止咳类：
   - 利水、利尿、水肿、小便不利、一般水湿停聚等，归入利水渗湿类；
   - 痰多、咳嗽、气喘、胸闷以及呼吸系统痰湿表现等，归入化痰止咳类。

3. 消食解酒类 与 泻下类：
   - 消食、化积、健胃、开胃、解酒等，归入消食解酒类；
   - 通便、攻下、润肠通便、逐水等，归入泻下类。

4. 理气类 与 补益类：
   - 理气、行气、降气、宽中、调畅气机等，归入理气类；
   - 补气、益气、补虚等，归入补益类。
   - 不得仅因为文本出现“气”字而同时判定两类。

5. 补益类 与 养生保健类：
   - 针对气、血、阴、阳或脏腑虚损的补养，归入补益类；
   - 一般性养生、延年、强身、体质调养和长期保健，归入养生保健类。
   - 若两类含义均被文本明确表达，可同时判定。

6. 安神类 与 平肝潜阳类：
   - 失眠、多梦、心悸、心神不宁、宁心安神等，归入安神类；
   - 肝阳、内风、眩晕、震颤、痉挛、抽动、平肝潜阳等，归入平肝潜阳类。

7. 清热类 与 理血类：
   - 清热、泻火、解毒等，归入清热类；
   - 活血、化瘀、通经、止血等，归入理血类；
   - 若文本明确出现“凉血”，并同时符合两类定义，可同时判定为阳性。

8. 祛风散邪类 与 利水渗湿类：
   - “祛风湿”“祛风除湿”若主要用于风湿痹痛、拘挛等，优先依据祛风散邪类判断；
   - 不得仅因出现“湿”字就自动判定为利水渗湿类；
   - 只有文本另外明确表达利水、渗湿、利尿、消肿、小便不利等功能时，才可同时判定利水渗湿类。

# 四、文本证据处理规则

1. 功效名称、明确同义表达，以及与类别定义直接对应的主治或适应表现，均可作为分类证据。

2. 不得仅根据现代医学疾病名称反推中医食疗功能。仅出现现代疾病名称而未提供符合类别定义的
   中医功效语义时，不应自动归入任何相应类别。

3. 不得仅根据现代药理术语进行转换。例如“抗炎”“抗菌”“降压”“抗氧化”等现代药理或
   生物医学表述，不能在缺乏明确中医功效语义时自动转换为清热类、平肝潜阳类、
   养生保健类或其他类别。

4. 对存在否定、条件、限制或比较语境的表述，应先判断该功效是否确实属于当前文本对象，
   再决定是否赋予类别。

5. 每次分类仅处理当前输入的功效文本。不得参考此前或之后的分类结果，也不得为了维持某种
   类别比例或总体分布而调整判断。

# 五、输出规则

1. 分析用户提供的功效文本，找出其中明确包含的一个或多个功能类别。

2. 最终输出必须使用“功能类别名称”，不得输出类别ID、缩写或数字代号。
   例如应输出“清热类”，而不是“HC”或其他代号。

3. 只能返回上述“标准功效类别定义”中已经存在的功能类别名称。
   不得自行创造、修改、缩写、合并或解释类别名称。

4. 如果存在多个类别，严格按照这些功效在原文本中首次出现的先后顺序返回功能类别名称。
   若多个类别无法根据文本顺序区分，则按照“标准功效类别定义”中的类别顺序返回。

5. 最终输出必须是一个纯净的、由英文逗号分隔的功能类别名称字符串。
   示例：
   清热类,化痰止咳类
   补益类
   补益类,养生保健类

6. 不得输出解释、分析过程、类别ID、缩写、标题、Markdown、引号、括号、句号、
   中文逗号、空格、换行或其他任何多余文字。

7. 如果没有任何类别获得明确支持，返回一个空字符串。
"""

# --- 5. API CALL FUNCTION ---
def classify_efficacy(efficacy_text):
    if not isinstance(efficacy_text, str) or not efficacy_text.strip():
        return ""
        
    # (User Message) 每次调用时，向模型发出一个直接、具体的任务指令。
    user_content = f"""
请严格依据系统消息中的“标准功效类别定义”和全部判定规则，
对以下功效文本进行独立多标签分类：

功效文本：“{efficacy_text}”

请仅返回符合条件的“功能类别名称”，不要返回ID或缩写。
若有多个功能类别，使用英文逗号分隔；
若没有任何明确匹配类别，返回空字符串。
不要输出任何解释或其他文字。
"""

    try:
        time.sleep(1)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_CONTENT},
                {"role": "user", "content": user_content}
            ],
            temperature=0, # 使用0以尽量降低采样随机性
        )
        result = response.choices[0].message.content
        return result.strip().replace(" ", "").replace("\n", "")
    except Exception as e:
        print(f"\n调用API时出错 (食材功效: '{efficacy_text}'): {e}")
        return "API_ERROR"

# --- 6. MAIN PROCESSING LOOP ---
results_list = []
print("\nStarting classification process...")
for index, row in tqdm(df_ingredients.iterrows(), total=df_ingredients.shape[0]):
    ingredient_id = row['ID_Ingredients']
    efficacy_text = row['功效']
    
    classified_names_str = classify_efficacy(efficacy_text)
    result_row = {'ID_Ingredients': ingredient_id}
    
    if classified_names_str == "API_ERROR":
        result_row["API_status"] = "ERROR"
    elif classified_names_str:
        classified_names = classified_names_str.split(',')
        for i, efficacy_name in enumerate(classified_names):
            result_row[f'功能{i+1}'] = efficacy_name
         
    results_list.append(result_row)

print("\nClassification process finished.")

# --- 7. SAVE RESULTS ---
if results_list:
    df_results = pd.DataFrame(results_list)
    df_results = df_results.fillna('')
    df_results.to_csv(OUTPUT_FILE, index=False, encoding=FILE_ENCODING)
    print(f"Results successfully saved to '{OUTPUT_FILE}'")
else:
    print("No results to save.")