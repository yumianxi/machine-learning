import pandas as pd
from zhipuai import ZhipuAI
import json
import os
import re

# --- 1. 科目映射（科目名称 -> 科目类别）---
SUBJECT_MAPPING = {
    "高等数学": "自然科学",
    "古代汉语": "其他",
    "动物生理学": "自然科学",
    "人体解剖学": "自然科学",
    "马克思主义基本原理": "社会科学",
    "生物化学与病理学": "自然科学",
    "生物化学": "自然科学",
    "生物学": "自然科学",
    "化学": "自然科学",
    "中国公务员考试": "其他",
    "中国宪法": "社会科学",
    "中医学": "其他",
    "语文": "人文艺术",
    "民法": "社会科学",
    "计算机基础": "自然科学",
    "计算机网络": "自然科学",
    "计算机编程语言": "自然科学",
    "刑法学": "社会科学",
    "时事政治": "社会科学",
    "Dance": "人文艺术",
    "数据结构": "自然科学",
    "发展与教育心理学": "社会科学",
    "经济学": "其他",
    "教育研究方法": "社会科学",
    "实验心理学": "社会科学",
    "电影学": "人文艺术",
    "美术": "人文艺术",
    "地理": "自然科学",
    "历史基础": "人文艺术",
    "中国教育史": "社会科学",
    "外国教育史": "社会科学",
    "中国法制史": "社会科学",
    "历史": "人文艺术",
    "人文医学": "自然科学",
    "免疫学": "自然科学",
    "内科学": "自然科学",
    "毛泽东思想概论": "社会科学",
    "心理学导论": "社会科学",
    "法理学": "社会科学",
    "线性代数": "自然科学",
    "管理学": "其他",
    "数学": "自然科学",
    "近代史": "人文艺术",
    "世界近代史": "人文艺术",
    "思想道德修养": "社会科学",
    "音乐": "人文艺术",
    "小说学": "其他",
    "操作系统": "自然科学",
    "中国近现代史纲要": "社会科学",
    "药理学": "自然科学",
    "物理": "自然科学",
    "生理学": "自然科学",
    "政治": "社会科学",
    "计算机组成原理": "自然科学",
    "教育学原理": "社会科学",
    "概率论": "自然科学",
    "教学心理学": "社会科学",
    "宗教学": "其他",
    "社会学": "社会科学",
    "口腔医学": "自然科学",
    "外科学": "自然科学",
}

# --- 2. 配置参数 ---
API_KEY = "e06526b52df344c28e2be3c1b6fd456d.XWpoXf4jIGbieNkW"  # 请替换为有效的Key
MODEL_NAME = "glm-4-flash"
OUTPUT_CSV = "generated_questions.csv"

# --- 3. 提取所有原始科目（保持顺序）---
RAW_SUBJECTS = list(SUBJECT_MAPPING.keys())
print(f"共发现 {len(RAW_SUBJECTS)} 个原始科目。")

# --- 4. 加载已有试题内容（用于去重）---
existing_contents = set()
if os.path.exists(OUTPUT_CSV):
    try:
        existing_df = pd.read_csv(OUTPUT_CSV, encoding='utf-8-sig')
        if '试题内容' in existing_df.columns:
            existing_contents = set(existing_df['试题内容'].astype(str))
        print(f"已加载历史文件，现有 {len(existing_contents)} 道试题。")
    except Exception as e:
        print(f"读取历史文件失败，将忽略并重新生成：{e}")

append_mode = os.path.exists(OUTPUT_CSV) and len(existing_contents) > 0


# --- 5. 生成函数（返回包含完整五列的字典）---
def generate_question_for_subject(subject_name: str) -> dict:
    client = ZhipuAI(api_key=API_KEY)
    prompt = f"""
    你是一名资深的“{subject_name}”学科专家。请为该科目设计一道难度为“较难”的试题。
    要求：
    - 自动选择一个该科目中重要且具有挑战性的知识点。
    - 试题应逻辑严谨、表述清晰，适合考察高级理解或应用能力。
    - 必须严格按照以下JSON格式返回，不要添加任何额外解释或文本：
    {{
        "试题内容": "具体问题文本",
        "知识点": "自动选定的知识点名称",
        "难度": "较难"
    }}
    """
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        clean_content = re.sub(r'^```json\s*|\s*```$', '', content.strip(), flags=re.MULTILINE)
        data = json.loads(clean_content)

        # 补充科目类别和科目名称
        subject_category = SUBJECT_MAPPING.get(subject_name, "其他")
        data["科目类别"] = subject_category
        data["科目名称"] = subject_name
        # 确保字段顺序：试题内容,难度,科目类别,科目名称,知识点
        ordered_data = {
            "试题内容": data["试题内容"],
            "难度": data["难度"],
            "科目类别": data["科目类别"],
            "科目名称": data["科目名称"],
            "知识点": data["知识点"]
        }
        return ordered_data
    except Exception as e:
        print(f"生成失败，科目 '{subject_name}' 出错：{e}")
        return None


# --- 6. 逐题生成并检查重复 ---
new_questions = []
stop_generation = False

for idx, subject in enumerate(RAW_SUBJECTS, start=1):
    if stop_generation:
        print("由于检测到重复试题，停止生成后续科目。")
        break

    print(f"[{idx}/{len(RAW_SUBJECTS)}] 正在生成科目 '{subject}' 的试题...")
    q = generate_question_for_subject(subject)
    if q is None:
        continue

    if q["试题内容"] in existing_contents:
        print(f"⚠ 检测到重复试题内容，停止生成。重复内容：{q['试题内容'][:50]}...")
        stop_generation = True
        break
    else:
        new_questions.append(q)
        existing_contents.add(q["试题内容"])
        print(f"   ✓ 生成成功，内容不重复。")

# --- 7. 保存（追加或新建）---
if new_questions:
    new_df = pd.DataFrame(new_questions)
    # 确保列顺序
    new_df = new_df[["试题内容", "难度", "科目类别", "科目名称", "知识点"]]

    if append_mode and os.path.exists(OUTPUT_CSV):
        new_df.to_csv(OUTPUT_CSV, mode='a', header=False, index=False, encoding='utf-8-sig')
        print(
            f"已追加 {len(new_questions)} 道新试题到 {OUTPUT_CSV}（原有 {len(existing_contents) - len(new_questions)} 道）")
    else:
        new_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        print(f"已创建 {OUTPUT_CSV}，包含 {len(new_questions)} 道试题。")
else:
    if stop_generation:
        print("未生成任何新试题（因检测到重复）。")
    else:
        print("未能成功生成任何试题，请检查API Key或网络设置。")