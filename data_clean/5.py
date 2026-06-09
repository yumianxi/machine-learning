import pandas as pd
from zhipuai import ZhipuAI
import json
import os
import re
import time

# ========== 1. 配置参数 ==========
TARGET_SUBJECTS = ["语文", "数学", "英语", "物理", "化学", "生物", "历史", "地理", "政治"]
# 每个知识点生成多少道题
QUESTIONS_PER_KNOWLEDGE = 20  # 可根据需要改为 20~25
# 各学科的知识点列表（手动指定，确保每个知识点都足够重要，且能生成多道题）
SUBJECT_KNOWLEDGE = {
    "语文": ["文言文实词理解与翻译", "作文立意与结构分析", "现代文阅读之修辞手法赏析"],
    "数学": ["导数与函数极值", "数列通项与求和", "圆锥曲线综合应用"],
    "英语": ["非谓语动词", "定语从句与名词性从句", "阅读理解推理判断题"],
    "物理": ["牛顿第二定律与连接体问题", "电磁感应综合", "动量守恒与能量守恒"],
    "化学": ["化学平衡移动与计算", "有机推断与同分异构", "电化学原理与应用"],
    "生物": ["遗传定律与概率计算", "光合作用与细胞呼吸综合", "神经-体液调节"],
    "历史": ["中国古代政治制度演变", "西方人文主义发展", "近代中国反侵略斗争"],
    "地理": ["大气环流与气候类型", "地球自转公转的地理意义", "区域可持续发展"],
    "政治": ["矛盾分析法", "经济全球化影响", "国家宏观调控"],
}

# API 配置
API_KEY = "e06526b52df344c28e2be3c1b6fd456d.XWpoXf4jIGbieNkW"
MODEL_NAME = "glm-4-flash"
OUTPUT_CSV = "新数据.csv"

# ========== 2. 加载已有数据（去重）==========
existing_contents = set()
existing_pairs = set()  # (科目名称, 知识点, 试题内容) 其实试题内容已全局唯一，这里仅用于快速判断
if os.path.exists(OUTPUT_CSV):
    try:
        existing_df = pd.read_csv(OUTPUT_CSV, encoding='utf-8-sig')
        if '试题内容' in existing_df.columns:
            existing_contents = set(existing_df['试题内容'].astype(str))
        # 也可以记录已有的 (科目,知识点) 组合，但不强制避免重复知识点（因为我们就是要重复）
        print(f"已加载历史文件，现有 {len(existing_contents)} 道试题。")
    except Exception as e:
        print(f"读取历史文件失败，将忽略并重新生成：{e}")

append_mode = os.path.exists(OUTPUT_CSV) and len(existing_contents) > 0


# ========== 3. 生成函数（固定知识点）==========
def generate_question_for_knowledge(subject: str, knowledge: str, attempt: int) -> dict:
    """
    针对指定学科和知识点，生成一道较难试题。
    attempt 用于调整 prompt 避免重复内容。
    """
    client = ZhipuAI(api_key=API_KEY)
    # 提示模型该知识点下已经生成过的部分内容（前50字），避免重复
    avoid_hint = ""
    # 注意：这里无法直接获取已生成的所有试题内容，但可以在调用层判断重复后重试。
    # 在 prompt 中不写具体已生成内容，因为 token 过多，仅做一般性提示。
    prompt = f"""
你是一名资深的“{subject}”学科专家。请设计一道难度为“较难”的试题。
【固定知识点】必须严格围绕“{knowledge}”这个知识点出题。
【要求】
- 试题应具有挑战性，考察学生对该知识点的深度理解和应用能力。
- 题目内容不能与常见例题完全一样，要体现一定创新性。
- 返回格式必须为以下JSON，不要有任何额外解释：
{{
    "试题内容": "详细的问题文本"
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
        result = {
            "试题内容": data["试题内容"],
            "难度": "较难",
            "科目类别": subject,  # 这里直接用学科名称，您可后续映射
            "科目名称": subject,
            "知识点": knowledge
        }
        return result
    except json.JSONDecodeError as e:
        print(f"    JSON解析失败: {e}\n    原始内容: {content[:200]}")
        return None
    except Exception as e:
        print(f"    生成失败: {e}")
        return None


# ========== 4. 主循环：逐个知识点生成指定数量的题目 ==========
new_questions = []
total_expected = sum(len(klist) * QUESTIONS_PER_KNOWLEDGE for klist in SUBJECT_KNOWLEDGE.values())
print(f"计划生成总题数: {total_expected}")

for subject in TARGET_SUBJECTS:
    knowledge_list = SUBJECT_KNOWLEDGE.get(subject, [])
    if not knowledge_list:
        print(f"⚠ 学科 {subject} 没有预设知识点，跳过。")
        continue
    print(f"\n=== 开始处理学科：{subject} ===")
    for knowledge in knowledge_list:
        print(f"  知识点：{knowledge}，目标 {QUESTIONS_PER_KNOWLEDGE} 道题")
        success_count = 0
        attempt = 0
        max_attempts = QUESTIONS_PER_KNOWLEDGE * 5  # 防止无限循环
        while success_count < QUESTIONS_PER_KNOWLEDGE and attempt < max_attempts:
            attempt += 1
            print(f"      第 {attempt} 次尝试...")
            q = generate_question_for_knowledge(subject, knowledge, attempt)
            if q is None:
                continue
            # 去重：检查试题内容是否已存在
            if q["试题内容"] in existing_contents:
                print(f"          ⚠ 试题内容重复，跳过。")
                continue
            # 通过检查，加入列表
            new_questions.append(q)
            existing_contents.add(q["试题内容"])
            success_count += 1
            print(f"          ✓ 成功生成第 {success_count}/{QUESTIONS_PER_KNOWLEDGE} 道")
            time.sleep(1)  # 避免API限流
        if success_count < QUESTIONS_PER_KNOWLEDGE:
            print(f"      ⚠ 知识点 '{knowledge}' 仅生成 {success_count} 道题（目标{QUESTIONS_PER_KNOWLEDGE}）")
        else:
            print(f"      ✓ 知识点 '{knowledge}' 完成")

# ========== 5. 保存结果 ==========
if new_questions:
    new_df = pd.DataFrame(new_questions)
    new_df = new_df[["试题内容", "难度", "科目类别", "科目名称", "知识点"]]
    if append_mode and os.path.exists(OUTPUT_CSV):
        new_df.to_csv(OUTPUT_CSV, mode='a', header=False, index=False, encoding='utf-8-sig')
        print(
            f"\n已追加 {len(new_questions)} 道新试题到 {OUTPUT_CSV}（原有 {len(existing_contents) - len(new_questions)} 道）")
    else:
        new_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        print(f"\n已创建 {OUTPUT_CSV}，包含 {len(new_questions)} 道试题。")

    # 统计每个知识点实际生成数量
    print("\n各知识点生成数量统计：")
    for subject in TARGET_SUBJECTS:
        for k in SUBJECT_KNOWLEDGE.get(subject, []):
            cnt = sum(1 for q in new_questions if q["知识点"] == k)
            print(f"  {subject} - {k}: {cnt} 道")
else:
    print("未生成任何新试题，请检查API Key或网络设置。")