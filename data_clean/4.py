import pandas as pd
from zhipuai import ZhipuAI
import json
import os
import re
import time

# ========== 1. 配置参数 ==========
TARGET_SUBJECTS = ["语文", "数学", "英语", "物理", "化学", "生物", "历史", "地理", "政治"]
# 各学科的知识点列表（简单/较易题也可沿用这些知识点，或根据需要调整）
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

# 目标难度及需要生成的总题数（可根据实际需要修改）
TARGET_DIFFICULTIES = {
    "较易": 200,   # 需要生成200道较易题
    "简单": 200    # 需要生成200道简单题
}

# API 配置
API_KEY = "e06526b52df344c28e2be3c1b6fd456d.XWpoXf4jIGbieNkW"
MODEL_NAME = "glm-4-flash"
OUTPUT_CSV = "新数据.csv"   # 输出文件（追加模式）

# 每个知识点最多尝试生成的次数（防止无限循环）
MAX_ATTEMPTS_PER_KNOWLEDGE = 50

# ========== 2. 加载已有数据（去重）==========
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


# ========== 3. 生成函数（支持动态难度）==========
def generate_question(subject: str, knowledge: str, difficulty: str, attempt: int) -> dict:
    """
    生成指定学科、知识点和难度的一道试题。
    """
    client = ZhipuAI(api_key=API_KEY)
    prompt = f"""
你是一名资深的“{subject}”学科专家。请设计一道难度为“{difficulty}”的试题。
【固定知识点】必须严格围绕“{knowledge}”这个知识点出题。
【要求】
- 试题难度要准确符合“{difficulty}”水平（{difficulty}：基础概念直接应用，无复杂推理）。
- 题目内容清晰简洁，适合学生练习。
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
            "难度": difficulty,
            "科目类别": subject,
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


# ========== 4. 按难度、学科、知识点分配生成任务 ==========
def generate_by_difficulty(difficulty: str, target_total: int):
    print(f"\n{'='*40}")
    print(f"开始生成难度为【{difficulty}】的试题，目标总数：{target_total} 道")
    print(f"{'='*40}")

    # 计算每个学科应该生成多少道题（按学科数量平均分配，忽略知识点差异）
    subjects = TARGET_SUBJECTS
    per_subject = target_total // len(subjects)
    remainder = target_total % len(subjects)

    subject_targets = {}
    for i, subj in enumerate(subjects):
        subject_targets[subj] = per_subject + (1 if i < remainder else 0)
        print(f"学科 {subj} 目标：{subject_targets[subj]} 道")

    new_questions = []

    for subject in subjects:
        knowledge_list = SUBJECT_KNOWLEDGE.get(subject, [])
        if not knowledge_list:
            print(f"⚠ 学科 {subject} 没有预设知识点，跳过。")
            continue
        target_subject = subject_targets[subject]
        if target_subject == 0:
            continue

        # 平均分配到该学科的知识点列表
        per_knowledge = target_subject // len(knowledge_list)
        rem = target_subject % len(knowledge_list)

        print(f"\n--- 学科：{subject} (目标 {target_subject} 道) ---")
        for idx, knowledge in enumerate(knowledge_list):
            target_know = per_knowledge + (1 if idx < rem else 0)
            if target_know == 0:
                continue
            print(f"  知识点：{knowledge}，目标 {target_know} 道")

            success_count = 0
            attempt = 0
            while success_count < target_know and attempt < MAX_ATTEMPTS_PER_KNOWLEDGE:
                attempt += 1
                q = generate_question(subject, knowledge, difficulty, attempt)
                if q is None:
                    continue
                # 去重
                if q["试题内容"] in existing_contents:
                    print(f"          ⚠ 试题内容重复，跳过。")
                    continue
                new_questions.append(q)
                existing_contents.add(q["试题内容"])
                success_count += 1
                print(f"          ✓ 成功生成第 {success_count}/{target_know} 道 ({difficulty})")
                time.sleep(1)  # 避免API限流
            if success_count < target_know:
                print(f"      ⚠ 知识点 '{knowledge}' 仅生成 {success_count} 道（目标 {target_know}）")

    return new_questions


# ========== 5. 主流程 ==========
all_new_questions = []
for difficulty, target in TARGET_DIFFICULTIES.items():
    if target <= 0:
        continue
    questions = generate_by_difficulty(difficulty, target)
    all_new_questions.extend(questions)

# 保存结果
if all_new_questions:
    new_df = pd.DataFrame(all_new_questions)
    new_df = new_df[["试题内容", "难度", "科目类别", "科目名称", "知识点"]]
    if append_mode and os.path.exists(OUTPUT_CSV):
        new_df.to_csv(OUTPUT_CSV, mode='a', header=False, index=False, encoding='utf-8-sig')
        print(f"\n已追加 {len(all_new_questions)} 道新试题到 {OUTPUT_CSV}（原有 {len(existing_contents) - len(all_new_questions)} 道）")
    else:
        new_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        print(f"\n已创建 {OUTPUT_CSV}，包含 {len(all_new_questions)} 道试题。")

    # 统计各难度实际生成数量
    print("\n各难度生成数量统计：")
    for diff in TARGET_DIFFICULTIES.keys():
        cnt = sum(1 for q in all_new_questions if q["难度"] == diff)
        print(f"  {diff}: {cnt} 道")
else:
    print("未生成任何新试题，请检查API Key或网络设置。")