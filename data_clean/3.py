import re
import pandas as pd
import os
import time
import json
from openai import OpenAI

# ==================== DeepSeek 配置区 ====================
DEEPSEEK_API_KEY = "sk-c7cbc9d5136b4d16a5b3120d873ba01c"   # 请替换为您自己的有效 API Key
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
REQUEST_INTERVAL = 0.5
# =======================================================

def clean_math_text(text: str) -> str:
    """将 LaTeX 数学公式转换为易读的纯文本（仅供人类阅读，AI 不使用）"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'&[a-z]+;', ' ', text)
    text = re.sub(r'[\u200b\u200c\u200d\u2060\ufeff]', '', text)

    replacements = [
        (r'\\ln', ' ln '), (r'\\log', ' log '), (r'\\sin', ' sin '),
        (r'\\cos', ' cos '), (r'\\tan', ' tan '), (r'\\sqrt', ' sqrt '),
        (r'\\int', ' int '), (r'\\sum', ' sum '), (r'\\prod', ' prod '),
        (r'\\lim', ' lim '), (r'\\infty', ' inf '), (r'\\to', ' -> '),
        (r'\\frac', ' frac '), (r'\\cdot', ' * '), (r'\\times', ' * '),
        (r'\\div', ' / '), (r'\\pm', ' ± '), (r'\\mp', ' ∓ '),
        (r'\\alpha', ' alpha '), (r'\\beta', ' beta '), (r'\\gamma', ' gamma '),
        (r'\\delta', ' delta '), (r'\\epsilon', ' epsilon '), (r'\\theta', ' theta '),
        (r'\\lambda', ' lambda '), (r'\\pi', ' pi '), (r'\\sigma', ' sigma '),
        (r'\\omega', ' omega '),
    ]

    def replace_formula(match):
        formula = match.group(1).strip()
        for pattern, repl in replacements:
            formula = re.sub(pattern, repl, formula)
        formula = re.sub(r'frac\s+([^\s]+)\s+([^\s]+)', r'(\1)/(\2)', formula)
        formula = re.sub(r'[{}]', '', formula)
        formula = re.sub(r'\\', ' ', formula)
        formula = re.sub(r'([+\-*/=<>])', r' \1 ', formula)
        formula = re.sub(r'\s+', ' ', formula).strip()
        return f' {formula} '

    text = re.sub(r'\$\$([^\$]+?)\$\$', replace_formula, text, flags=re.DOTALL)
    text = re.sub(r'\$([^\$]+?)\$', replace_formula, text)
    text = re.sub(r'\\\[(.+?)\\\]', replace_formula, text, flags=re.DOTALL)
    text = re.sub(r'\\\((.+?)\\\)', replace_formula, text)

    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s+([，。！？；：”’）】])', r'\1', text)
    text = re.sub(r'([（【“‘])\s+', r'\1', text)
    return text

def get_metadata_with_ai(
    row: pd.Series,
    client: OpenAI,
    model: str,
    text_col,          # 可以是列名或整数索引（第一列传0）
    subject_col: str = "学科类别",
    name_col: str = "科目名称"
) -> dict:
    """
    调用 AI 模型，根据原始试题内容（保留 LaTeX）、学科、科目名称生成：
      - 知识点（一句话，不超过15字）
      - 难度（简单、较易、中等、较难）
    返回字典 {"knowledge": str, "difficulty": str}
    """
    # 获取试题内容：支持列名或整数位置
    if isinstance(text_col, int):
        question_text = row.iloc[text_col]
    else:
        question_text = row.get(text_col, "")
    if not isinstance(question_text, str) or len(question_text.strip()) == 0:
        return {"knowledge": "", "difficulty": ""}

    subject = row.get(subject_col, "")
    subject_name = row.get(name_col, "")

    prompt = f"""你是一位教育领域的专家。请根据以下试题信息，给出该题考察的**知识点**和**难度**。

学科类别：{subject if pd.notna(subject) else '未知'}
科目名称：{subject_name if pd.notna(subject_name) else '未知'}
试题内容：{question_text}

要求：
1. 知识点：一句话，不超过15个字。
2. 难度：仅从以下四个等级中选择一个 —— 简单、较易、中等、较难。

输出格式：请严格按照 JSON 格式输出，例如：
{{"knowledge": "一元二次方程的解法", "difficulty": "中等"}}

只输出 JSON，不要有其他内容。"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=100
        )
        content = response.choices[0].message.content.strip()
        # 清理可能的 markdown 标记
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        result = json.loads(content)
        knowledge = result.get("knowledge", "").strip()
        difficulty = result.get("difficulty", "").strip()
        valid_difficulties = {"简单", "较易", "中等", "较难"}
        if difficulty not in valid_difficulties:
            difficulty = ""
        return {"knowledge": knowledge, "difficulty": difficulty}
    except Exception as e:
        print(f"AI 调用或解析失败: {e}")
        return {"knowledge": "", "difficulty": ""}

def main():
    input_file = "m3ke_dataset.csv"
    input_dir = os.path.dirname(os.path.abspath(input_file))
    if not input_dir:
        input_dir = os.getcwd()
    output_file = os.path.join(input_dir, "cleaned_questions.csv")

    # 读取 CSV
    try:
        df = pd.read_csv(input_file, encoding='utf-8')
        print("CSV 包含表头，第一列名称为：", df.columns[0])
        first_col_name = df.columns[0]   # 保存第一列的列名
    except Exception as e:
        print(f"UTF-8 读取失败，尝试其他编码: {e}")
        try:
            df = pd.read_csv(input_file, encoding='gbk')
            first_col_name = df.columns[0]
        except:
            df = pd.read_csv(input_file, header=None, encoding='utf-8')
            print("无表头模式，第一列索引为 0")
            first_col_name = 0   # 用整数索引表示第一列

    # 删除答案列（如果存在）
    answer_cols = ['答案']
    cols_to_drop = [col for col in answer_cols if col in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
        print(f"已删除列：{cols_to_drop}")

    # 生成清洗版本（仅供展示）
    print("正在生成清洗版本（仅供展示）...")
    df['清洗数据结果'] = df.iloc[:, 0].apply(clean_math_text)

    # ========== 关键修复：确保知识点和难度列为字符串类型 ==========
    if '知识点' not in df.columns:
        df['知识点'] = ""
    else:
        df['知识点'] = df['知识点'].fillna('').astype(str)

    if '难度' not in df.columns:
        df['难度'] = ""
    else:
        df['难度'] = df['难度'].fillna('').astype(str)
    # ===========================================================

    # 初始化 DeepSeek 客户端
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

    total_rows = len(df)
    print(f"共 {total_rows} 条试题，开始调用 AI（使用原始试题内容）生成难度并补全知识点...")

    for idx in range(total_rows):
        row = df.loc[idx]
        original_knowledge = row['知识点']   # 此时已是字符串
        # 调用 AI，传入原始第一列的标识（列名或索引）
        result = get_metadata_with_ai(row, client, DEEPSEEK_MODEL, text_col=first_col_name)

        # 覆盖难度列（始终使用 AI 生成的难度）
        df.loc[idx, '难度'] = result['difficulty']

        # 仅当原知识点为空时，才填入 AI 生成的知识点
        if pd.isna(original_knowledge) or str(original_knowledge).strip() == "":
            df.loc[idx, '知识点'] = result['knowledge']

        if (idx + 1) % 10 == 0 or (idx + 1) == total_rows:
            print(f"进度：{idx+1}/{total_rows} 完成，难度：{result['difficulty']}，知识点：{result['knowledge']}")

        time.sleep(REQUEST_INTERVAL)

        if (idx + 1) % 20 == 0:
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"已保存中间结果（{idx+1}/{total_rows}）")

    # 最终保存
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"全部处理完成！结果已保存至：{output_file}")
    print(f"输出列包含：原始试题内容（原第一列）、清洗数据结果（仅供展示）、知识点、难度（AI 重设）")

if __name__ == "__main__":
    main()