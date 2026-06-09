import pandas as pd
import os

#映射科目，将前两个文件夹中的科目提取出来，用来使知识点增多


DATA_FILES = ["generated_questions.csv", "cleaned_questions.csv"]
COLUMN_SUBJECT_NAME = "科目名称"

# 具体科目 -> 学科大类映射
subject_mapping = {
    "高等数学": "数学",
    "古代汉语": "语文",
    "动物生理学": "生物",
    "人体解剖学": "生物",
    "马克思主义基本原理": "政治",
    "生物化学与病理学": "生物",
    "生物化学": "生物",
    "生物学": "生物",
    "化学": "化学",
    "中国公务员考试": None,
    "中国宪法": "政治",
    "中医学": None,
    "语文": "语文",
    "民法": "政治",
    "计算机基础": "信息技术",
    "计算机网络": "信息技术",
    "计算机编程语言": "信息技术",
    "刑法学": "政治",
    "时事政治": "政治",
    "Dance": "体育",
    "数据结构": "信息技术",
    "发展与教育心理学": "心理学",
    "实验心理学": "心理学",
    "电影学": "艺术",
    "美术": "美术",
    "地理": "地理",
    "历史基础": "历史",
    "中国教育史": "历史",
    "外国教育史": "历史",
    "中国法制史": "政治",
    "历史": "历史",
    "人文医学": None,
    "免疫学": "生物",
    "内科学": "生物",
    "毛泽东思想概论": "政治",
    "心理学导论": "心理学",
    "法理学": "政治",
    "线性代数": "数学",
    "管理学": None,
    "数学": "数学",
    "近代史": "历史",
    "世界近代史": "历史",
    "思想道德修养": "政治",
    "音乐": "音乐",
    "小说学": "语文",
    "操作系统": "信息技术",
    "中国近现代史纲要": "历史",
    "药理学": "生物",
    "物理": "物理",
    "生理学": "生物",
    "政治": "政治",
    "计算机组成原理": "信息技术",
    "教育学原理": "教育学",
    "概率论": "数学",
    "教学心理学": "心理学",
    "宗教学": None,
    "社会学": None,
    "口腔医学": "生物",
    "外科学": "生物",
    # 补充常见但未列出的科目（根据实际数据添加）
    "英语": "英语",
    "体育": "体育",
    "音乐": "音乐",
    "美术": "美术",
}

# 目标学科集合（学生考试主科）
target_subjects = {
    "语文", "数学", "英语", "物理", "化学", "生物",
    "历史", "地理", "政治"
}

# 需要保留的列（新文件只包含这四列）
OUTPUT_COLUMNS = ["试题内容", "难度", "知识点", "学科"]

def load_and_merge(files):
    dfs = []
    for f in files:
        if not os.path.exists(f):
            print(f"警告: 文件不存在 - {f}")
            continue
        try:
            df = pd.read_csv(f, encoding='gbk')
        except:
            df = pd.read_csv(f, encoding='utf-8')
        dfs.append(df)
        print(f"已加载 {f}, 样本数: {len(df)}")
    if not dfs:
        raise FileNotFoundError("未找到任何数据文件")
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"合并后总样本数: {len(df_all)}")
    return df_all

def filter_by_subject(df):
    # 检查列是否存在
    if COLUMN_SUBJECT_NAME not in df.columns:
        print(f"错误: CSV文件中没有 '{COLUMN_SUBJECT_NAME}' 列")
        print("可用的列:", df.columns.tolist())
        return pd.DataFrame()

    # 映射学科名称到学科大类
    df['学科'] = df[COLUMN_SUBJECT_NAME].map(subject_mapping)
    # 筛选出大类在目标集合中的行
    filtered = df[df['学科'].isin(target_subjects)].copy()
    print(f"筛选后保留样本数: {len(filtered)}")
    if len(filtered) > 0:
        print("保留的学科大类分布:")
        print(filtered['学科'].value_counts())
    else:
        print("没有匹配到任何数据，请检查 subject_mapping 字典是否覆盖了所有科目名称。")
        print("CSV中的唯一科目名称示例（前20）:")
        unique_subjects = df[COLUMN_SUBJECT_NAME].dropna().unique()
        print(unique_subjects[:20])
    return filtered

def main():
    df = load_and_merge(DATA_FILES)
    df_filtered = filter_by_subject(df)
    if len(df_filtered) > 0:
        # 只保留指定的四列
        df_out = df_filtered[OUTPUT_COLUMNS].copy()
        output_file = "filtered_questions.csv"
        df_out.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"已保存过滤后的题目到 {output_file}，共 {len(df_out)} 行，列：{list(df_out.columns)}")
    else:
        print("未生成任何数据，请检查映射和目标学科集合。")

if __name__ == "__main__":
    main()