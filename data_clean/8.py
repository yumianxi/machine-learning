import os
import re
import pandas as pd
import jieba

# ========== 配置 ==========
OLD_DATA_FILE = "filtered_questions.csv"
NEW_DATA_FILES = ["新数据（1）.csv", "新数据.csv"]
OUTPUT_FILE = "merged_questions.csv"          # 输出文件名

COLUMN_CONFIG = {
    'text': '试题内容',
    'subject': '学科',
    'knowledge': '知识点',
    'difficulty': '难度'
}

NEW_DATA_COLUMN_MAP = {
    '试题内容': '试题内容',
    '难度': '难度',
    '科目类别': '学科',
    '知识点': '知识点'
}

def load_and_merge_raw():
    """加载原始数据，合并后只保留需要的四列"""
    dfs = []
    if not os.path.exists(OLD_DATA_FILE):
        raise FileNotFoundError(f"文件不存在: {OLD_DATA_FILE}")
    try:
        df_old = pd.read_csv(OLD_DATA_FILE, encoding='gbk')
    except:
        df_old = pd.read_csv(OLD_DATA_FILE, encoding='utf-8')
    print(f"已加载 {OLD_DATA_FILE}，样本数: {len(df_old)}")
    required_old = list(COLUMN_CONFIG.values())
    for col in required_old:
        if col not in df_old.columns:
            raise ValueError(f"原始数据缺少列: {col}")
    # 只保留四列
    df_old = df_old[required_old]
    dfs.append(df_old)

    for new_file in NEW_DATA_FILES:
        if not os.path.exists(new_file):
            print(f"警告: {new_file} 不存在，跳过。")
            continue
        try:
            df_new = pd.read_csv(new_file, encoding='utf-8-sig')
        except:
            df_new = pd.read_csv(new_file, encoding='utf-8')
        print(f"已加载 {new_file}，样本数: {len(df_new)}")
        needed_new_cols = list(NEW_DATA_COLUMN_MAP.keys())
        for col in needed_new_cols:
            if col not in df_new.columns:
                raise ValueError(f"文件 {new_file} 缺少列: {col}")
        # 重命名并只保留四列
        df_new_renamed = df_new[list(NEW_DATA_COLUMN_MAP.keys())].rename(columns=NEW_DATA_COLUMN_MAP)
        df_new_renamed = df_new_renamed[required_old]
        dfs.append(df_new_renamed)

    df = pd.concat(dfs, ignore_index=True)
    print(f"合并后总样本数: {len(df)}")
    # 处理缺失值
    df = df.dropna(subset=[COLUMN_CONFIG['text']]).reset_index(drop=True)
    df[COLUMN_CONFIG['subject']] = df[COLUMN_CONFIG['subject']].fillna('未知')
    df[COLUMN_CONFIG['knowledge']] = df[COLUMN_CONFIG['knowledge']].fillna('未知')
    df[COLUMN_CONFIG['difficulty']] = df[COLUMN_CONFIG['difficulty']].fillna('中等')
    return df

def main():
    print("开始合并数据...")
    df = load_and_merge_raw()
    # 直接保存，无需任何额外特征列
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"已保存合并后的数据到 {OUTPUT_FILE}，总行数: {len(df)}")
    print("包含的列：", list(df.columns))

if __name__ == "__main__":
    main()