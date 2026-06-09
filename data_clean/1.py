import json
import pandas as pd
from pathlib import Path

# ==================== 获取当前脚本所在目录 ====================
script_dir = Path(__file__).parent  # 1.py 所在的文件夹

# ==================== 配置路径（基于 M3KE-main 文件夹） ====================
m3ke_dir = script_dir / "M3KE-main"           # M3KE-main 文件夹
MAPPING_FILE = m3ke_dir / "subject_cluster.mapping.json"
TEST_DIR = m3ke_dir / "test"
OUTPUT_CSV = script_dir / "m3ke_metadata.csv"  # 输出到脚本目录

# ==================== 1. 加载学科大类映射 ====================
with open(MAPPING_FILE, 'r', encoding='utf-8') as f:
    cluster_mapping = json.load(f)

# 构建反向映射：完整任务名 -> 学科大类
task_to_cluster = {}
for cluster, tasks in cluster_mapping.items():
    for task in tasks:
        task_to_cluster[task] = cluster

# ==================== 2. 定义教育阶段到难度等级的映射 ====================
level_to_difficulty = {
    'Primary school': 1,
    'Junior high school': 2,
    'High school': 3,
    'College': 4,
    'Other': 4,  # 其他（竞赛/大学水平）
}

# ==================== 3. 遍历 test 目录下所有 .jsonl 文件 ====================
results = []

# 检查 test 目录是否存在
if not TEST_DIR.exists():
    print(f"错误：目录 {TEST_DIR} 不存在，请检查路径。")
    exit(1)

jsonl_files = list(TEST_DIR.glob("*.jsonl"))
print(f"找到 {len(jsonl_files)} 个 .jsonl 文件")

for jsonl_file in jsonl_files:
    stem = jsonl_file.stem  # 文件名（不含扩展名）

    # 解析文件名中的学科名称、所属大类、教育阶段
    # 格式：学科名称-大类-教育阶段
    # 注意：学科名称内部可能包含 '-'，所以从右侧切分两次
    parts = stem.rsplit('-', 2)  # 从右往左切2次，得到 [学科名, 大类, 阶段]
    if len(parts) != 3:
        print(f"警告：文件名格式异常，跳过：{jsonl_file.name}")
        continue

    subject_name = parts[0]  # 具体学科
    cluster_name = parts[1]  # 大类（Natural Sciences 等）
    education_level = parts[2]  # 教育阶段

    # 获取规范化的学科大类（优先使用映射表中的，否则使用文件名中的）
    full_task_name = stem
    if full_task_name in task_to_cluster:
        subject_cluster = task_to_cluster[full_task_name]
    else:
        subject_cluster = cluster_name  # 降级使用文件名中的大类

    # 难度等级
    difficulty = level_to_difficulty.get(education_level, 4)

    # 统计该文件中的试题数量
    try:
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            num_questions = sum(1 for _ in f)
    except Exception as e:
        print(f"读取文件失败：{jsonl_file.name}，错误：{e}")
        num_questions = -1

    results.append({
        'file_name': jsonl_file.name,
        'task_name': full_task_name,
        'subject_cluster': subject_cluster,
        'subject_name': subject_name,
        'education_level': education_level,
        'difficulty': difficulty,
        'num_questions': num_questions
    })

# ==================== 4. 输出结果 ====================
df = pd.DataFrame(results)
print("\n前10条记录：")
print(df.head(10))

df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
print(f"\n元数据已保存至：{OUTPUT_CSV}")

# ==================== 5. 简单统计分析 ====================
print("\n===== 学科大类分布 =====")
print(df['subject_cluster'].value_counts())

print("\n===== 难度等级分布 =====")
print(df['difficulty'].value_counts().sort_index())

print("\n===== 各学科试题数量统计（前10）=====")
print(df[['subject_name', 'num_questions']].sort_values('num_questions', ascending=False).head(10))