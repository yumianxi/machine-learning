import pandas as pd

# 读取原始 CSV
df = pd.read_csv('m3ke_metadata.csv', encoding='utf-8-sig')

# 1. 学科类别中文化
cluster_map = {
    'Arts & Humanities': '人文艺术',
    'Social Sciences': '社会科学',
    'Natural Sciences': '自然科学',
    'Others': '其他'
}
df['subject_cluster'] = df['subject_cluster'].map(cluster_map)

# 2. 难度等级中文化
difficulty_map = {
    1: '简单',
    2: '较易',
    3: '中等',
    4: '较难'
}
df['difficulty'] = df['difficulty'].map(difficulty_map)

# 3. 学科名称中文化（使用上面提供的映射字典）
subject_name_map = {
    'Advanced Mathematics': '高等数学',
    'Ancient Chinese Language': '古代汉语',
    'Animal Physiology': '动物生理学',
    'Anthropotomy': '人体解剖学',
    'Basic Principle of Marxism': '马克思主义基本原理',
    'Biochemistry': '生物化学',
    'Biochemistry and Pathology': '生物化学与病理学',
    'Biology': '生物学',
    'Chemistry': '化学',
    'Chinese': '语文',
    'Chinese Civil Service Examination': '中国公务员考试',
    'Chinese Constitutional Law': '中国宪法',
    'Chinese Medicine': '中医学',
    'Civil Law': '民法',
    'Computer Fundamentals': '计算机基础',
    'Computer Networks': '计算机网络',
    'Computer Programming Language': '计算机编程语言',
    'Criminal Jurisprudence': '刑法学',
    'Current Affairs and Politics': '时事政治',
    'Data Structures': '数据结构',
    'Developmental and Educational Psychology': '发展与教育心理学',
    'Economics': '经济学',
    'Educational Research Methods': '教育研究方法',
    'Experimental Psychology': '实验心理学',
    'Film': '电影学',
    'Fine Arts': '美术',
    'Geography': '地理',
    'History': '历史',
    'History Foundation': '历史基础',
    'History of Chinese Education': '中国教育史',
    'History of Foreign Education': '外国教育史',
    'History of the Chinese Legal System': '中国法制史',
    'Humanistic Medicine': '人文医学',
    'Immunology': '免疫学',
    'Internal Medicine': '内科学',
    'Introduction to Mao Tsetung Thoughts': '毛泽东思想概论',
    'Introduction to Psychology': '心理学导论',
    'Jurisprudence': '法理学',
    'Linear Algebra': '线性代数',
    'Management': '管理学',
    'Math': '数学',
    'Modern History': '近代史',
    'Modern World History': '世界近代史',
    'Moral Cultivation': '思想道德修养',
    'Music': '音乐',
    'Novels': '小说学',
    'Operating Systems': '操作系统',
    'Outline of Chinese Modern History': '中国近现代史纲要',
    'Pharmacology': '药理学',
    'Physics': '物理',
    'Physiology': '生理学',
    'Politics': '政治',
    'Principles of Computer Composition': '计算机组成原理',
    'Principles of Pedagogy': '教育学原理',
    'Probability Theory': '概率论',
    'Psychology of Teaching': '教学心理学',
    'Religion': '宗教学',
    'Sociology': '社会学',
    'Stomatology': '口腔医学',
    'Surgical Sciences': '外科学',
}
# 注意：部分学科名可能有拼写错误（如 High schoo），建议先修正，或者直接保留原文
df['subject_name'] = df['subject_name'].map(subject_name_map).fillna(df['subject_name'])

# 保存中文版 CSV
df.to_csv('m3ke_metadata_chinese.csv', index=False, encoding='utf-8-sig')
print("中文版元数据已保存为 m3ke_metadata_chinese.csv")