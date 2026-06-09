import os
import re
import random
import numpy as np
import pandas as pd
import jieba
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, mean_squared_error
)
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
import xgboost as xgb
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# ========== 配置 ==========
DATA_FILE = "merged_questions.csv"
MODEL_DIR = "models"

COLUMN_CONFIG = {
    'text': '试题内容',
    'subject': '学科',
    'knowledge': '知识点',
    'difficulty': '难度'
}

MIN_KNOWLEDGE_SAMPLES = 10
CHINESE_STOP_WORDS = set([
    '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
    '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
    '自己', '这', '那', '个', '些', '能', '对', '吗', '吧', '啊', '哦', '哈', '呢',
    '又', '把', '被', '让', '给', '以', '为', '于', '与', '或', '而', '但', '却',
    '只', '每', '各', '某', '任何', '所有', '一些', '一点', '那么', '这样', '那样'
])

# ========== 数据增强 ==========
SYNONYM_DICT = {
    '物体': ['对象', '物块', '物件'],
    '运动': ['移动', '运动过程', '运动状态'],
    '力': ['作用力', '外力', '力作用'],
    '质量': ['重量', '物质量', '质量值'],
    '加速度': ['加速率', '加度', '加速度值'],
    '速度': ['速率', '快慢', '速度值'],
    '时间': ['时刻', '时间段', '时长'],
    '距离': ['路程', '间距', '位移'],
    '光滑': ['无摩擦', '平滑', '无阻力'],
    '粗糙': ['有摩擦', '不光滑', '粗糙表面'],
    '恒力': ['恒定力', '不变力', '恒定的力'],
    '静止': ['不动', '初始静止', '静止状态'],
    '开始': ['起始', '起初', '开始时'],
    '英语': ['英文', '英语学科', '英语题目'],
    '物理': ['物理学科', '物理题', '物理知识'],
    '历史': ['历史学科', '历史题', '历史知识'],
    '语文': ['语文学科', '语文题', '语文知识'],
    '数学': ['数学学科', '数学题', '数学知识'],
}


def simple_augment(text, aug_prob=0.3):
    words = jieba.lcut(text)
    new_words = []
    for w in words:
        if w in SYNONYM_DICT and random.random() < aug_prob:
            new_words.append(random.choice(SYNONYM_DICT[w]))
        else:
            new_words.append(w)
    return ''.join(new_words)


def augment_dataframe(df, target_col='学科', augment_ratio=0.5):
    subject_counts = df[target_col].value_counts()
    median_count = subject_counts.median()
    augmented_rows = []
    for subj, count in subject_counts.items():
        if count < median_count:
            need = int((median_count - count) * augment_ratio)
            subj_df = df[df[target_col] == subj]
            for _ in range(need):
                sample = subj_df.sample(1).iloc[0].copy()
                sample['试题内容'] = simple_augment(sample['试题内容'])
                augmented_rows.append(sample)
    if augmented_rows:
        df_aug = pd.DataFrame(augmented_rows)
        df = pd.concat([df, df_aug], ignore_index=True)
        print(f"数据增强：新增 {len(augmented_rows)} 条样本")
    return df


# ========== 文本清洗 ==========
def clean_text(text):
    if not isinstance(text, str):
        text = str(text)

    def replace_formula(match):
        inner = match.group(1)
        if re.match(r'^[a-zA-Z_α-ωΑ-Ωμ][a-zA-Z0-9_α-ωΑ-Ωμ]*$', inner):
            return f' VAR_{inner} '
        else:
            return ' MATHBLOCK '

    text = re.sub(r'\$\$([^\$]+)\$\$', replace_formula, text)
    text = re.sub(r'\$([^\$]+)\$', replace_formula, text)
    text = re.sub(r'([a-zA-Z]+)', r' ENGL_\1 ', text)
    text = re.sub(r'\d+', ' NUM ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def chinese_tokenizer(text):
    if not isinstance(text, str):
        text = str(text)
    english_tokens = re.findall(r'ENGL_[a-zA-Z]+', text)
    for i, tok in enumerate(english_tokens):
        text = text.replace(tok, f'__EN_{i}__')
    words = jieba.cut(text.strip())
    token_list = []
    for w in words:
        if w.startswith('__EN_'):
            idx = int(w.split('_')[2])
            token_list.append(english_tokens[idx])
        elif len(w) > 1 and not w.isspace() and w not in CHINESE_STOP_WORDS:
            if not re.match(r'^[0-9]+$', w) and not re.match(r'^[^\u4e00-\u9fa5a-zA-Z]+$', w):
                token_list.append(w)
    return ' '.join(token_list)


def extract_numeric_features(text):
    features = {}
    text = str(text)
    features['char_len'] = len(text)
    features['word_len'] = len(text.split())
    features['num_formulas'] = len(re.findall(r'\$[^\$]+\$', text)) + len(re.findall(r'\$\$[^\$]+\$\$', text))
    features['num_mathblocks'] = len(re.findall(r'MATHBLOCK', text))
    features['num_numbers'] = len(re.findall(r'\d+', text))
    chinese_chars = len(re.findall(r'[\u4e00-\u9fa5]', text))
    features['chinese_ratio'] = chinese_chars / max(1, len(text))
    features['has_english'] = int(bool(re.search(r'ENGL_', text)))
    features['num_english_tokens'] = len(re.findall(r'ENGL_[a-zA-Z]+', text))
    features['num_variables'] = len(re.findall(r'VAR_[a-zA-Z_α-ωΑ-Ωμ]+', text))
    return features


# ========== 数据加载 ==========
def load_and_merge_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"数据文件不存在: {DATA_FILE}")
    try:
        df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')
    except:
        df = pd.read_csv(DATA_FILE, encoding='utf-8')
    print(f"已加载数据 {DATA_FILE}，样本数: {len(df)}")
    required_cols = [COLUMN_CONFIG['text'], COLUMN_CONFIG['subject'], COLUMN_CONFIG['knowledge'],
                     COLUMN_CONFIG['difficulty']]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"数据缺少列: {col}")
    df = df.dropna(subset=[COLUMN_CONFIG['text']]).reset_index(drop=True)
    df[COLUMN_CONFIG['subject']] = df[COLUMN_CONFIG['subject']].fillna('未知')
    df[COLUMN_CONFIG['knowledge']] = df[COLUMN_CONFIG['knowledge']].fillna('未知')
    df[COLUMN_CONFIG['difficulty']] = df[COLUMN_CONFIG['difficulty']].fillna('中等')
    df['cleaned_text'] = df[COLUMN_CONFIG['text']].apply(clean_text)
    df['processed_text'] = df['cleaned_text'].apply(chinese_tokenizer)
    numeric_feats = df[COLUMN_CONFIG['text']].apply(extract_numeric_features)
    numeric_df = pd.DataFrame(numeric_feats.tolist())
    df = pd.concat([df, numeric_df], axis=1)
    return df


def filter_by_knowledge_frequency(df, min_samples):
    knowledge_counts = df[COLUMN_CONFIG['knowledge']].value_counts()
    keep_knowledge = knowledge_counts[knowledge_counts >= min_samples].index
    filtered_df = df[df[COLUMN_CONFIG['knowledge']].isin(keep_knowledge)].copy()
    print(f"知识点过滤: 原始样本 {len(df)}，保留样本 {len(filtered_df)}")
    print(f"保留的知识点类别数: {filtered_df[COLUMN_CONFIG['knowledge']].nunique()}")
    return filtered_df


def encode_labels(df):
    le_subject = LabelEncoder()
    le_knowledge = LabelEncoder()
    le_difficulty = LabelEncoder()
    df['subject_encoded'] = le_subject.fit_transform(df[COLUMN_CONFIG['subject']])
    df['knowledge_encoded'] = le_knowledge.fit_transform(df[COLUMN_CONFIG['knowledge']])
    df['difficulty_encoded'] = le_difficulty.fit_transform(df[COLUMN_CONFIG['difficulty']])
    encoders = {'subject': le_subject, 'knowledge': le_knowledge, 'difficulty': le_difficulty}
    return df, encoders


def build_features(df, vectorizer=None, fit_vectorizer=True, numeric_cols=None):
    if fit_vectorizer:
        vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 3),
                                     stop_words=list(CHINESE_STOP_WORDS),
                                     sublinear_tf=True)
        X_text = vectorizer.fit_transform(df['processed_text'])
    else:
        X_text = vectorizer.transform(df['processed_text'])
    subject_ohe = pd.get_dummies(df['subject_encoded'], prefix='subj')
    X = hstack([X_text, csr_matrix(subject_ohe.values)])
    if numeric_cols:
        X = hstack([X, csr_matrix(df[numeric_cols].values)])
    return X, X_text, vectorizer


def build_features_no_subject(df, vectorizer, numeric_cols=None):
    X_text = vectorizer.transform(df['processed_text'])
    X = X_text
    if numeric_cols:
        X = hstack([X, csr_matrix(df[numeric_cols].values)])
    return X


# ========== 辅助函数：训练某个模型类型的知识点分类器（所有学科统一模型） ==========
def train_knowledge_models_for_model_type(model_type, train_df, vectorizer, numeric_feature_cols, all_subjects):
    """
    对于给定的模型类型（如 'LR'），为每个学科训练一个该类型的模型，
    返回 (knowledge_clfs, knowledge_encoders) 字典。
    """
    knowledge_clfs = {}
    knowledge_encoders = {}

    for subj in all_subjects:
        train_subj = train_df[train_df[COLUMN_CONFIG['subject']] == subj]
        if len(train_subj) < 5 or train_subj['knowledge_encoded'].nunique() < 2:
            print(f"  学科 {subj}: 样本不足或知识点类别过少，跳过")
            continue

        X_train_subj = build_features_no_subject(train_subj, vectorizer, numeric_cols=numeric_feature_cols)
        le_know = LabelEncoder()
        y_train_subj = le_know.fit_transform(train_subj[COLUMN_CONFIG['knowledge']])
        n_classes = len(le_know.classes_)

        # 根据模型类型创建分类器
        if model_type == 'LogisticRegression':
            clf = LogisticRegression(max_iter=5000, C=1.0, class_weight='balanced', random_state=42)
        elif model_type == 'LinearSVC':
            clf = LinearSVC(C=1.0, class_weight='balanced', random_state=42, max_iter=5000)
        elif model_type == 'LightGBM':
            clf = lgb.LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                                     objective='multiclass', class_weight='balanced',
                                     random_state=42, n_jobs=-1, verbose=-1,
                                     num_class=n_classes)
        elif model_type == 'XGBoost':
            clf = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                                    objective='multi:softmax', use_label_encoder=False,
                                    eval_metric='mlogloss', random_state=42, n_jobs=-1,
                                    num_class=n_classes)
        elif model_type == 'RandomForest':
            clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42,
                                         n_jobs=-1, class_weight='balanced')
        else:
            raise ValueError(f"未知模型类型: {model_type}")

        clf.fit(X_train_subj, y_train_subj)
        knowledge_clfs[subj] = clf
        knowledge_encoders[subj] = le_know
        # print(f"    学科 {subj}: 训练完成，知识点类别数={n_classes}")
    return knowledge_clfs, knowledge_encoders


def evaluate_knowledge_models(knowledge_clfs, knowledge_encoders, test_df, X_text_test, calibrated_svc, encoders,
                              vectorizer, numeric_feature_cols):
    """评估知识点分类的整体性能，返回 accuracy, precision, recall, f1, rmse"""
    y_pred_know = []
    y_true_know = test_df[COLUMN_CONFIG['knowledge']].tolist()
    for idx in range(len(test_df)):
        X_text_single = X_text_test[idx:idx + 1]
        pred_subj_encoded = calibrated_svc.predict(X_text_single)[0]
        pred_subj = encoders['subject'].inverse_transform([pred_subj_encoded])[0]

        if pred_subj in knowledge_clfs:
            X_single = build_features_no_subject(test_df.iloc[idx:idx + 1], vectorizer,
                                                 numeric_cols=numeric_feature_cols)
            pred_know_encoded = knowledge_clfs[pred_subj].predict(X_single)[0]
            pred_know = knowledge_encoders[pred_subj].inverse_transform([pred_know_encoded])[0]
        else:
            pred_know = '未知'
        y_pred_know.append(pred_know)

    acc = accuracy_score(y_true_know, y_pred_know)
    precision = precision_score(y_true_know, y_pred_know, average='weighted', zero_division=0)
    recall = recall_score(y_true_know, y_pred_know, average='weighted', zero_division=0)
    f1 = f1_score(y_true_know, y_pred_know, average='weighted', zero_division=0)
    # 计算 RMSE (使用标签编码后的数值)
    try:
        y_true_encoded = encoders['knowledge'].transform(y_true_know)
        y_pred_encoded = []
        for k in y_pred_know:
            if k in encoders['knowledge'].classes_:
                y_pred_encoded.append(encoders['knowledge'].transform([k])[0])
            else:
                y_pred_encoded.append(np.nan)
        y_pred_encoded = np.array(y_pred_encoded)
        mask = ~np.isnan(y_pred_encoded)
        rmse = np.sqrt(mean_squared_error(y_true_encoded[mask], y_pred_encoded[mask])) if mask.sum() > 0 else float('nan')
    except:
        rmse = float('nan')
    return acc, precision, recall, f1, rmse


# ========== 训练主函数 ==========
def train():
    print("加载并合并数据...")
    df = load_and_merge_data()
    df = augment_dataframe(df, target_col=COLUMN_CONFIG['subject'], augment_ratio=0.3)
    df = filter_by_knowledge_frequency(df, MIN_KNOWLEDGE_SAMPLES)
    df, encoders = encode_labels(df)

    print(f"学科类别数: {df['subject_encoded'].nunique()}")
    print(f"知识点类别数（过滤后）: {df['knowledge_encoded'].nunique()}")
    print(f"难度类别数: {df['difficulty_encoded'].nunique()}")
    print("\n难度分布:")
    print(df[COLUMN_CONFIG['difficulty']].value_counts())

    numeric_feature_cols = ['char_len', 'word_len', 'num_formulas', 'num_mathblocks',
                            'num_numbers', 'chinese_ratio', 'has_english',
                            'num_english_tokens', 'num_variables']
    y_stratify = df['difficulty_encoded']
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42, stratify=y_stratify)
    print(f"训练集: {len(train_df)}，测试集: {len(test_df)}\n")

    X_train, X_text_train, vectorizer = build_features(train_df, fit_vectorizer=True,
                                                       numeric_cols=numeric_feature_cols)
    X_test, X_text_test, _ = build_features(test_df, vectorizer=vectorizer, fit_vectorizer=False,
                                            numeric_cols=numeric_feature_cols)

    # ==========================
    # 1. 学科分类模型
    # ==========================
    print("=" * 60)
    print("【1】学科分类模型 - 逻辑回归 vs LinearSVC（校准后）")
    print("=" * 60)
    y_true_subj = test_df['subject_encoded']
    subj_results = {}

    print("--- 逻辑回归（校准）---")
    clf_subject_lr = LogisticRegression(max_iter=5000, C=1.0, class_weight='balanced', random_state=42)
    calibrated_lr = CalibratedClassifierCV(clf_subject_lr, method='sigmoid', cv=5)
    calibrated_lr.fit(X_text_train, train_df['subject_encoded'])
    y_pred_subj_lr = calibrated_lr.predict(X_text_test)
    subj_acc_lr = accuracy_score(y_true_subj, y_pred_subj_lr)
    subj_precision_lr = precision_score(y_true_subj, y_pred_subj_lr, average='weighted', zero_division=0)
    subj_recall_lr = recall_score(y_true_subj, y_pred_subj_lr, average='weighted', zero_division=0)
    subj_f1_lr = f1_score(y_true_subj, y_pred_subj_lr, average='weighted', zero_division=0)
    subj_rmse_lr = np.sqrt(mean_squared_error(y_true_subj, y_pred_subj_lr))
    subj_results['逻辑回归(校准)'] = {
        'acc': subj_acc_lr, 'precision': subj_precision_lr,
        'recall': subj_recall_lr, 'f1': subj_f1_lr, 'rmse': subj_rmse_lr
    }
    print(f"Accuracy : {subj_acc_lr:.4f}, Precision: {subj_precision_lr:.4f}, Recall: {subj_recall_lr:.4f}, F1: {subj_f1_lr:.4f}, RMSE: {subj_rmse_lr:.4f}")

    print("--- LinearSVC（校准）---")
    clf_subject_svc = LinearSVC(C=1.0, class_weight='balanced', random_state=42, max_iter=5000)
    calibrated_svc = CalibratedClassifierCV(clf_subject_svc, method='sigmoid', cv=5)
    calibrated_svc.fit(X_text_train, train_df['subject_encoded'])
    y_pred_subj_svc = calibrated_svc.predict(X_text_test)
    subj_acc_svc = accuracy_score(y_true_subj, y_pred_subj_svc)
    subj_precision_svc = precision_score(y_true_subj, y_pred_subj_svc, average='weighted', zero_division=0)
    subj_recall_svc = recall_score(y_true_subj, y_pred_subj_svc, average='weighted', zero_division=0)
    subj_f1_svc = f1_score(y_true_subj, y_pred_subj_svc, average='weighted', zero_division=0)
    subj_rmse_svc = np.sqrt(mean_squared_error(y_true_subj, y_pred_subj_svc))
    subj_results['LinearSVC(校准)'] = {
        'acc': subj_acc_svc, 'precision': subj_precision_svc,
        'recall': subj_recall_svc, 'f1': subj_f1_svc, 'rmse': subj_rmse_svc
    }
    print(f"Accuracy : {subj_acc_svc:.4f}, Precision: {subj_precision_svc:.4f}, Recall: {subj_recall_svc:.4f}, F1: {subj_f1_svc:.4f}, RMSE: {subj_rmse_svc:.4f}")

    print("=" * 80)
    print("【学科分类模型 - 汇总对比】")
    compare_subj_df = pd.DataFrame(subj_results).T.round(4)
    compare_subj_df.columns = ['准确率', '精确率', '召回率', 'F1分数', 'RMSE']
    print(compare_subj_df)

    # ==========================
    # 2. 知识点分类模型 - 整体模型对比（所有学科统一模型类型）
    # ==========================
    print("\n" + "=" * 60)
    print("【2】知识点分类模型 - 整体模型对比（所有学科使用相同模型类型）")
    print("=" * 60)

    all_subjects = train_df[COLUMN_CONFIG['subject']].unique()
    # 定义要对比的模型类型列表
    model_types = ['LogisticRegression', 'LinearSVC', 'LightGBM', 'XGBoost', 'RandomForest']
    results = {}

    for model_type in model_types:
        print(f"\n--- 正在训练模型类型: {model_type} ---")
        # 训练该类型的所有学科模型
        knowledge_clfs, knowledge_encoders = train_knowledge_models_for_model_type(
            model_type, train_df, vectorizer, numeric_feature_cols, all_subjects
        )
        # 评估整体性能
        acc, precision, recall, f1, rmse = evaluate_knowledge_models(
            knowledge_clfs, knowledge_encoders, test_df,
            X_text_test, calibrated_svc, encoders,
            vectorizer, numeric_feature_cols
        )
        results[model_type] = {
            '准确率': acc, '精确率': precision, '召回率': recall, 'F1分数': f1, 'RMSE': rmse
        }
        print(f"  整体: Accuracy={acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}, RMSE={rmse:.4f}")

    print("\n" + "=" * 80)
    print("【知识点分类模型 - 汇总对比】")
    compare_know_df = pd.DataFrame(results).T.round(4)
    compare_know_df.columns = ['准确率', '精确率', '召回率', 'F1分数', 'RMSE']
    print(compare_know_df)

    # 选出最佳模型（按F1分数）
    best_model_type = max(results, key=lambda x: results[x]['F1分数'])
    print(f"\n最佳知识点模型类型: {best_model_type} (F1={results[best_model_type]['F1分数']:.4f})")

    # 重新训练最佳模型类型并保存
    print(f"\n重新训练最佳模型 {best_model_type} 并保存...")
    best_knowledge_clfs, best_knowledge_encoders = train_knowledge_models_for_model_type(
        best_model_type, train_df, vectorizer, numeric_feature_cols, all_subjects
    )
    joblib.dump(best_knowledge_clfs, os.path.join(MODEL_DIR, 'knowledge_clfs_by_subject.pkl'))
    joblib.dump(best_knowledge_encoders, os.path.join(MODEL_DIR, 'knowledge_encoders_by_subject.pkl'))

    # ==========================
    # 3. 难度分类模型
    # ==========================
    print("\n" + "=" * 60)
    print("【3】难度分类模型 - 逻辑回归 vs KNN")
    print("=" * 60)
    y_true_diff = test_df['difficulty_encoded']
    diff_results = {}

    print("--- 逻辑回归（校准）---")
    clf_diff_lr = LogisticRegression(max_iter=5000, C=1.5, class_weight='balanced', random_state=42)
    calibrated_diff_lr = CalibratedClassifierCV(clf_diff_lr, method='sigmoid', cv=5)
    calibrated_diff_lr.fit(X_train, train_df['difficulty_encoded'])
    y_pred_diff_lr = calibrated_diff_lr.predict(X_test)
    diff_acc_lr = accuracy_score(y_true_diff, y_pred_diff_lr)
    diff_precision_lr = precision_score(y_true_diff, y_pred_diff_lr, average='weighted', zero_division=0)
    diff_recall_lr = recall_score(y_true_diff, y_pred_diff_lr, average='weighted', zero_division=0)
    diff_f1_lr = f1_score(y_true_diff, y_pred_diff_lr, average='weighted', zero_division=0)
    diff_rmse_lr = np.sqrt(mean_squared_error(y_true_diff, y_pred_diff_lr))
    diff_results['逻辑回归(校准)'] = {
        'acc': diff_acc_lr, 'precision': diff_precision_lr,
        'recall': diff_recall_lr, 'f1': diff_f1_lr, 'rmse': diff_rmse_lr
    }
    print(f"Accuracy : {diff_acc_lr:.4f}, Precision: {diff_precision_lr:.4f}, Recall: {diff_recall_lr:.4f}, F1: {diff_f1_lr:.4f}, RMSE: {diff_rmse_lr:.4f}")

    print("--- KNN ---")
    clf_diff_knn = KNeighborsClassifier(n_neighbors=9, weights='distance', metric='cosine', n_jobs=-1)
    clf_diff_knn.fit(X_train, train_df['difficulty_encoded'])
    y_pred_diff_knn = clf_diff_knn.predict(X_test)
    diff_acc_knn = accuracy_score(y_true_diff, y_pred_diff_knn)
    diff_precision_knn = precision_score(y_true_diff, y_pred_diff_knn, average='weighted', zero_division=0)
    diff_recall_knn = recall_score(y_true_diff, y_pred_diff_knn, average='weighted', zero_division=0)
    diff_f1_knn = f1_score(y_true_diff, y_pred_diff_knn, average='weighted', zero_division=0)
    diff_rmse_knn = np.sqrt(mean_squared_error(y_true_diff, y_pred_diff_knn))
    diff_results['KNN'] = {
        'acc': diff_acc_knn, 'precision': diff_precision_knn,
        'recall': diff_recall_knn, 'f1': diff_f1_knn, 'rmse': diff_rmse_knn
    }
    print(f"Accuracy : {diff_acc_knn:.4f}, Precision: {diff_precision_knn:.4f}, Recall: {diff_recall_knn:.4f}, F1: {diff_f1_knn:.4f}, RMSE: {diff_rmse_knn:.4f}")

    print("=" * 80)
    print("【难度分类模型 - 汇总对比】")
    compare_diff_df = pd.DataFrame(diff_results).T.round(4)
    compare_diff_df.columns = ['准确率', '精确率', '召回率', 'F1分数', 'RMSE']
    print(compare_diff_df)

    # 保存其他模型
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, 'vectorizer.pkl'))
    joblib.dump(encoders, os.path.join(MODEL_DIR, 'encoders.pkl'))
    joblib.dump(numeric_feature_cols, os.path.join(MODEL_DIR, 'numeric_feature_cols.pkl'))

    joblib.dump(calibrated_svc, os.path.join(MODEL_DIR, 'subject_cls_best.pkl'))
    joblib.dump(calibrated_lr, os.path.join(MODEL_DIR, 'subject_cls_lr_calibrated.pkl'))
    joblib.dump(calibrated_svc, os.path.join(MODEL_DIR, 'subject_cls_linearSVC_calibrated.pkl'))

    joblib.dump(calibrated_diff_lr, os.path.join(MODEL_DIR, 'difficulty_cls_best.pkl'))
    joblib.dump(calibrated_diff_lr, os.path.join(MODEL_DIR, 'difficulty_cls_lr_calibrated.pkl'))
    joblib.dump(clf_diff_knn, os.path.join(MODEL_DIR, 'difficulty_cls_knn.pkl'))

    print(f"\n所有模型已保存至 {MODEL_DIR}")


if __name__ == "__main__":
    train()