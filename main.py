import os
import re
import gradio as gr
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix

# ========== 工具函数（必须与训练脚本完全一致）==========
CHINESE_STOP_WORDS = set([
    '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
    '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
    '自己', '这', '那', '个', '些', '能', '对', '吗', '吧', '啊', '哦', '哈', '呢',
    '又', '把', '被', '让', '给', '以', '为', '于', '与', '或', '而', '但', '却',
    '只', '每', '各', '某', '任何', '所有', '一些', '一点', '那么', '这样', '那样'
])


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
    import jieba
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
    """必须与训练脚本中的定义完全一致"""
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


# ========== 加载模型 ==========
MODEL_DIR = "models"


def load_models():
    models = {}
    # 通用组件
    models['vectorizer'] = joblib.load(os.path.join(MODEL_DIR, 'vectorizer.pkl'))
    models['encoders'] = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))
    models['numeric_feature_cols'] = joblib.load(os.path.join(MODEL_DIR, 'numeric_feature_cols.pkl'))

    # 学科模型：LinearSVC（校准后）
    models['subject_cls'] = joblib.load(os.path.join(MODEL_DIR, 'subject_cls_best.pkl'))
    # 难度模型：逻辑回归（校准后）
    models['difficulty_cls'] = joblib.load(os.path.join(MODEL_DIR, 'difficulty_cls_best.pkl'))

    # 知识点层次模型：XGBoost（训练时选定的最佳模型）
    models['knowledge_clfs'] = joblib.load(os.path.join(MODEL_DIR, 'knowledge_clfs_by_subject.pkl'))
    models['knowledge_encoders'] = joblib.load(os.path.join(MODEL_DIR, 'knowledge_encoders_by_subject.pkl'))

    # 模型名称（用于界面显示）
    models['subject_name'] = 'LinearSVC(校准)'
    models['knowledge_name'] = 'XGBoost (层次分类)'
    models['difficulty_name'] = 'LogisticRegression(校准)'
    return models


def get_confidence(model, X, method='proba'):
    """获取置信度，优先使用 predict_proba，否则使用 decision_function 转换"""
    if method == 'proba' and hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)
        return np.max(proba)
    elif hasattr(model, 'decision_function'):
        scores = model.decision_function(X)
        if scores.ndim == 1:
            confidence = 1 / (1 + np.exp(-np.abs(scores[0])))
        else:
            exp_scores = np.exp(scores[0] - np.max(scores[0]))
            softmax_probs = exp_scores / np.sum(exp_scores)
            confidence = np.max(softmax_probs)
        return confidence
    else:
        return 0.0


def predict_question(text, models):
    cleaned = clean_text(text)
    processed = chinese_tokenizer(cleaned)
    X_text = models['vectorizer'].transform([processed])

    # 1. 学科预测（使用概率）
    subject_id = models['subject_cls'].predict(X_text)[0]
    subject = models['encoders']['subject'].inverse_transform([subject_id])[0]
    subject_conf = get_confidence(models['subject_cls'], X_text, method='proba')

    # 2. 难度预测（需要文本 + 学科one-hot + 数值特征）
    n_subjects = len(models['encoders']['subject'].classes_)
    subject_ohe = np.zeros((1, n_subjects))
    subject_ohe[0, subject_id] = 1
    numeric_feats = extract_numeric_features(text)
    numeric_vals = np.array([[numeric_feats[col] for col in models['numeric_feature_cols']]])
    X_full = hstack([X_text, csr_matrix(subject_ohe), csr_matrix(numeric_vals)])

    diff_id = models['difficulty_cls'].predict(X_full)[0]
    difficulty_label = models['encoders']['difficulty'].inverse_transform([diff_id])[0]
    diff_conf = get_confidence(models['difficulty_cls'], X_full, method='proba')

    # 3. 知识点预测（层次分类：根据预测的学科选择对应分类器）
    knowledge = "未知"
    knowledge_conf = 0.0
    if subject in models['knowledge_clfs']:
        # 知识点特征：文本 + 数值（不加学科one-hot）
        X_know = hstack([X_text, csr_matrix(numeric_vals)])
        clf = models['knowledge_clfs'][subject]
        le = models['knowledge_encoders'][subject]
        pred_encoded = clf.predict(X_know)[0]
        knowledge = le.inverse_transform([pred_encoded])[0]
        knowledge_conf = get_confidence(clf, X_know, method='proba')
    else:
        # 若学科没有对应的知识点模型，保持“未知”
        pass

    return {
        'subject': subject,
        'knowledge': knowledge,
        'difficulty_label': difficulty_label,
        'subject_conf': round(subject_conf, 3),
        'knowledge_conf': round(knowledge_conf, 3),
        'diff_conf': round(diff_conf, 3),
        'subject_model': models['subject_name'],
        'knowledge_model': models['knowledge_name'],
        'difficulty_model': models['difficulty_name']
    }


def gradio_predict(text):
    if not text.strip():
        return "请输入试题", "", "", "请填写试题内容后再预测。"
    try:
        res = predict_question(text, models)
        output = f"**学科** ({res['subject_model']}): {res['subject']} (置信度 {res['subject_conf']})\n"
        output += f"**知识点** ({res['knowledge_model']}): {res['knowledge']} (置信度 {res['knowledge_conf']})\n"
        output += f"**难度等级** ({res['difficulty_model']}): {res['difficulty_label']} (置信度 {res['diff_conf']})"
        return res['subject'], res['knowledge'], res['difficulty_label'], output
    except Exception as e:
        return "错误", "错误", "错误", f"预测失败：{str(e)}"


# 检查必要模型文件是否存在
required_files = ['vectorizer.pkl', 'encoders.pkl', 'numeric_feature_cols.pkl',
                  'subject_cls_best.pkl', 'difficulty_cls_best.pkl',
                  'knowledge_clfs_by_subject.pkl', 'knowledge_encoders_by_subject.pkl']
for f in required_files:
    if not os.path.exists(os.path.join(MODEL_DIR, f)):
        raise FileNotFoundError(f"模型文件 {f} 不存在，请先运行训练脚本。")

models = load_models()

# 构建 Gradio 界面
with gr.Blocks(title="智能试题分类与难度预测", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 智能试题分类与难度预测系统（最佳模型组合）")
    gr.Markdown("**学科**：LinearSVC(校准) | **知识点**：XGBoost (层次分类) | **难度**：逻辑回归(校准)")
    with gr.Tab("试题预测"):
        with gr.Row():
            with gr.Column():
                inp = gr.Textbox(label="试题文本", lines=5, placeholder="输入试题内容...")
                btn = gr.Button("预测", variant="primary")
            with gr.Column():
                subj = gr.Textbox(label="学科")
                know = gr.Textbox(label="知识点")
                diff_lab = gr.Textbox(label="难度等级")
        with gr.Row():
            detail = gr.Markdown()
        btn.click(gradio_predict, inputs=inp, outputs=[subj, know, diff_lab, detail])

demo.launch(share=False)