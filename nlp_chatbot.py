"""
CollegeBot NLP Edition — Task 2: NLP-Enhanced Chatbot with Intent Classification
Main Flow Services and Technologies Private Limited | AI/ML Internship — Project 1

Upgrades Task 1's rule-based engine with:
  • TF-IDF vectorisation  (word + bigram features)
  • Cosine similarity     (nearest-pattern intent detection)
  • Logistic Regression   (alternative classifier + evaluation)
  • Model persistence     (pickle save / load)
  • Confusion-matrix plot (seaborn heatmap)
"""

import os
import pickle
import random

import matplotlib
matplotlib.use('Agg')          # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Reuse the Task 1 knowledge base and regex fallback
from chatbot import KNOWLEDGE_BASE, regex_match

# ── NLTK data (no-op if already cached) ──────────────────────────────
for _pkg in ['punkt', 'punkt_tab', 'wordnet', 'stopwords', 'omw-1.4']:
    try:
        nltk.data.find(_pkg)
    except LookupError:
        nltk.download(_pkg, quiet=True)

# ─────────────────────────────────────────────────────────────────────
# STEP 1 — ADVANCED PREPROCESSING + TRAINING DATA
# ─────────────────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
# Keep negations; remove everything else in the stop-word list
stop_words = set(stopwords.words('english')) - {'not', 'no', 'never', 'very', 'too'}


def advanced_preprocess(text):
    """Tokenise → remove punctuation tokens → remove stop words → lemmatise."""
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]           # drop punctuation
    tokens = [t for t in tokens if t not in stop_words]   # drop stop words
    tokens = [lemmatizer.lemmatize(t) for t in tokens]    # lemmatise
    return ' '.join(tokens)


def build_training_data():
    """Flatten knowledge base into (X_raw, X_proc, y) lists."""
    X_raw, X_proc, y = [], [], []
    for entry in KNOWLEDGE_BASE:
        if entry['tag'] == 'unknown':
            continue
        for pattern in entry['patterns']:
            X_raw.append(pattern)
            X_proc.append(advanced_preprocess(pattern))
            y.append(entry['tag'])
    return X_raw, X_proc, y


# ─────────────────────────────────────────────────────────────────────
# STEP 2 — TRAIN TF-IDF VECTORISER + LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────────────
def train_model(X_raw, X_proc, y, verbose=True):
    """Fit TF-IDF and Logistic Regression; return a results dict."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, analyzer='word')
    X_tfidf = tfidf.fit_transform(X_proc)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_tfidf, y_enc, test_size=0.2, random_state=42
    )

    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)

    if verbose:
        print(f"Training samples : {len(X_proc)}")
        print(f"Unique tags      : {len(set(y))}")
        print(f"Vocabulary size  : {len(tfidf.vocabulary_)}")
        print(f"TF-IDF shape     : {X_tfidf.shape[0]} patterns × {X_tfidf.shape[1]} features")
        acc = accuracy_score(y_te, preds)
        print(f"\nLogistic Regression Accuracy: {acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_te, preds,
                                    target_names=le.classes_,
                                    zero_division=0))

    return dict(tfidf=tfidf, X_tfidf=X_tfidf, le=le, clf=clf,
                X_te=X_te, y_te=y_te, preds=preds)


# ─────────────────────────────────────────────────────────────────────
# STEP 3 — COSINE-SIMILARITY INTENT DETECTION
# ─────────────────────────────────────────────────────────────────────
def predict_intent_cosine(user_input, tfidf, X_tfidf, X_raw, y,
                          threshold=0.25, debug=True):
    """
    Convert user_input to a TF-IDF vector and find the most similar
    training pattern via cosine similarity.  Returns (tag, response, score).
    """
    proc = advanced_preprocess(user_input)
    vec  = tfidf.transform([proc])
    sims = cosine_similarity(vec, X_tfidf)[0]

    best_idx   = int(sims.argmax())
    best_score = float(sims[best_idx])
    best_tag   = y[best_idx]

    if debug:
        print(f"  [Debug] Best match: \"{X_raw[best_idx]}\" | "
              f"Score: {best_score:.3f} | Tag: {best_tag}")

    if best_score < threshold:
        best_tag = 'unknown'

    for entry in KNOWLEDGE_BASE:
        if entry['tag'] == best_tag:
            return best_tag, random.choice(entry['responses']), best_score

    for entry in KNOWLEDGE_BASE:          # absolute fallback
        if entry['tag'] == 'unknown':
            return 'unknown', random.choice(entry['responses']), 0.0


# ─────────────────────────────────────────────────────────────────────
# STEP 5 — SAVE / LOAD
# ─────────────────────────────────────────────────────────────────────
MODEL_PATH   = 'chatbot_tfidf.pkl'
ENCODER_PATH = 'chatbot_encoder.pkl'
LABELS_PATH  = 'chatbot_labels.pkl'


def save_model(tfidf, clf, X_tfidf, y, X_raw):
    with open(MODEL_PATH,   'wb') as f: pickle.dump(tfidf,              f)
    with open(ENCODER_PATH, 'wb') as f: pickle.dump(clf,                f)
    with open(LABELS_PATH,  'wb') as f: pickle.dump((X_tfidf, y, X_raw), f)
    print("Model saved →", MODEL_PATH, ENCODER_PATH, LABELS_PATH)


def load_model():
    if all(os.path.exists(p) for p in [MODEL_PATH, ENCODER_PATH, LABELS_PATH]):
        with open(MODEL_PATH,   'rb') as f: tfidf              = pickle.load(f)
        with open(ENCODER_PATH, 'rb') as f: clf                = pickle.load(f)
        with open(LABELS_PATH,  'rb') as f: X_tfidf, y, X_raw = pickle.load(f)
        print("Model loaded from disk!")
        return tfidf, clf, X_tfidf, y, X_raw
    return None


# ─────────────────────────────────────────────────────────────────────
# STEP 6 — CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(le, y_te, preds, y,
                          save_path='chatbot_confusion_matrix.png'):
    y_pred_labels = le.inverse_transform(preds)
    y_true_labels = le.inverse_transform(y_te)
    unique_tags   = sorted(set(y))
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=unique_tags)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_tags, yticklabels=unique_tags,
                linewidths=0.5, annot_kws={'size': 11}, ax=ax)
    ax.set_title('Chatbot Intent Classification — Confusion Matrix',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('True Intent',      fontsize=11)
    ax.set_xlabel('Predicted Intent', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Confusion matrix saved → {save_path}")
    print(f"Final Accuracy: {accuracy_score(y_te, preds):.4f}")


# ─────────────────────────────────────────────────────────────────────
# STEP 4 — NLP CHAT LOOP (interactive)
# ─────────────────────────────────────────────────────────────────────
def nlp_chat(tfidf, X_tfidf, X_raw, y):
    print('=' * 60)
    print(' CollegeBot NLP Edition — AI-Powered Assistant')
    print(' Main Flow Services and Technologies Pvt. Ltd.')
    print('=' * 60)
    print('Ask me anything about the college! Type "bye" to exit.\n')

    turn = 0
    while True:
        user_input = input('You: ').strip()
        if not user_input:
            continue
        turn += 1

        tag, response, score = predict_intent_cosine(
            user_input, tfidf, X_tfidf, X_raw, y
        )

        if score < 0.15:
            tag2, response = regex_match(user_input)
            print(f"  [Switched to rule-based: tag={tag2}]")
            tag = tag2
        else:
            print(f"  [NLP detected intent: {tag}, confidence: {score:.2f}]")

        print(f"Bot: {response}\n")

        if tag == 'farewell':
            print(f"Session complete. Total turns: {turn}")
            break


# ─────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Step 1 — Building training data ===")
    X_raw, X_proc, y = build_training_data()

    print("\nSample preprocessed patterns:")
    for raw, proc, tag in zip(X_raw[:5], X_proc[:5], y[:5]):
        print(f'  Raw: "{raw}" → Processed: "{proc}" → Tag: {tag}')

    print("\n=== Step 2 — Training TF-IDF + Logistic Regression ===")
    m = train_model(X_raw, X_proc, y)
    tfidf, X_tfidf, le, clf = m['tfidf'], m['X_tfidf'], m['le'], m['clf']

    print("\n=== Step 3 — NLP intent test (novel phrasings) ===")
    test_inputs = [
        'hi there how are you',
        'what is the scholarship amount',
        'I need information about accommodation',
        'what jobs will I get after graduating',
        'I want to study computer science',
    ]
    for inp in test_inputs:
        tag, resp, score = predict_intent_cosine(inp, tfidf, X_tfidf, X_raw, y)
        print(f'  Input   : "{inp}"')
        print(f'  Intent  : {tag}  (score: {score:.3f})')
        print(f'  Response: {resp[:65]}...')
        print('  ' + '-' * 55)

    print("\n=== Step 5 — Saving model ===")
    save_model(tfidf, clf, X_tfidf, y, X_raw)

    print("\n=== Step 6 — Confusion matrix ===")
    plot_confusion_matrix(le, m['y_te'], m['preds'], y)

    print("\n=== Step 4 — Starting interactive NLP chat ===")
    nlp_chat(tfidf, X_tfidf, X_raw, y)
