# Hallucination Risk Project

Predicts how likely a prompt is to cause an LLM to hallucinate — before any response is generated.

---

## What It Does

Two complementary models work together:

1. **Detection Model** — given a (prompt, response) pair, classifies whether the response is hallucinated or correct (ROC-AUC: 0.83)
2. **Prediction Model** — given only a prompt, estimates the hallucination risk level: LOW / MEDIUM / HIGH (ROC-AUC: 0.59)

---

## Project Structure

```
HallucinationRiskProject/
├── data/
│   ├── raw/
│   │   └── halu-eval-dialogue.parquet        ← source dataset (HaluEval)
│   └── processed/
│       ├── final_dataset.csv                 ← 4,000 labelled (prompt, response) pairs
│       ├── features_dataset.csv              ← 4,000 × 402 features for detection
│       ├── prompt_embeddings.npy             ← 2,000 × 384 reusable prompt embeddings
│       ├── prompt_dataset.csv                ← 2,000 prompts with composite risk labels
│       └── prompt_features.csv              ← 2,000 × 395 features for prediction
├── models/
│   ├── hallucination_model.pkl               ← detection model (Logistic Regression)
│   ├── detection_feature_columns.pkl
│   ├── detection_evaluation.png
│   ├── prompt_model.pkl                      ← prompt risk model (XGBoost)
│   ├── prompt_feature_columns.pkl
│   ├── prompt_embedder_name.pkl
│   └── prompt_evaluation.png
├── scripts/
│   ├── detection/
│   │   ├── prepare_dataset.py               ← step 1
│   │   ├── feature_extraction.py            ← step 2
│   │   └── train_model.py                   ← step 3
│   ├── prediction/
│   │   ├── prepare_prompt_dataset.py        ← step 4
│   │   ├── feature_extraction_prompt.py     ← step 5
│   │   └── train_prompt_model.py            ← step 6
│   └── predict_prompt.py                    ← CLI inference
├── app.py                                   ← Flask web UI
├── templates/
│   └── index.html
├── venv/
└── requirements.txt
```

---

## Full Pipeline

### Pipeline 1 — Detection (Response Level)

**Question:** *Is this response a hallucination or not?*

```
Raw Dataset (halu-eval-dialogue.parquet)
  │  10,000 rows — each has a dialogue, correct response, hallucinated response
  ▼
[prepare_dataset.py]
  Sample 2,000 rows → expand to 4,000 pairs:
    (prompt, correct_response)      → label 0  (not hallucinated)
    (prompt, hallucinated_response) → label 1  (hallucinated)
  ▼
[feature_extraction.py]
  Encode all prompts + responses with all-MiniLM-L6-v2 (384-dim embeddings)
  Key features per row:
    - 384-dim response embedding
    - cosine_similarity(prompt_emb, response_emb)  ← most important feature
    - response: word count, entity count, factual density, negation count
    - prompt:   word count, entity count, is_question, has_temporal
    - length_ratio = response_words / prompt_words
  Saves 2,000 prompt embeddings to .npy for reuse in Pipeline 2
  ▼
[train_model.py]
  5-fold stratified cross-validation:
    Logistic Regression  → ROC-AUC 0.804  ← winner
    XGBoost              → ROC-AUC 0.772
  Final held-out test: Accuracy 0.74, ROC-AUC 0.83
```

### Pipeline 2 — Prediction (Prompt Level)

**Question:** *Before seeing any response — how risky is this prompt?*

```
[prepare_prompt_dataset.py]
  For each of 2,000 unique prompts, build a composite risk score:

  Component                  Weight   Logic
  ─────────────────────────────────────────────────────────────────
  Detection confidence gap   0.35    P(hallucinated) close to P(correct)
                                     → model was confused → hard prompt
  Factual entity density     0.25    entities / words → fact-heavy = risky
  Temporal sensitivity       0.20    "today", "latest", "2024" etc. = risky
  Question type              0.10    who/what/when/where > opinion questions
  Ambiguity                  0.10    short + sparse prompts = underspecified
  ─────────────────────────────────────────────────────────────────

  Normalize each to [0,1] → weighted sum
  Median split: bottom 50% = LOW (label 0), top 50% = HIGH (label 1)
  Score std = 0.114  → meaningful variance (not random)
  ▼
[feature_extraction_prompt.py]
  Reuse pre-computed prompt embeddings from Pipeline 1
  Add structural features: length, entity count, factual density, temporal, is_question
  ▼
[train_prompt_model.py]
  5-fold stratified CV:
    Logistic Regression  → ROC-AUC 0.555
    XGBoost              → ROC-AUC 0.563  ← winner
  Final held-out test: Accuracy 0.55, ROC-AUC 0.59
```

### Inference

```
[predict_prompt.py  /  app.py]
  user_prompt
    → embed with all-MiniLM-L6-v2 (384 dims)
    → extract structural features (7 dims)
    → prompt_model.predict_proba(features)
    → score < 0.35  →  LOW    (unlikely to hallucinate)
       score 0.35–0.65  →  MEDIUM
       score > 0.65     →  HIGH   (likely to hallucinate)
```

---

## Pseudocode

```python
# ══ PIPELINE 1: DETECTION ══════════════════════════════════════

dataset = load("halu-eval-dialogue.parquet")
sampled = sample(dataset, n=2000)

rows = []
for prompt, correct, hallucinated in sampled:
    rows.add(prompt, correct,      label=0)
    rows.add(prompt, hallucinated, label=1)
# → 4,000 rows

embedder = SentenceTransformer("all-MiniLM-L6-v2")
prompt_embs   = embedder.encode(all prompts)    # (4000, 384)
response_embs = embedder.encode(all responses)  # (4000, 384)

for each row:
    features = concat(
        response_embs[row],                               # 384 dims
        cosine_sim(prompt_embs[row], response_embs[row]), # 1 dim
        structural_features(prompt, response)             # 13 dims
    )

best_model = pick_by_cv_roc_auc(LogisticRegression, XGBoost)
# → Logistic Regression wins (AUC 0.83)
save(best_model → hallucination_model.pkl)


# ══ PIPELINE 2: PROMPT RISK ════════════════════════════════════

for each unique prompt:
    p_correct      = hallucination_model.score(prompt, correct_response)
    p_hallucinated = hallucination_model.score(prompt, hallucinated_response)
    conf_signal    = 1 - |p_hallucinated - p_correct|   # low gap = risky

    risk_score = (
        0.35 * conf_signal
        + 0.25 * (entity_count / word_count)
        + 0.20 * count_temporal_keywords(prompt)
        + 0.10 * score_question_type(prompt)
        + 0.10 * ambiguity_score(prompt)
    )

label = 1 if risk_score >= median(all_scores) else 0

prompt_features = concat(prompt_embedding, structural_features(prompt))
best_model = pick_by_cv_roc_auc(LogisticRegression, XGBoost)
# → XGBoost wins (AUC 0.59)
save(best_model → prompt_model.pkl)


# ══ INFERENCE ══════════════════════════════════════════════════

def predict_risk(user_prompt):
    emb      = embedder.encode(user_prompt)          # 384 dims
    struct   = extract_structural_features(prompt)   # 7 dims
    features = concat(struct, emb)
    score    = prompt_model.predict_proba(features)[class=1]

    if   score < 0.35: return "LOW",    score
    elif score < 0.65: return "MEDIUM", score
    else:              return "HIGH",   score
```

---

## Setup & Run

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Run full training pipeline
python scripts/detection/prepare_dataset.py
python scripts/detection/feature_extraction.py
python scripts/detection/train_model.py
python scripts/prediction/prepare_prompt_dataset.py
python scripts/prediction/feature_extraction_prompt.py
python scripts/prediction/train_prompt_model.py

# 4. Launch web UI
python app.py
# → open http://localhost:5000

# Or use CLI
python scripts/predict_prompt.py
```

---

## Dataset

**HaluEval Dialogue** (`halu-eval-dialogue.parquet`)
- 10,000 dialogue examples
- Each row: `dialogue_history`, `right_response`, `hallucinated_response`
- 2,000 rows sampled for this project → expanded to 4,000 training pairs

---

## Model Performance

| Model | Task | ROC-AUC (CV) | ROC-AUC (Test) |
|-------|------|:---:|:---:|
| Logistic Regression | Response detection | 0.804 | 0.826 |
| XGBoost | Prompt risk prediction | 0.563 | 0.591 |

The detection model is strong because hallucinated responses are often semantically divergent from the prompt — captured directly by the cosine similarity feature.

The prompt risk model is intentionally harder: predicting hallucination risk from a prompt alone (no response) is a genuinely difficult task. AUC > 0.5 confirms real signal above chance.
