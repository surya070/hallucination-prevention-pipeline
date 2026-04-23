# Hallucination Risk Analyzer + AI Prompt Repair System

> **Predicts hallucination risk in LLM prompts before a response is generated — and automatically rewrites risky prompts using contextual memory and generative AI.**

---

## Why This Exists

Every LLM hallucinates. The question is: *can you predict it before it happens?*

This project tackles that problem in two stages:

1. **Detect** hallucinations in (prompt, response) pairs using a trained classifier
2. **Predict** risk from the prompt alone — then **automatically repair** high-risk prompts using Gemini + user memory before they ever reach an LLM

---

## Tech Stack

| Layer | Technology |
|---|---|
| Risk Classifier | XGBoost + Logistic Regression (scikit-learn) |
| Prompt Embeddings | `all-MiniLM-L6-v2` via Sentence Transformers |
| NER / Context Extraction | spaCy `en_core_web_sm` |
| Vector Similarity Search | FAISS |
| Prompt Repair LLM | Google Gemini (`gemini-3-flash`) |
| Context Memory | SQLite (3 tables: users, context entries, clarifications) |
| Web App | Flask + vanilla JS |
| Dataset | HaluEval Dialogue (10,000 examples) |

---

## System Architecture

```
User Prompt
    │
    ▼
┌─────────────────────────────┐
│  MODULE 1 — Risk Classifier │
│                             │
│  spaCy NER → features       │
│  MiniLM → 384-dim embedding │
│  XGBoost → risk score       │
│                             │
│  LOW / MEDIUM / HIGH        │
└──────────────┬──────────────┘
               │  MEDIUM or HIGH?
               ▼
┌─────────────────────────────────────────┐
│  MODULE 2 — Context-Aware Prompt Repair │
│                                         │
│  SQLite  → user history & preferences  │
│  FAISS   → top-3 similar past prompts  │
│  Gemini  → REPAIR or CLARIFY decision  │
│                                         │
│  If REPAIR → rewritten prompt           │
│  If CLARIFY → targeted questions        │
│    → user answers → Gemini repairs      │
│                                         │
│  Module 1 re-scores the repaired prompt │
│  Best result persisted to SQLite+FAISS  │
└─────────────────────────────────────────┘
```

---

## Module 1 — Hallucination Risk Classifier

### How it was built

**Pipeline 1 — Detection (does this response hallucinate?)**

- Source: HaluEval Dialogue — 10,000 rows, each with a correct + hallucinated response
- Sampled 2,000 rows → expanded to **4,000 labelled (prompt, response) pairs**
- Key insight: *cosine similarity between prompt embedding and response embedding is the strongest signal* — hallucinated responses are semantically divergent from their prompts
- 5-fold stratified CV → **Logistic Regression wins at ROC-AUC 0.83**

**Pipeline 2 — Prediction (is this prompt risky, before any response?)**

- Composite risk score built from 5 weighted signals:

| Signal | Weight | Intuition |
|---|:---:|---|
| Classifier confidence gap | 0.35 | Low gap = model was confused = hard prompt |
| Factual entity density | 0.25 | More entities = more things to get wrong |
| Temporal sensitivity | 0.20 | "latest", "2024", "current" = knowledge cutoff risk |
| Question type | 0.10 | Who/what/when > opinion questions |
| Ambiguity | 0.10 | Short, vague prompts = underspecified |

- **XGBoost wins at ROC-AUC 0.59** — statistically meaningful given this is prompt-only prediction (no response to compare against)

### Inference

```
prompt → MiniLM embed (384d) + structural features (7d)
       → XGBoost → score
       → < 0.35 : LOW    (safe)
       → 0.35–0.65 : MEDIUM
       → > 0.65 : HIGH   (likely to hallucinate)
```

---

## Module 2 — Context-Aware Prompt Repair

When a prompt scores MEDIUM or HIGH, the repair system kicks in.

### What makes this interesting

- **Memory-augmented:** every user's past prompts, entities, domains, and Q&A answers are stored in SQLite and retrieved at repair time
- **RAG over personal history:** FAISS retrieves the top-3 semantically similar prompts this user has submitted before — grounding Gemini's rewrite in their context
- **Two-call Gemini design:** Call 1 decides REPAIR or CLARIFY. If CLARIFY, user answers questions, answers are persisted, then Call 2 produces a grounded rewrite
- **Self-improving:** every repaired prompt is written back to SQLite + FAISS, making future retrievals richer

### Repair flow

```
Call 1 → Gemini reads prompt + user context
        ├── REPAIR  → rewrites immediately → Module 1 re-scores
        └── CLARIFY → returns 1–3 questions
                        → user answers
                        → answers saved to SQLite
                        → Call 2 → grounded rewrite → re-score
```

---

## Model Performance

| Model | Task | CV ROC-AUC | Test ROC-AUC | Test Accuracy |
|---|---|:---:|:---:|:---:|
| Logistic Regression | Response hallucination detection | 0.804 | **0.83** | 0.74 |
| XGBoost | Prompt-only risk prediction | 0.563 | **0.59** | 0.55 |

The detection model is strong because hallucinated responses diverge semantically from their prompts — captured by cosine similarity.

The prompt risk model is intentionally harder — predicting hallucination from a prompt alone (no response seen) is an open research problem. AUC > 0.5 with a composite label confirms genuine learned signal.

---

## Project Structure

```
proj/
├── app.py                          ← Flask app (Module 1 + 2 endpoints)
├── predictor.py                    ← inference: embed → features → score
├── config.py                       ← model name, thresholds, paths
├── repair/
│   ├── repair_engine.py            ← Gemini triage + repair prompts
│   ├── feedback_loop.py            ← orchestrates the full repair pipeline
│   ├── context_extractor.py        ← spaCy NER → domains, entities, risk signals
│   ├── context_memory.py           ← SQLite read/write (users, context, clarifications)
│   ├── context_retriever.py        ← FAISS index load, search, write
│   └── clarification_agent.py      ← clarification question generation
├── data/
│   ├── raw/halu-eval-dialogue.parquet
│   ├── processed/                  ← embeddings, features, labelled datasets
│   └── context_db/                 ← SQLite DB + FAISS index (runtime)
├── models/                         ← trained .pkl files + evaluation plots
├── scripts/
│   ├── detection/                  ← prepare → extract → train (Pipeline 1)
│   └── prediction/                 ← prepare → extract → train (Pipeline 2)
└── templates/index.html            ← single-page web UI
```

---

## Setup & Run

```bash
# 1. Create venv with Python 3.11
py -3.11 -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Add your Gemini API key
echo GEMINI_API_KEY=your_key_here > .env

# 4. (Optional) Retrain from scratch
python scripts/detection/prepare_dataset.py
python scripts/detection/feature_extraction.py
python scripts/detection/train_model.py
python scripts/prediction/prepare_prompt_dataset.py
python scripts/prediction/feature_extraction_prompt.py
python scripts/prediction/train_prompt_model.py

# 5. Launch
python app.py
# → http://localhost:5000
```

---

## Dataset

**HaluEval Dialogue** — a benchmark dataset of human-annotated hallucinations in dialogue systems.

- 10,000 dialogue examples with paired correct + hallucinated responses
- 2,000 rows sampled → 4,000 training pairs (balanced classes)
- Source: [HaluEval (EMNLP 2023)](https://github.com/RUCAIBox/HaluEval)
