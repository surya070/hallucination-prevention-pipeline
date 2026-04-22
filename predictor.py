"""
predictor.py — Module 1 inference helpers.

extract_features() and predict() are defined here (not in app.py) so that
repair/feedback_loop.py can import them without creating a circular dependency.
"""

import joblib
import pandas as pd
import numpy as np
import spacy
import nltk
from sentence_transformers import SentenceTransformer

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── Load heavy resources once at import time ──────────────────────────────────
nlp          = spacy.load("en_core_web_sm")
model        = joblib.load("models/prompt_model.pkl")
feature_cols = joblib.load("models/prompt_feature_columns.pkl")
embedder     = SentenceTransformer(joblib.load("models/prompt_embedder_name.pkl"))


def extract_features(prompt_text: str) -> pd.DataFrame:
    """Return a single-row DataFrame with the 391 features expected by the model."""
    prompt_text = str(prompt_text)
    doc         = nlp(prompt_text)

    length          = len(prompt_text.split())
    sent_count      = len(nltk.sent_tokenize(prompt_text))
    entity_ct       = len(doc.ents)
    factual_density = entity_ct / (length + 1)
    temporal        = int(any(w in prompt_text.lower() for w in
                              ["today", "latest", "current", "2024", "2025", "2026"]))
    is_question     = int("?" in prompt_text)
    connectors      = ["and", "or", "but", "because", "while"]
    complexity      = prompt_text.count(",") + sum(
                          prompt_text.lower().count(c) for c in connectors)

    struct = pd.DataFrame([[
        length, sent_count, entity_ct, factual_density,
        temporal, is_question, complexity
    ]], columns=[
        "length", "sentence_count", "entity_count", "factual_density",
        "temporal", "is_question", "complexity"
    ])

    embedding = embedder.encode([prompt_text], convert_to_numpy=True)
    emb_df    = pd.DataFrame(embedding,
                             columns=[f"emb_prompt_{i}" for i in range(384)])

    features         = pd.concat([struct, emb_df], axis=1)
    features.columns = features.columns.astype(str)

    for col in feature_cols:
        if col not in features.columns:
            features[col] = 0.0

    return features[feature_cols]


def predict(prompt_text: str) -> tuple[float, str]:
    """Return (risk_score, risk_level) for a prompt.

    risk_level is one of 'LOW', 'MEDIUM', 'HIGH'.
    """
    features = extract_features(prompt_text)
    score    = float(model.predict_proba(features)[0][1])

    if score < 0.35:
        level = "LOW"
    elif score < 0.65:
        level = "MEDIUM"
    else:
        level = "HIGH"

    return round(score, 4), level
