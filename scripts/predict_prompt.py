import joblib
import pandas as pd
import numpy as np
import spacy
import nltk
from sentence_transformers import SentenceTransformer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

nlp = spacy.load("en_core_web_sm")

# ---- Load artifacts ----
model        = joblib.load("models/prompt_model.pkl")
feature_cols = joblib.load("models/prompt_feature_columns.pkl")

# Load embedder by name to avoid large pkl serialization issues
embedder_name = joblib.load("models/prompt_embedder_name.pkl")  # "all-MiniLM-L6-v2"
embedder      = SentenceTransformer(embedder_name)

def risk_category(score):
    if score < 0.35:
        return "LOW"
    elif score < 0.65:
        return "MEDIUM"
    else:
        return "HIGH"

def extract_features(prompt_text):
    prompt_text = str(prompt_text)
    doc         = nlp(prompt_text)

    # Structural features
    length          = len(prompt_text.split())
    sent_count      = len(nltk.sent_tokenize(prompt_text))
    entity_ct       = len(doc.ents)
    factual_density = entity_ct / (length + 1)
    temporal        = int(any(w in prompt_text.lower() for w in
                              ["today", "latest", "current", "2024", "2025", "2026"]))
    is_question     = int("?" in prompt_text)
    connectors      = ["and", "or", "but", "because", "while"]
    complexity      = prompt_text.count(",") + sum(prompt_text.lower().count(c) for c in connectors)

    struct_df = pd.DataFrame([[
        length, sent_count, entity_ct, factual_density,
        temporal, is_question, complexity
    ]], columns=[
        "length", "sentence_count", "entity_count", "factual_density",
        "temporal", "is_question", "complexity"
    ])

    # Sentence transformer embedding
    embedding = embedder.encode([prompt_text], convert_to_numpy=True)  # (1, 384)
    emb_df    = pd.DataFrame(embedding, columns=[f"emb_prompt_{i}" for i in range(384)])

    features = pd.concat([struct_df.reset_index(drop=True), emb_df], axis=1)
    features.columns = features.columns.astype(str)

    # Align to training feature schema
    for col in feature_cols:
        if col not in features.columns:
            features[col] = 0.0
    features = features[feature_cols]

    return features

def predict(prompt_text):
    features = extract_features(prompt_text)
    proba    = model.predict_proba(features)[0][1]
    return proba, risk_category(proba)

if __name__ == "__main__":
    prompt = input("Enter a prompt: ")
    score, label = predict(prompt)
    print("\n--- RESULT ---")
    print(f"Prompt     : {prompt}")
    print(f"Risk Score : {round(score, 4)}")
    print(f"Risk Level : {label}")
