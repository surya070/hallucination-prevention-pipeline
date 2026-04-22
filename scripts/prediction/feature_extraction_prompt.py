import pandas as pd
import numpy as np
import spacy
import nltk
from sentence_transformers import SentenceTransformer
import joblib

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nlp = spacy.load("en_core_web_sm")

df = pd.read_csv("data/processed/prompt_dataset.csv")
print(f"Dataset loaded: {len(df)} rows")

# ---- Load or recompute prompt embeddings ----
# Prefer reusing embeddings computed in feature_extraction.py to avoid re-encoding.
# The pre-computed embeddings are aligned to prompt_id order (0..1999).

embeddings = None
try:
    prompt_embeddings_all = np.load("data/processed/prompt_embeddings.npy")  # (2000, 384)
    # Build a prompt_id → row index map from the detection dataset
    detect_df = pd.read_csv("data/processed/final_dataset.csv")
    # correct-response rows are in prompt_id order (one per prompt)
    correct_rows = detect_df[detect_df["label"] == 0].sort_values("prompt_id")
    pid_to_idx   = {int(pid): i for i, pid in enumerate(correct_rows["prompt_id"].tolist())}

    embeddings = np.array([
        prompt_embeddings_all[pid_to_idx[int(pid)]]
        for pid in df["prompt_id"]
    ])
    print(f"Loaded pre-computed prompt embeddings: {embeddings.shape}")
except Exception as e:
    print(f"Could not load pre-computed embeddings ({e}). Re-encoding...")
    embedder   = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(
        df["prompt"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    print(f"Re-encoded prompt embeddings: {embeddings.shape}")

# ---- Structural features ----

def word_count(text):
    return len(str(text).split())

def sentence_count(text):
    return len(nltk.sent_tokenize(str(text)))

def entity_count(text):
    return len(nlp(str(text)).ents)

def factual_density(text):
    wc = len(str(text).split()) + 1
    return len(nlp(str(text)).ents) / wc

def has_temporal(text):
    words = ["today", "latest", "current", "2024", "2025", "2026"]
    return int(any(w in str(text).lower() for w in words))

def is_question(text):
    return int("?" in str(text))

def complexity(text):
    connectors = ["and", "or", "but", "because", "while"]
    return str(text).count(",") + sum(str(text).lower().count(c) for c in connectors)

print("Extracting structural features...")
df["length"]          = df["prompt"].apply(word_count)
df["sentence_count"]  = df["prompt"].apply(sentence_count)
df["entity_count"]    = df["prompt"].apply(entity_count)
df["factual_density"] = df["prompt"].apply(factual_density)
df["temporal"]        = df["prompt"].apply(has_temporal)
df["is_question"]     = df["prompt"].apply(is_question)
df["complexity"]      = df["prompt"].apply(complexity)

# ---- Add embedding columns ----
emb_df = pd.DataFrame(
    embeddings,
    columns=[f"emb_prompt_{i}" for i in range(384)]
)

final_df = pd.concat([df.reset_index(drop=True), emb_df], axis=1)

output_path = "data/processed/prompt_features.csv"
final_df.to_csv(output_path, index=False)
print(f"Saved to {output_path}, shape: {final_df.shape}")

# Save embedder name for inference (load by name, not by pkl)
joblib.dump("all-MiniLM-L6-v2", "models/prompt_embedder_name.pkl")
print("Saved embedder name to models/prompt_embedder_name.pkl")
