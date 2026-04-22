import pandas as pd
import numpy as np
import spacy
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

nlp = spacy.load("en_core_web_sm")

df = pd.read_csv("data/processed/final_dataset.csv")
print("Dataset loaded:", len(df))

# ---- Structural feature functions ----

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

def complexity_score(text):
    connectors = ["and", "or", "but", "because", "while", "although"]
    return str(text).count(",") + sum(str(text).lower().count(c) for c in connectors)

def negation_count(text):
    negations = ["not", "no", "never", "neither", "nor", "nothing", "nobody", "nowhere"]
    tokens = str(text).lower().split()
    return sum(1 for t in tokens if t in negations)

def contradiction_flag(text):
    words = ["not", "incorrect", "wrong", "no"]
    return int(any(w in str(text).lower() for w in words))

# ---- Sentence transformer embeddings ----

print("Loading sentence transformer model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Encoding prompts (batch)...")
prompt_embeddings = embedder.encode(
    df["prompt"].tolist(),
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True
)  # shape: (4000, 384) — but unique prompts appear twice each

print("Encoding responses (batch)...")
response_embeddings = embedder.encode(
    df["response"].tolist(),
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True
)  # shape: (4000, 384)

# ---- Semantic similarity between prompt and response ----
print("Computing prompt-response semantic similarity...")
sim_scores = np.array([
    cosine_similarity(
        prompt_embeddings[i].reshape(1, -1),
        response_embeddings[i].reshape(1, -1)
    )[0][0]
    for i in range(len(df))
])
df["prompt_response_similarity"] = sim_scores

# ---- Extract structural features ----
print("Extracting structural features...")

df["resp_word_count"]       = df["response"].apply(word_count)
df["resp_sentence_count"]   = df["response"].apply(sentence_count)
df["resp_entity_count"]     = df["response"].apply(entity_count)
df["resp_factual_density"]  = df["response"].apply(factual_density)
df["resp_negation_count"]   = df["response"].apply(negation_count)
df["resp_contradiction"]    = df["response"].apply(contradiction_flag)
df["resp_complexity"]       = df["response"].apply(complexity_score)

df["prompt_word_count"]     = df["prompt"].apply(word_count)
df["prompt_entity_count"]   = df["prompt"].apply(entity_count)
df["prompt_is_question"]    = df["prompt"].apply(is_question)
df["prompt_has_temporal"]   = df["prompt"].apply(has_temporal)
df["prompt_factual_density"] = df["prompt"].apply(factual_density)

df["length_ratio"] = df["resp_word_count"] / (df["prompt_word_count"] + 1)

# ---- Build response embedding columns ----
resp_emb_df = pd.DataFrame(
    response_embeddings,
    columns=[f"emb_resp_{i}" for i in range(384)]
)

features_df = pd.concat([df.reset_index(drop=True), resp_emb_df], axis=1)

output_path = "data/processed/features_dataset.csv"
features_df.to_csv(output_path, index=False)
print(f"Feature extraction complete! Saved to {output_path}")
print(f"Shape: {features_df.shape}")

# ---- Save prompt embeddings for use in prediction pipeline ----
# Only keep one embedding per unique prompt (use label==0 rows which are in prompt_id order)
unique_prompt_embs = prompt_embeddings[df["label"].values == 0]
np.save("data/processed/prompt_embeddings.npy", unique_prompt_embs)
print(f"Saved prompt embeddings: {unique_prompt_embs.shape}")

# Save embedder model name for inference (avoids large pkl file)
joblib.dump("all-MiniLM-L6-v2", "models/sentence_embedder_name.pkl")
print("Saved embedder name to models/sentence_embedder_name.pkl")
