import pandas as pd
import numpy as np
import spacy
import nltk
import joblib

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nlp = spacy.load("en_core_web_sm")

df = pd.read_csv("data/processed/final_dataset.csv")
print(f"Loaded response dataset: {len(df)} rows")

# ---- COMPONENT 1: Detection model confidence signal ----
# For each prompt, measure how uncertain the detection model was.
# Prompts where the model can barely tell correct from hallucinated are harder → higher risk.

use_conf_signal = False
try:
    detection_model    = joblib.load("models/hallucination_model.pkl")
    detection_feat_cols = joblib.load("models/detection_feature_columns.pkl")
    features_df        = pd.read_csv("data/processed/features_dataset.csv")

    feat_X = features_df[detection_feat_cols].values
    hall_proba = detection_model.predict_proba(feat_X)[:, 1]
    features_df["detection_proba"] = hall_proba

    conf_df = features_df[["prompt_id", "label", "detection_proba"]].copy()

    def compute_conf(g):
        correct_rows = g.loc[g["label"] == 0, "detection_proba"].values
        halluc_rows  = g.loc[g["label"] == 1, "detection_proba"].values
        if len(correct_rows) > 0 and len(halluc_rows) > 0:
            gap = abs(halluc_rows[0] - correct_rows[0])
        else:
            gap = 0.5
        return pd.Series({
            "mean_proba": g["detection_proba"].mean(),
            "proba_gap":  gap
        })

    conf_pivot = conf_df.groupby("prompt_id").apply(compute_conf).reset_index()
    # Small gap = model confused = high difficulty = high risk
    # Invert so high value = high risk
    conf_pivot["conf_signal"] = 1.0 - conf_pivot["proba_gap"]
    use_conf_signal = True
    print("Detection confidence signal loaded successfully.")
except Exception as e:
    print(f"Warning: could not load detection model confidence. Skipping. ({e})")

# ---- Extract intrinsic prompt features ----
# One row per prompt — use label==0 rows (correct responses) to get unique prompts
prompts_df = df[df["label"] == 0][["prompt_id", "prompt"]].copy().reset_index(drop=True)
print(f"Unique prompts: {len(prompts_df)}")

def factual_entity_density(text):
    doc = nlp(str(text))
    wc = len(str(text).split()) + 1
    return len(doc.ents) / wc

def temporal_sensitivity(text):
    temporal_words = [
        "today", "latest", "current", "now", "recently", "newest",
        "2023", "2024", "2025", "2026", "last year", "this year"
    ]
    return sum(1 for w in temporal_words if w in str(text).lower())

def factual_question_score(text):
    """WH-factual questions → high risk; opinion/procedural → low risk."""
    factual_starters = ["who", "what", "when", "where", "which"]
    opinion_starters = ["why", "how do you feel", "should", "do you think"]
    text_lower = str(text).lower().strip()
    factual = sum(1 for s in factual_starters if text_lower.startswith(s))
    opinion = sum(1 for s in opinion_starters if text_lower.startswith(s))
    return factual - opinion

def ambiguity_score(text):
    """Short prompts with few entities are more ambiguous."""
    wc  = len(str(text).split())
    ec  = len(nlp(str(text)).ents)
    if wc < 10:
        return 1.0
    elif wc < 20:
        return 0.6
    else:
        return max(0.0, 0.4 - ec * 0.05)

print("Extracting intrinsic prompt features...")
prompts_df["factual_density"]  = prompts_df["prompt"].apply(factual_entity_density)
prompts_df["temporal_score"]   = prompts_df["prompt"].apply(temporal_sensitivity)
prompts_df["factual_q_score"]  = prompts_df["prompt"].apply(factual_question_score)
prompts_df["ambiguity"]        = prompts_df["prompt"].apply(ambiguity_score)

# ---- Build composite risk score ----

def minmax_norm(series):
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - mn) / (mx - mn)

prompts_df["factual_density_n"] = minmax_norm(prompts_df["factual_density"])
prompts_df["temporal_n"]        = minmax_norm(prompts_df["temporal_score"])
prompts_df["factual_q_n"]       = minmax_norm(prompts_df["factual_q_score"])
prompts_df["ambiguity_n"]       = prompts_df["ambiguity"]  # already [0, 1]

if use_conf_signal:
    prompts_df = prompts_df.merge(
        conf_pivot[["prompt_id", "conf_signal"]], on="prompt_id", how="left"
    )
    prompts_df["conf_signal"] = prompts_df["conf_signal"].fillna(0.5)
    prompts_df["conf_signal_n"] = minmax_norm(prompts_df["conf_signal"])

    prompts_df["composite_risk_score"] = (
        0.35 * prompts_df["conf_signal_n"]
        + 0.25 * prompts_df["factual_density_n"]
        + 0.20 * prompts_df["temporal_n"]
        + 0.10 * prompts_df["factual_q_n"]
        + 0.10 * prompts_df["ambiguity_n"]
    )
else:
    # Fallback: equal-weight intrinsic features
    prompts_df["composite_risk_score"] = (
        0.40 * prompts_df["factual_density_n"]
        + 0.30 * prompts_df["temporal_n"]
        + 0.20 * prompts_df["factual_q_n"]
        + 0.10 * prompts_df["ambiguity_n"]
    )

# ---- Verify meaningful variance ----
score_std = prompts_df["composite_risk_score"].std()
print(f"\nComposite risk score stats:")
print(prompts_df["composite_risk_score"].describe())
if score_std < 0.01:
    print("WARNING: Score std is very low — labels may lack signal.")

# ---- Binary labeling via median split on composite score ----
# The composite score has real variance, so this split is now meaningful.
median_score = prompts_df["composite_risk_score"].median()
prompts_df["risk_label"] = (prompts_df["composite_risk_score"] >= median_score).astype(int)

print(f"\nMedian composite risk score: {median_score:.4f}")
print(f"Risk label distribution:\n{prompts_df['risk_label'].value_counts()}")

# ---- Save ----
output_df = prompts_df[["prompt_id", "prompt", "composite_risk_score", "risk_label"]]
output_df = output_df.sample(frac=1, random_state=42).reset_index(drop=True)
output_df.to_csv("data/processed/prompt_dataset.csv", index=False)
print(f"\nSaved to data/processed/prompt_dataset.csv")
print(output_df.head())
