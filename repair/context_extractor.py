"""
repair/context_extractor.py

Extracts structured context from a prompt using the spaCy model that is
already loaded in predictor.py.  No additional models are required.

Returns a dict used by:
  - context_memory.py  (persisting to SQLite)
  - repair_engine.py   (building the Gemini repair prompt)
  - feedback_loop.py   (driving strategy selection)
"""

import re
import nltk

# ── Domain keyword → domain label mapping ────────────────────────────────────
_KEYWORD_DOMAINS = {
    "Machine Learning / NLP": [
        "machine learning", "deep learning", "neural network", "transformer",
        "bert", "gpt", "llm", "nlp", "natural language", "embedding",
        "attention", "fine-tuning", "classification", "regression",
        "reinforcement learning",
    ],
    "Economics / Finance": [
        "economy", "gdp", "inflation", "stock", "market", "finance",
        "investment", "recession", "currency", "trade", "monetary", "fiscal",
        "budget", "interest rate",
    ],
    "Biology / Medicine": [
        "protein", "dna", "rna", "gene", "cell", "clinical", "vaccine",
        "disease", "cancer", "virus", "bacteria", "treatment", "drug",
        "diagnosis", "symptom", "pandemic",
    ],
    "Physics / Science": [
        "quantum", "relativity", "particle", "atom", "electron", "photon",
        "gravity", "thermodynamics", "nuclear", "chemistry", "molecule",
        "periodic table",
    ],
    "History / Politics": [
        "war", "revolution", "president", "prime minister", "government",
        "parliament", "election", "treaty", "constitution", "empire",
        "colonial", "independence", "democracy",
    ],
    "Technology": [
        "software", "hardware", "computer", "internet", "algorithm",
        "programming", "code", "database", "cloud", "api", "blockchain",
        "cryptocurrency", "cybersecurity", "operating system",
    ],
    "Geography / Culture": [
        "country", "city", "continent", "language", "religion", "culture",
        "population", "capital", "border", "climate", "geography",
    ],
}

# spaCy NER label → domain hint (secondary signal)
_NER_DOMAIN_HINTS = {
    "PERSON":    "History / Politics",
    "ORG":       "History / Politics",
    "GPE":       "Geography / Culture",
    "NORP":      "History / Politics",
    "PRODUCT":   "Technology",
    "WORK_OF_ART": "Technology",
    "EVENT":     "History / Politics",
    "LAW":       "History / Politics",
    "MONEY":     "Economics / Finance",
    "PERCENT":   "Economics / Finance",
    "DATE":      None,   # temporal — handled elsewhere
    "TIME":      None,
}

# Temporal keywords that flag time-sensitive prompts
_TEMPORAL_KEYWORDS = [
    "today", "yesterday", "now", "currently", "current", "latest",
    "recent", "recently", "this year", "last year", "upcoming",
    "2020", "2021", "2022", "2023", "2024", "2025", "2026",
]

# Connector words (used in complexity score)
_CONNECTORS = ["and", "or", "but", "because", "while", "although",
               "however", "therefore", "thus"]


def _infer_domains(prompt_lower: str, ner_labels: list[str]) -> list[str]:
    """Return a deduplicated list of domain strings for this prompt."""
    found = set()

    # Keyword matching (highest signal)
    for domain, keywords in _KEYWORD_DOMAINS.items():
        if any(kw in prompt_lower for kw in keywords):
            found.add(domain)

    # NER label hints (secondary signal)
    for label in ner_labels:
        hint = _NER_DOMAIN_HINTS.get(label)
        if hint:
            found.add(hint)

    return list(found) if found else ["General"]


def _infer_task_type(prompt_lower: str) -> str:
    """Return one of: explanation | comparison | factual_lookup | how_to | general."""
    if any(prompt_lower.startswith(w) for w in
           ["explain", "describe", "what is", "what are", "define"]):
        return "explanation"
    if any(w in prompt_lower for w in
           ["compare", "difference between", "vs", "versus", "contrast"]):
        return "comparison"
    if any(w in prompt_lower for w in ["how to", "how do i", "steps to", "guide to"]):
        return "how_to"
    if re.search(r"\b(who|when|where|which|how many|how much)\b", prompt_lower):
        return "factual_lookup"
    if "?" in prompt_lower:
        return "factual_lookup"
    return "general"


def _detect_risk_signals(prompt_lower: str, word_count: int,
                         entity_count: int, sentence_count: int,
                         domains: list[str]) -> list[str]:
    """Return a list of risk signal strings that will guide the repair strategy."""
    signals = []

    # Ambiguity: too short or no recognised entities
    if word_count < 6 or entity_count == 0:
        signals.append("ambiguity")

    # Temporal sensitivity
    if any(kw in prompt_lower for kw in _TEMPORAL_KEYWORDS):
        signals.append("temporal")

    # Reasoning complexity: multi-sentence with lots of connectors
    connector_count = sum(prompt_lower.count(c) for c in _CONNECTORS)
    if sentence_count > 1 and connector_count > 3:
        signals.append("complexity")

    # Entity rarity: entities present but no domain matched
    if entity_count > 0 and domains == ["General"]:
        signals.append("entity_rarity")

    return signals


def extract_context(prompt_text: str, nlp_model) -> dict:
    """Parse *prompt_text* with *nlp_model* (spaCy) and return a context dict.

    Returns
    -------
    {
        "entities":     list[str],   # Named entity texts
        "domains":      list[str],   # Inferred subject domains
        "task_type":    str,         # explanation | comparison | factual_lookup | how_to | general
        "time_refs":    list[str],   # Temporal keywords found
        "risk_signals": list[str],   # Detected risk types (drives repair strategy)
    }
    """
    prompt_text  = str(prompt_text).strip()
    prompt_lower = prompt_text.lower()

    doc = nlp_model(prompt_text)

    # Basic counts
    words          = prompt_text.split()
    word_count     = len(words)
    sentence_count = len(nltk.sent_tokenize(prompt_text))

    # Named entities
    entities  = [ent.text for ent in doc.ents]
    ner_labels = [ent.label_ for ent in doc.ents]

    # Time references
    time_refs = [kw for kw in _TEMPORAL_KEYWORDS if kw in prompt_lower]

    # Derived fields
    domains     = _infer_domains(prompt_lower, ner_labels)
    task_type   = _infer_task_type(prompt_lower)
    risk_signals = _detect_risk_signals(
        prompt_lower, word_count, len(entities), sentence_count, domains
    )

    return {
        "entities":     entities,
        "domains":      domains,
        "task_type":    task_type,
        "time_refs":    time_refs,
        "risk_signals": risk_signals,
    }
