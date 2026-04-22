"""
repair/clarification_agent.py

Uses Gemini to generate targeted clarification questions when the repair
engine cannot reduce the hallucination risk below the threshold.

Hard-coded fallback questions are returned when Gemini is unavailable or
returns an unusable response.
"""

import re

import config

# ── Hard-coded fallbacks ──────────────────────────────────────────────────────
_FALLBACK_QUESTIONS: dict[str, str] = {
    "temporal":      "What time period are you asking about?",
    "ambiguity":     "Can you provide more specific details about what you are looking for?",
    "complexity":    "Which aspect of this topic do you want to focus on first?",
    "entity_rarity": "Could you clarify which specific entity or subject you are referring to?",
}
_DEFAULT_FALLBACK = "Could you add more detail to help answer your question accurately?"

# ── Gemini initialisation (re-uses repair_engine's singleton) ─────────────────

def _get_gemini_model():
    # Lazy import to avoid circular dependencies
    from repair.repair_engine import _get_gemini_model as _get
    return _get()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _describe_risk_signals(risk_signals: list[str]) -> str:
    descriptions = {
        "ambiguity":     "The prompt is too vague — it lacks specific entities or details.",
        "temporal":      "The prompt asks about time-sensitive information without a timeframe.",
        "complexity":    "The prompt combines multiple complex reasoning steps.",
        "entity_rarity": "The prompt references entities that are uncommon or ambiguous.",
    }
    lines = [descriptions.get(s, s) for s in risk_signals]
    return "\n".join(f"  - {l}" for l in lines) if lines else "  - The prompt is unclear."


def _parse_numbered_list(text: str) -> list[str]:
    """Extract lines that look like '1. question', '2. question', etc."""
    lines = re.findall(r"^\s*\d+[\.\)]\s*(.+)", text, re.MULTILINE)
    return [l.strip() for l in lines if l.strip()]


# ── Public API ────────────────────────────────────────────────────────────────

def generate_clarification_questions(
    original_prompt: str,
    context:         dict,
    risk_signals:    list[str],
) -> list[str]:
    """Return 1–3 targeted questions that, when answered, would de-risk the prompt.

    Falls back to hard-coded questions if Gemini is unavailable or returns
    an unusable response.
    """
    gemini = _get_gemini_model()

    if gemini is not None:
        risk_desc = _describe_risk_signals(risk_signals)
        gemini_prompt = f"""A user submitted a question that is too vague or unclear for an AI to answer accurately without guessing.

=== ORIGINAL PROMPT ===
{original_prompt}

=== DETECTED ISSUES ===
{risk_desc}

=== TASK ===
Generate exactly 1 to 3 short, specific questions that, when answered by the user, would provide enough information to rewrite the prompt unambiguously.

Return ONLY the questions as a numbered list. No explanations, no preamble, no extra text."""

        try:
            import config as _config
            response  = gemini.models.generate_content(
                            model=_config.GEMINI_MODEL_NAME,
                            contents=gemini_prompt,
                        )
            raw_text  = response.text.strip()
            questions = _parse_numbered_list(raw_text)

            # Sanity check: at least one non-trivial question
            if questions and all(len(q) > 5 for q in questions):
                return questions[:3]
        except Exception as e:
            print(f"[clarification_agent] Gemini call failed: {e}")

    # ── Fallback ──────────────────────────────────────────────────────────────
    fallback_qs = []
    for signal in risk_signals:
        q = _FALLBACK_QUESTIONS.get(signal)
        if q and q not in fallback_qs:
            fallback_qs.append(q)

    return fallback_qs if fallback_qs else [_DEFAULT_FALLBACK]
