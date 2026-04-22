"""
repair/repair_engine.py

Gemini-powered prompt repair with intelligent triage.

NEW FLOW (two-call design):
───────────────────────────
  Call 1 — triage_and_repair()
    Gemini reads the prompt + context and decides:
      • REPAIR   → it has enough context; returns the rewritten prompt immediately
      • CLARIFY  → it needs more information; returns 1-3 targeted questions

  Call 2 — repair_with_answers()   (only reached after CLARIFY)
    User answers are sent back to Gemini together with the original prompt.
    Gemini now produces the repaired prompt grounded in those answers.

Legacy helper kept for optional extra refinement passes:
  repair_prompt()  →  plain rewrite without triage
"""

import json
import re

import config

# ── Gemini client singleton ────────────────────────────────────────────────────
_gemini_client = None


def _get_gemini_model():
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client
    if not config.GEMINI_API_KEY:
        return None
    try:
        from google import genai
        _gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
        return _gemini_client
    except Exception as e:
        print(f"[repair_engine] Gemini init failed: {e}")
        return None


def _call_gemini(prompt_text: str) -> tuple[str | None, str | None]:
    """Call Gemini and return (response_text, error_message).

    Returns (text, None) on success, (None, error_str) on failure.
    """
    client = _get_gemini_model()
    if client is None:
        return None, "Gemini client could not be initialised. Check GEMINI_API_KEY."
    try:
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL_NAME,
            contents=prompt_text,
        )
        return resp.text.strip(), None
    except Exception as e:
        err = str(e)
        print(f"[repair_engine] Gemini call failed: {err}")
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            return None, "Gemini API quota exhausted. Please wait and try again later."
        return None, f"Gemini error: {err[:120]}"


# ── Context string helpers ─────────────────────────────────────────────────────

def _build_context_block(context: dict, retrieved: list[dict], prefs: dict) -> str:
    domains_str  = ", ".join(context.get("domains",   [])) or "Unknown"
    entities_str = ", ".join(context.get("entities",  [])) or "None detected"
    task_str     = context.get("task_type", "general")
    signals_str  = ", ".join(context.get("risk_signals", [])) or "none"
    prefs_str    = json.dumps(prefs) if prefs else "{}"

    if retrieved:
        past = "\n".join(f"  - {r['prompt_text'][:150]}" for r in retrieved)
    else:
        past = "  No prior history available."

    return (
        f"Domains of interest: {domains_str}\n"
        f"Previously discussed entities: {entities_str}\n"
        f"Task type: {task_str}\n"
        f"Detected risk signals: {signals_str}\n"
        f"User preferences: {prefs_str}\n"
        f"Similar past prompts from this user:\n{past}"
    )


# ── Response parsers ───────────────────────────────────────────────────────────

def _parse_triage_response(raw: str) -> dict:
    """Parse Gemini's triage response.

    Expected formats:
      REPAIR
      <rewritten prompt text>

    or:
      CLARIFY
      1. <question one>
      2. <question two>
    """
    lines = [l for l in raw.splitlines() if l.strip()]
    if not lines:
        return {"action": "unknown"}

    decision = lines[0].strip().upper()

    if decision.startswith("REPAIR"):
        # Everything after the first line is the repaired prompt
        repaired = "\n".join(lines[1:]).strip()
        # Handle edge case: Gemini puts prompt on the same line as REPAIR:
        if not repaired and ":" in lines[0]:
            repaired = lines[0].split(":", 1)[1].strip()
        if repaired:
            return {"action": "repair", "repaired_prompt": repaired}

    if decision.startswith("CLARIFY"):
        # Parse numbered questions from subsequent lines
        questions = re.findall(r"^\s*\d+[\.\)]\s*(.+)", raw, re.MULTILINE)
        questions = [q.strip() for q in questions if len(q.strip()) > 5]
        if questions:
            return {"action": "clarify", "questions": questions[:3]}

    # Gemini ignored the format — treat whole response as a direct repair
    if len(raw) < 600:
        return {"action": "repair", "repaired_prompt": raw}

    return {"action": "unknown"}


# ── Public API ─────────────────────────────────────────────────────────────────

def triage_and_repair(
    original_prompt:   str,
    context:           dict,
    retrieved_context: list[dict],
    user_preferences:  dict,
) -> dict:
    """First Gemini call: decide whether to repair directly or ask questions.

    Returns
    -------
    {
        "action":          "repair" | "clarify" | "failed",
        "repaired_prompt": str | None,   # present when action == "repair"
        "questions":       list[str],    # present when action == "clarify"
        "error":           str | None,
    }
    """
    ctx_block = _build_context_block(context, retrieved_context, user_preferences)

    prompt_text = f"""You are a prompt safety expert helping improve user queries for AI systems.

A user submitted the following prompt that has been flagged as high hallucination risk.
Your job is to EITHER fix it directly OR ask the user for the missing information you need.

=== ORIGINAL PROMPT ===
{original_prompt}

=== CONTEXT ABOUT THIS USER ===
{ctx_block}

=== YOUR TASK ===
Read the prompt carefully. Make ONE of these two decisions:

DECISION A — You have enough context to rewrite the prompt clearly.
Respond EXACTLY like this (first line must be the word REPAIR):
REPAIR
<your rewritten, specific, unambiguous version of the prompt>

DECISION B — You do NOT have enough information to rewrite it accurately.
Ask the user 1 to 3 short, specific questions that would give you what you need.
Respond EXACTLY like this (first line must be the word CLARIFY):
CLARIFY
1. <question one>
2. <question two>
3. <question three — optional>

Rules:
- Output ONLY the chosen format above. No explanations, no preamble.
- Choose CLARIFY only when you genuinely cannot make a good rewrite without more info.
- When rewriting (REPAIR), make the prompt specific: add entities, timeframes, or context as needed."""

    raw, err = _call_gemini(prompt_text)
    if raw is None:
        return {
            "action":          "failed",
            "repaired_prompt": None,
            "questions":       [],
            "error":           err,
        }

    parsed = _parse_triage_response(raw)

    if parsed["action"] == "repair":
        repaired = parsed["repaired_prompt"]
        # Trim if Gemini over-generates
        if len(repaired) > 800:
            repaired = repaired[:800].rsplit(".", 1)[0] + "."
        return {
            "action":          "repair",
            "repaired_prompt": repaired,
            "questions":       [],
            "error":           None,
        }

    if parsed["action"] == "clarify":
        return {
            "action":          "clarify",
            "repaired_prompt": None,
            "questions":       parsed["questions"],
            "error":           None,
        }

    # Couldn't parse — fall back to clarification questions
    return {
        "action":          "clarify",
        "repaired_prompt": None,
        "questions":       _fallback_questions(context.get("risk_signals", [])),
        "error":           f"Could not parse Gemini response: {raw[:120]}",
    }


def repair_with_answers(
    original_prompt:   str,
    answers:           list[dict],   # [{"question": "...", "answer": "..."}, ...]
    context:           dict,
    retrieved_context: list[dict],
    user_preferences:  dict,
) -> dict:
    """Second Gemini call: rewrite the prompt using the user's clarification answers.

    Returns
    -------
    {
        "repaired_prompt": str,
        "success":         bool,
        "error":           str | None,
    }
    """
    ctx_block = _build_context_block(context, retrieved_context, user_preferences)

    qa_block = "\n".join(
        f"Q: {a.get('question', '').strip()}\nA: {a.get('answer', '').strip()}"
        for a in answers
        if a.get("question") and a.get("answer")
    ) or "  (no answers provided)"

    prompt_text = f"""You are a prompt engineering assistant.

A user submitted a vague prompt. They were asked clarification questions and provided the following answers.
Use their answers to rewrite the original prompt so it is specific, clear, and unambiguous.

=== ORIGINAL PROMPT ===
{original_prompt}

=== CLARIFICATION Q&A ===
{qa_block}

=== USER CONTEXT ===
{ctx_block}

=== INSTRUCTIONS ===
Write the improved prompt using the information from the Q&A above.
Return ONLY the rewritten prompt. No explanations, no labels, no extra text."""

    raw, err = _call_gemini(prompt_text)
    if not raw:
        return {
            "repaired_prompt": original_prompt,
            "success":         False,
            "error":           err,
        }

    repaired = raw.strip()
    if len(repaired) > 800:
        repaired = repaired[:800].rsplit(".", 1)[0] + "."

    return {
        "repaired_prompt": repaired,
        "success":         True,
        "error":           None,
    }


def repair_prompt(
    original_prompt:   str,
    context:           dict,
    retrieved_context: list[dict],
    user_preferences:  dict,
) -> dict:
    """Plain repair call — no triage. Used for extra refinement passes.

    Returns
    -------
    {"repaired_prompt": str, "strategy_used": str, "success": bool, "error": str|None}
    """
    strategy  = _select_strategy(context.get("risk_signals", []))
    ctx_block = _build_context_block(context, retrieved_context, user_preferences)

    prompt_text = f"""You are a prompt engineering assistant. Rewrite the user's question to be specific, clear, and less likely to cause an AI to produce incorrect information.

=== ORIGINAL PROMPT ===
{original_prompt}

=== USER CONTEXT ===
{ctx_block}

=== REPAIR STRATEGY ===
{_STRATEGY_INSTRUCTIONS[strategy]}

=== OUTPUT FORMAT ===
Return ONLY the rewritten prompt. No explanations. No extra text."""

    raw, err = _call_gemini(prompt_text)
    if not raw:
        return {"repaired_prompt": original_prompt, "strategy_used": strategy, "success": False, "error": err}

    repaired = raw.strip()
    if len(repaired) > 800:
        repaired = repaired[:800].rsplit(".", 1)[0] + "."

    return {"repaired_prompt": repaired, "strategy_used": strategy, "success": True, "error": None}


# ── Internal helpers ───────────────────────────────────────────────────────────

_STRATEGY_INSTRUCTIONS = {
    "add_timeframe":        "The prompt lacks a timeframe. Add an explicit year or period.",
    "add_specificity":      "The prompt is too vague. Add specific entity names, locations, or subjects.",
    "decompose_complexity": "The prompt has multiple steps. Break it into 2–3 numbered sub-questions.",
    "add_entity_context":   "The prompt mentions ambiguous entities. Add brief clarifying context for each.",
    "general_clarify":      "Rewrite the prompt to be more specific and precise.",
}

_FALLBACK_QUESTIONS_MAP = {
    "temporal":      "What time period are you asking about?",
    "ambiguity":     "Can you provide more specific details about what you are looking for?",
    "complexity":    "Which aspect of this topic do you want to focus on first?",
    "entity_rarity": "Could you clarify which specific entity or subject you are referring to?",
}

def _select_strategy(risk_signals: list[str]) -> str:
    for sig, strat in [
        ("temporal",      "add_timeframe"),
        ("ambiguity",     "add_specificity"),
        ("complexity",    "decompose_complexity"),
        ("entity_rarity", "add_entity_context"),
    ]:
        if sig in risk_signals:
            return strat
    return "general_clarify"


def _fallback_questions(risk_signals: list[str]) -> list[str]:
    qs = [_FALLBACK_QUESTIONS_MAP[s] for s in risk_signals if s in _FALLBACK_QUESTIONS_MAP]
    return qs or ["Could you add more detail to help answer your question accurately?"]
