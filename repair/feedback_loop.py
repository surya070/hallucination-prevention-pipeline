"""
repair/feedback_loop.py

The central orchestrator for Module 2.

NEW FLOW
────────
run_repair_pipeline()
  1. Extract context  (context_extractor)
  2. Read user memory (context_memory + context_retriever)
  3. Persist this prompt
  4. Early exit if LOW risk
  5. Call triage_and_repair():
       • Gemini decides: REPAIR or CLARIFY
       • REPAIR  → re-score with Module 1; one extra pass if still high
       • CLARIFY → return questions immediately (outcome = needs_clarification)

run_repair_with_answers()  — called after user submits clarification answers
  1. Call repair_with_answers() with the Q&A pairs
  2. Re-score the result with Module 1
  3. One extra refinement pass if still MEDIUM/HIGH
  4. Persist best result and return
"""

import config
from predictor import predict, embedder, nlp

from repair.context_extractor import extract_context
from repair.context_memory    import get_or_create_user, save_context
from repair.context_retriever import add_prompt_to_index, retrieve_similar_prompts
from repair.repair_engine     import triage_and_repair, repair_with_answers, repair_prompt


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _rescore(prompt: str) -> tuple[float, str]:
    """Run Module 1 and return (score, level)."""
    return predict(prompt)


def _persist(user_id, prompt_text, faiss_index, faiss_meta):
    """Save context to SQLite + FAISS."""
    ctx = extract_context(prompt_text, nlp)
    save_context(user_id, prompt_text, ctx)
    emb = embedder.encode([prompt_text], convert_to_numpy=True)
    add_prompt_to_index(
        faiss_index, faiss_meta, emb,
        user_id, prompt_text, ctx,
        config.FAISS_INDEX_PATH, config.FAISS_META_PATH,
    )
    return ctx, emb


def _one_more_pass(prompt, context, retrieved, prefs):
    """Single extra repair attempt for cases where triage repair was not enough."""
    result = repair_prompt(prompt, context, retrieved, prefs)
    if result["success"] and result["repaired_prompt"].strip() != prompt.strip():
        return result["repaired_prompt"].strip(), result["strategy_used"]
    return prompt, None


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run_repair_pipeline(
    original_prompt: str,
    user_id:         str,
    initial_score:   float,
    initial_level:   str,
    faiss_index,
    faiss_meta:      list,
) -> dict:
    """Execute the triage-first repair pipeline.

    Returns a dict with keys:
      original_prompt, original_score, original_level,
      final_prompt, final_score, final_level,
      outcome, iterations, clarification_questions, context
    """

    # 1. Extract context
    context = extract_context(original_prompt, nlp)

    # 2. Read user memory
    user_prefs = get_or_create_user(user_id)
    prompt_emb = embedder.encode([original_prompt], convert_to_numpy=True)
    retrieved  = retrieve_similar_prompts(faiss_index, faiss_meta, prompt_emb, user_id)

    # 3. Persist original prompt
    save_context(user_id, original_prompt, context)
    add_prompt_to_index(
        faiss_index, faiss_meta, prompt_emb,
        user_id, original_prompt, context,
        config.FAISS_INDEX_PATH, config.FAISS_META_PATH,
    )

    # 4. Early exit for LOW risk
    if initial_level == "LOW":
        return _result(
            original_prompt, initial_score, initial_level,
            original_prompt, initial_score, initial_level,
            "no_repair_needed", [], [], context,
        )

    # Build base iteration record
    iterations = [{
        "iteration": 0,
        "prompt":    original_prompt,
        "score":     initial_score,
        "level":     initial_level,
        "strategy":  None,
        "action":    None,
    }]

    # 5. First Gemini call — triage
    triage = triage_and_repair(original_prompt, context, retrieved, user_prefs)

    # ── Branch A: Gemini failed (quota / network error) ───────────────────────
    if triage["action"] == "failed":
        return _result(
            original_prompt, initial_score, initial_level,
            original_prompt, initial_score, initial_level,
            "gemini_unavailable", iterations,
            [], context,
            error=triage.get("error"),
        )

    # ── Branch B: Gemini decided to CLARIFY ───────────────────────────────────
    if triage["action"] == "clarify":
        return _result(
            original_prompt, initial_score, initial_level,
            original_prompt, initial_score, initial_level,
            "needs_clarification", iterations,
            triage["questions"], context,
        )

    # ── Branch B: Gemini decided to REPAIR ────────────────────────────────────
    repaired_v1 = triage["repaired_prompt"].strip()
    score_v1, level_v1 = _rescore(repaired_v1)

    iterations.append({
        "iteration": 1,
        "prompt":    repaired_v1,
        "score":     score_v1,
        "level":     level_v1,
        "strategy":  "triage_repair",
        "action":    "repair",
    })

    best_prompt = repaired_v1
    best_score  = score_v1
    best_level  = level_v1

    # One extra refinement pass if still MEDIUM/HIGH
    if score_v1 >= config.REPAIR_TARGET_SCORE:
        refined, strat = _one_more_pass(repaired_v1, context, retrieved, user_prefs)
        if refined != repaired_v1:
            score_v2, level_v2 = _rescore(refined)
            iterations.append({
                "iteration": 2,
                "prompt":    refined,
                "score":     score_v2,
                "level":     level_v2,
                "strategy":  strat,
                "action":    "refine",
            })
            if score_v2 < best_score:
                best_prompt, best_score, best_level = refined, score_v2, level_v2

    # Determine outcome
    if best_score < config.REPAIR_TARGET_SCORE:
        outcome = "repaired"
    else:
        outcome = "partially_repaired"

    # Persist best result
    if best_prompt != original_prompt:
        _persist(user_id, best_prompt, faiss_index, faiss_meta)

    return _result(
        original_prompt, initial_score, initial_level,
        best_prompt, best_score, best_level,
        outcome, iterations, [], context,
    )


# ── Answers pipeline ───────────────────────────────────────────────────────────

def run_repair_with_answers(
    original_prompt: str,
    user_id:         str,
    answers:         list[dict],
    faiss_index,
    faiss_meta:      list,
) -> dict:
    """Produce a repaired prompt using the user's clarification answers.

    Called from the /clarify endpoint after answers have been saved to memory.

    Returns same schema as run_repair_pipeline().
    """

    # 1. Extract context (of the original prompt)
    context = extract_context(original_prompt, nlp)

    # 2. Read user memory (now enriched with clarification answers)
    user_prefs = get_or_create_user(user_id)
    prompt_emb = embedder.encode([original_prompt], convert_to_numpy=True)
    retrieved  = retrieve_similar_prompts(faiss_index, faiss_meta, prompt_emb, user_id)

    # 3. Score original for the record
    initial_score, initial_level = _rescore(original_prompt)

    iterations = [{
        "iteration": 0,
        "prompt":    original_prompt,
        "score":     initial_score,
        "level":     initial_level,
        "strategy":  None,
        "action":    "original",
    }]

    # 4. Gemini repair grounded in answers
    repair_result = repair_with_answers(
        original_prompt, answers, context, retrieved, user_prefs
    )

    if not repair_result["success"]:
        return _result(
            original_prompt, initial_score, initial_level,
            original_prompt, initial_score, initial_level,
            "needs_clarification", iterations,
            ["Could not repair even with answers. Please try rephrasing your prompt."],
            context,
        )

    repaired = repair_result["repaired_prompt"].strip()
    score_v1, level_v1 = _rescore(repaired)

    iterations.append({
        "iteration": 1,
        "prompt":    repaired,
        "score":     score_v1,
        "level":     level_v1,
        "strategy":  "answer_grounded_repair",
        "action":    "repair",
    })

    best_prompt, best_score, best_level = repaired, score_v1, level_v1

    # One extra refinement pass if still MEDIUM/HIGH
    if score_v1 >= config.REPAIR_TARGET_SCORE:
        refined, strat = _one_more_pass(repaired, context, retrieved, user_prefs)
        if refined != repaired:
            score_v2, level_v2 = _rescore(refined)
            iterations.append({
                "iteration": 2,
                "prompt":    refined,
                "score":     score_v2,
                "level":     level_v2,
                "strategy":  strat,
                "action":    "refine",
            })
            if score_v2 < best_score:
                best_prompt, best_score, best_level = refined, score_v2, level_v2

    outcome = "repaired" if best_score < config.REPAIR_TARGET_SCORE else "partially_repaired"

    # Persist best result
    _persist(user_id, best_prompt, faiss_index, faiss_meta)

    return _result(
        original_prompt, initial_score, initial_level,
        best_prompt, best_score, best_level,
        outcome, iterations, [], context,
    )


# ── Result builder ─────────────────────────────────────────────────────────────

def _result(
    orig_prompt, orig_score, orig_level,
    final_prompt, final_score, final_level,
    outcome, iterations, clarification_questions, context,
    error=None,
) -> dict:
    return {
        "original_prompt":         orig_prompt,
        "original_score":          orig_score,
        "original_level":          orig_level,
        "final_prompt":            final_prompt,
        "final_score":             final_score,
        "final_level":             final_level,
        "outcome":                 outcome,
        "iterations":              iterations,
        "clarification_questions": clarification_questions,
        "context":                 context,
        "error":                   error,
    }
