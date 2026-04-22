"""
repair/repair_routes.py

Flask Blueprint — two endpoints:

  POST /repair   → Runs triage: Gemini either repairs directly OR returns questions
  POST /clarify  → User submits answers; Gemini repairs using those answers
"""

from flask import Blueprint, current_app, jsonify, request

from predictor import predict
from repair.context_memory import clear_memory, save_clarification, update_preferences
from repair.feedback_loop  import run_repair_pipeline, run_repair_with_answers

repair_bp = Blueprint("repair", __name__)


def _resources() -> dict:
    return current_app.config["REPAIR_RESOURCES"]


# ── POST /repair ──────────────────────────────────────────────────────────────

@repair_bp.route("/repair", methods=["POST"])
def repair_route():
    """
    Request JSON
    ────────────
    { "prompt": "Tell me about the president", "user_id": "user_abc" }

    Response JSON
    ─────────────
    {
      "original_prompt":         str,
      "original_score":          float,
      "original_level":          str,
      "final_prompt":            str,
      "final_score":             float,
      "final_level":             str,
      "outcome":                 "repaired" | "partially_repaired"
                                 | "needs_clarification" | "no_repair_needed",
      "iterations":              [ {iteration, prompt, score, level, strategy, action} ],
      "clarification_questions": list[str],   # non-empty only when needs_clarification
      "context":                 { entities, domains, task_type, risk_signals }
    }
    """
    data    = request.get_json(silent=True) or {}
    prompt  = (data.get("prompt")  or "").strip()
    user_id = (data.get("user_id") or "anonymous").strip() or "anonymous"

    if not prompt:
        return jsonify({"error": "Please provide a non-empty prompt."}), 400

    initial_score, initial_level = predict(prompt)
    r = _resources()

    result = run_repair_pipeline(
        original_prompt = prompt,
        user_id         = user_id,
        initial_score   = initial_score,
        initial_level   = initial_level,
        faiss_index     = r["faiss_index"],
        faiss_meta      = r["faiss_meta"],
    )
    return jsonify(result)


# ── POST /clarify ─────────────────────────────────────────────────────────────

@repair_bp.route("/clarify", methods=["POST"])
def clarify_route():
    """
    Request JSON
    ────────────
    {
      "prompt":  "Tell me about the president",
      "user_id": "user_abc",
      "answers": [
          { "question": "Which country's president?", "answer": "India" },
          { "question": "Current role or historical?", "answer": "current" }
      ]
    }

    Response JSON  →  same schema as /repair
    """
    data    = request.get_json(silent=True) or {}
    prompt  = (data.get("prompt")  or "").strip()
    user_id = (data.get("user_id") or "anonymous").strip() or "anonymous"
    answers = data.get("answers", [])

    if not prompt:
        return jsonify({"error": "Please provide a non-empty prompt."}), 400

    # Persist each Q&A answer to memory before calling Gemini
    for pair in answers:
        question = (pair.get("question") or "").strip()
        answer   = (pair.get("answer")   or "").strip()
        if question and answer:
            save_clarification(user_id, prompt, question, answer)
            _infer_preferences(user_id, answer)

    r = _resources()
    result = run_repair_with_answers(
        original_prompt = prompt,
        user_id         = user_id,
        answers         = answers,
        faiss_index     = r["faiss_index"],
        faiss_meta      = r["faiss_meta"],
    )
    return jsonify(result)


# ── DELETE /clear-memory ──────────────────────────────────────────────────────

@repair_bp.route("/clear-memory", methods=["DELETE"])
def clear_memory_route():
    """
    Request JSON
    ────────────
    { "user_id": "user_abc" }

    Response JSON
    ─────────────
    { "status": "ok", "user_id": "user_abc" }
    """
    data    = request.get_json(silent=True) or {}
    user_id = (data.get("user_id") or "anonymous").strip() or "anonymous"
    clear_memory(user_id)
    return jsonify({"status": "ok", "user_id": user_id})


# ── Preference inference ──────────────────────────────────────────────────────

_COUNTRY_KEYWORDS = [
    "india", "usa", "united states", "uk", "united kingdom", "china",
    "russia", "france", "germany", "japan", "brazil", "australia",
    "canada", "pakistan", "bangladesh",
]

def _infer_preferences(user_id: str, answer: str) -> None:
    """Detect persistent preferences from an answer and store them."""
    low = answer.lower()
    for country in _COUNTRY_KEYWORDS:
        if country in low:
            update_preferences(user_id, {"country": answer.strip()})
            return
