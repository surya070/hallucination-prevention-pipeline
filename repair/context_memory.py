"""
repair/context_memory.py

Persistent per-user context storage backed by SQLite (Python stdlib).
Three tables:
  users            — user_id + JSON preferences blob
  context_entries  — per-prompt extracted context (domains, entities, …)
  clarifications   — Q&A pairs collected from the user
"""

import json
import os
import sqlite3
from datetime import datetime

import config


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    """Open a new connection to the SQLite database."""
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# ── Public API ────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create tables and the directory tree if they do not exist yet.

    Safe to call multiple times (CREATE TABLE IF NOT EXISTS).
    """
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)

    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id     TEXT PRIMARY KEY,
                created_at  TEXT DEFAULT (datetime('now')),
                preferences TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS context_entries (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                domains     TEXT DEFAULT '[]',
                entities    TEXT DEFAULT '[]',
                task_type   TEXT DEFAULT '',
                time_refs   TEXT DEFAULT '[]',
                created_at  TEXT DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS clarifications (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                question    TEXT NOT NULL,
                answer      TEXT NOT NULL,
                created_at  TEXT DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );
        """)
        conn.commit()
    finally:
        conn.close()


def get_or_create_user(user_id: str) -> dict:
    """Return the preferences dict for *user_id*, creating the row if absent."""
    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT preferences FROM users WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        if row is None:
            cur.execute(
                "INSERT OR IGNORE INTO users (user_id) VALUES (?)", (user_id,)
            )
            conn.commit()
            return {}
        return json.loads(row["preferences"] or "{}")
    finally:
        conn.close()


def save_context(user_id: str, prompt_text: str, context_dict: dict) -> int:
    """Insert one row into *context_entries* and return its new row id."""
    # Ensure user row exists
    get_or_create_user(user_id)

    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO context_entries
                (user_id, prompt_text, domains, entities, task_type, time_refs)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                prompt_text,
                json.dumps(context_dict.get("domains",     [])),
                json.dumps(context_dict.get("entities",    [])),
                context_dict.get("task_type", ""),
                json.dumps(context_dict.get("time_refs",   [])),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_context(user_id: str) -> dict:
    """Return an aggregated context summary for *user_id*.

    Includes:
      - all unique domains seen
      - all unique entities seen
      - last 5 prompt texts
      - all clarification Q&A pairs
    """
    conn = _get_conn()
    try:
        cur = conn.cursor()

        # Aggregate domains and entities across all entries
        cur.execute(
            "SELECT domains, entities FROM context_entries WHERE user_id = ?",
            (user_id,),
        )
        rows = cur.fetchall()

        all_domains:  set[str] = set()
        all_entities: set[str] = set()
        for row in rows:
            all_domains.update(json.loads(row["domains"]  or "[]"))
            all_entities.update(json.loads(row["entities"] or "[]"))

        # Last 5 prompts (most recent first)
        cur.execute(
            """
            SELECT prompt_text FROM context_entries
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (user_id,),
        )
        recent_prompts = [r["prompt_text"] for r in cur.fetchall()]

        # All clarification answers
        cur.execute(
            "SELECT question, answer FROM clarifications WHERE user_id = ?",
            (user_id,),
        )
        clarifications = [
            {"question": r["question"], "answer": r["answer"]}
            for r in cur.fetchall()
        ]

        return {
            "domains":        sorted(all_domains),
            "entities":       sorted(all_entities),
            "recent_prompts": recent_prompts,
            "clarifications": clarifications,
        }
    finally:
        conn.close()


def save_clarification(
    user_id: str, prompt_text: str, question: str, answer: str
) -> None:
    """Persist one clarification Q&A pair."""
    get_or_create_user(user_id)

    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO clarifications (user_id, prompt_text, question, answer)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, prompt_text, question, answer),
        )
        conn.commit()
    finally:
        conn.close()


def clear_memory(user_id: str) -> None:
    """Delete all context entries, clarifications, and preferences for *user_id*."""
    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM context_entries WHERE user_id = ?", (user_id,))
        cur.execute("DELETE FROM clarifications WHERE user_id = ?", (user_id,))
        cur.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        conn.commit()
    finally:
        conn.close()


def update_preferences(user_id: str, new_prefs: dict) -> None:
    """Merge *new_prefs* into the existing JSON preferences blob."""
    existing = get_or_create_user(user_id)
    existing.update(new_prefs)

    conn = _get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE users SET preferences = ? WHERE user_id = ?",
            (json.dumps(existing), user_id),
        )
        conn.commit()
    finally:
        conn.close()
