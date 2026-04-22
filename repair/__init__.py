"""
repair/__init__.py

Package initialisation for Module 2: Context-Aware Prompt Repair System.

init_repair_system(app) is called once at Flask startup.  It:
  1. Creates the SQLite database and tables (idempotent).
  2. Loads (or creates) the FAISS vector index.
  3. Stores the shared heavy resources in app.config["REPAIR_RESOURCES"]
     so that repair_routes.py can access them without re-loading models.
"""

import config
from repair.context_memory   import init_db
from repair.context_retriever import load_or_create_index


def init_repair_system(app) -> dict:
    """Initialise Module 2 resources and wire them into *app*.

    Must be called after the Flask app object is created but before the
    first request is served.

    Returns the resources dict (also stored in app.config["REPAIR_RESOURCES"]).
    """
    # Lazy import to avoid loading heavy models until Flask starts
    from predictor import embedder, nlp

    # 1. Create SQLite tables (safe to call even if they already exist)
    init_db()

    # 2. Load or create the FAISS index
    faiss_index, faiss_meta = load_or_create_index(
        config.FAISS_INDEX_PATH,
        config.FAISS_META_PATH,
    )

    # 3. Store everything in app.config for access from blueprints
    resources = {
        "embedder":    embedder,
        "nlp":         nlp,
        "faiss_index": faiss_index,
        "faiss_meta":  faiss_meta,
    }
    app.config["REPAIR_RESOURCES"] = resources

    print("[repair] Module 2 initialised successfully.")
    return resources
