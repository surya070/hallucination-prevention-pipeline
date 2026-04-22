from flask import Flask, render_template, request, jsonify

# predictor.py holds extract_features() / predict() and loads all heavy models.
# Importing here makes them available at startup without re-loading.
from predictor import predict

from repair import init_repair_system
from repair.repair_routes import repair_bp

app = Flask(__name__)

# ── Module 2: initialise context memory + FAISS index ─────────────────────────
init_repair_system(app)

# ── Register Module 2 blueprint  (/repair, /clarify) ─────────────────────────
app.register_blueprint(repair_bp)


# ── Module 1: existing endpoint (unchanged behaviour) ────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    prompt = request.json.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "Please enter a prompt."}), 400

    score, level = predict(prompt)
    return jsonify({"score": score, "level": level})


if __name__ == "__main__":
    app.run(debug=True)
