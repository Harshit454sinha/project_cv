"""
Flask REST API Routes
"""

from flask import Blueprint, jsonify, request, render_template, current_app


bp = Blueprint("api", __name__)


def get_recommender():
    return current_app.config["RECOMMENDER"]


# ── Pages ─────────────────────────────────────────────────────────────────────

@bp.route("/")
def index():
    return render_template("index.html")


# ── API Endpoints ─────────────────────────────────────────────────────────────

@bp.route("/api/recommend", methods=["GET"])
def recommend():
    """
    GET /api/recommend?medicine=<name>
    Returns cost-effective alternatives for the given medicine.
    """
    medicine = request.args.get("medicine", "").strip()
    if not medicine:
        return jsonify({"status": "error", "message": "medicine parameter is required"}), 400

    rec = get_recommender()
    result = rec.get_recommendations(medicine)
    return jsonify(result)


@bp.route("/api/search", methods=["GET"])
def search():
    """
    GET /api/search?q=<query>
    Autocomplete: returns matching medicine names.
    """
    q = request.args.get("q", "").strip()
    if len(q) < 2:
        return jsonify([])
    rec = get_recommender()
    results = rec.search_medicine(q)
    return jsonify(results)


@bp.route("/api/stats", methods=["GET"])
def stats():
    """GET /api/stats – dataset summary statistics."""
    rec = get_recommender()
    return jsonify(rec.get_stats())


@bp.route("/api/medicines", methods=["GET"])
def medicines():
    """GET /api/medicines?page=1&per_page=20 – paginated medicine list."""
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    rec = get_recommender()
    return jsonify(rec.get_all_medicines(page=page, per_page=per_page))


@bp.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "version": "1.0.0"})
