"""
Unit & Integration Tests for Medicine Recommendation System
Run: python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from app import create_app
from app.recommender import MedicineRecommender, normalize_composition


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def app():
    app = create_app()
    app.config["TESTING"] = True
    return app


@pytest.fixture(scope="session")
def client(app):
    return app.test_client()


@pytest.fixture(scope="session")
def rec():
    return MedicineRecommender()


# ─── Recommender Unit Tests ───────────────────────────────────────────────────

class TestNormalization:
    def test_lowercase(self):
        assert normalize_composition("Paracetamol 500MG") == "paracetamol 500mg"

    def test_plus_to_space(self):
        result = normalize_composition("Amoxicillin 250mg + Clavulanate 125mg")
        assert "+" not in result

    def test_strip(self):
        assert normalize_composition("  Ibuprofen 400mg  ") == "ibuprofen 400mg"


class TestRecommender:
    def test_dataset_loaded(self, rec):
        assert rec.df is not None
        assert len(rec.df) > 100

    def test_model_built(self, rec):
        assert rec.vectorizer is not None
        assert rec.tfidf_matrix is not None

    def test_search_returns_list(self, rec):
        results = rec.search_medicine("sun")
        assert isinstance(results, list)

    def test_search_min_length(self, rec):
        results = rec.search_medicine("s")  # too short
        assert isinstance(results, list)

    def test_exact_medicine_found(self, rec):
        # Pick first medicine name from dataset
        first_name = rec.df["medicine_name"].iloc[0]
        result = rec.get_recommendations(first_name)
        assert result["status"] in ("success", "no_alternatives")

    def test_not_found_status(self, rec):
        result = rec.get_recommendations("XYZXYZXYZ_NOTEXIST")
        assert result["status"] == "not_found"

    def test_recommendations_have_required_keys(self, rec):
        first_name = rec.df["medicine_name"].iloc[0]
        result = rec.get_recommendations(first_name)
        if result["status"] == "success":
            for r in result["recommendations"]:
                assert "medicine_name" in r
                assert "company" in r
                assert "price" in r
                assert "savings_total" in r
                assert "composition" in r

    def test_all_alternatives_same_composition(self, rec):
        """Core invariant: all recommendations must share the query composition."""
        first_name = rec.df["medicine_name"].iloc[0]
        result = rec.get_recommendations(first_name)
        if result["status"] == "success":
            query_comp = result["query_medicine"]["composition"]
            for r in result["recommendations"]:
                assert r["composition"] == query_comp

    def test_stats_keys(self, rec):
        stats = rec.get_stats()
        for key in ["total_medicines", "total_compositions", "total_companies", "categories", "avg_price"]:
            assert key in stats

    def test_pagination(self, rec):
        page1 = rec.get_all_medicines(page=1, per_page=10)
        assert len(page1["medicines"]) == 10
        assert page1["page"] == 1


# ─── API Integration Tests ────────────────────────────────────────────────────

class TestAPI:
    def test_health(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "ok"

    def test_stats_endpoint(self, client):
        r = client.get("/api/stats")
        assert r.status_code == 200
        data = r.get_json()
        assert data["total_medicines"] > 0

    def test_search_autocomplete(self, client):
        r = client.get("/api/search?q=sun")
        assert r.status_code == 200
        assert isinstance(r.get_json(), list)

    def test_search_too_short(self, client):
        r = client.get("/api/search?q=s")
        assert r.status_code == 200
        assert r.get_json() == []

    def test_recommend_missing_param(self, client):
        r = client.get("/api/recommend")
        assert r.status_code == 400

    def test_recommend_not_found(self, client):
        r = client.get("/api/recommend?medicine=XYZXYZ_NOTEXIST")
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "not_found"

    def test_recommend_success(self, client):
        from app.recommender import MedicineRecommender
        rec = MedicineRecommender()
        name = rec.df["medicine_name"].iloc[0]
        r = client.get(f"/api/recommend?medicine={name}")
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] in ("success", "no_alternatives")

    def test_medicines_pagination(self, client):
        r = client.get("/api/medicines?page=1&per_page=5")
        assert r.status_code == 200
        data = r.get_json()
        assert len(data["medicines"]) == 5
        assert "total" in data

    def test_index_page(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert b"MedSave" in r.data
