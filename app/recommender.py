"""
Medicine Recommendation Engine
Uses TF-IDF vectorization + cosine similarity for composition matching,
and price-based ranking for recommendation ordering.
"""

import os
import pickle
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "medicines.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "tfidf_vectorizer.pkl")


# ─── Preprocessing helpers ────────────────────────────────────────────────────

def normalize_composition(text: str) -> str:
    """Lowercase, remove punctuation noise, collapse spaces."""
    text = str(text).lower().strip()
    text = re.sub(r"[+/]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize_composition(text: str) -> str:
    """Return a clean string of tokens for TF-IDF."""
    return normalize_composition(text)


# ─── Recommender class ────────────────────────────────────────────────────────

class MedicineRecommender:
    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._load_data()
        self._build_model()

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_data(self):
        self.df = pd.read_csv(DATA_PATH)
        self.df["composition_clean"] = self.df["composition"].apply(tokenize_composition)
        self.df["medicine_name_lower"] = self.df["medicine_name"].str.lower().str.strip()
        # Pre-compute unique compositions for fast lookup
        self._composition_groups = self.df.groupby("composition")

    # ── Model build / load ────────────────────────────────────────────────────

    def _build_model(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
            self.vectorizer  = saved["vectorizer"]
            self.tfidf_matrix = saved["matrix"]
        else:
            self.vectorizer = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(
                self.df["composition_clean"]
            )
            with open(MODEL_PATH, "wb") as f:
                pickle.dump(
                    {"vectorizer": self.vectorizer, "matrix": self.tfidf_matrix}, f
                )

    # ── Public API ────────────────────────────────────────────────────────────

    def search_medicine(self, query: str) -> list[dict]:
        """Return top-10 matching medicine names for autocomplete."""
        q = query.lower().strip()
        mask = self.df["medicine_name_lower"].str.contains(q, regex=False, na=False)
        results = self.df[mask]["medicine_name"].drop_duplicates().head(10).tolist()
        return results

    def get_recommendations(self, medicine_name: str) -> dict:
        """
        Core recommendation logic:
        1. Find the query medicine in the dataset.
        2. Identify its composition.
        3. Fetch all medicines with the SAME composition.
        4. Filter out the query medicine and rank by price_per_unit ascending.
        5. Compute similarity scores, savings, etc.
        """
        name_lower = medicine_name.lower().strip()

        # ── Step 1: Exact match first, then fuzzy ─────────────────────────────
        exact = self.df[self.df["medicine_name_lower"] == name_lower]

        if exact.empty:
            # Try substring match
            partial = self.df[
                self.df["medicine_name_lower"].str.contains(name_lower, regex=False, na=False)
            ]
            if partial.empty:
                # TF-IDF similarity on composition tokens as last resort
                return self._tfidf_fallback(medicine_name)
            query_row = partial.iloc[0]
        else:
            query_row = exact.iloc[0]

        composition = query_row["composition"]
        query_price = float(query_row["price"])
        query_price_per_unit = float(query_row["price_per_unit"])

        # ── Step 2: Same composition, different companies ─────────────────────
        same_comp = self.df[
            (self.df["composition"] == composition)
            & (self.df["medicine_name_lower"] != name_lower)
        ].copy()

        if same_comp.empty:
            return {
                "status": "no_alternatives",
                "query_medicine": self._row_to_dict(query_row),
                "recommendations": [],
                "message": "No alternative medicines found with the same composition.",
            }

        # ── Step 3: Compute similarity scores via TF-IDF ─────────────────────
        query_vec = self.vectorizer.transform([tokenize_composition(composition)])
        same_indices = same_comp.index.tolist()
        sim_scores = cosine_similarity(
            query_vec, self.tfidf_matrix[same_indices]
        )[0]
        same_comp = same_comp.copy()
        same_comp["similarity_score"] = sim_scores

        # ── Step 4: Rank & annotate ───────────────────────────────────────────
        same_comp = same_comp.sort_values("price_per_unit").reset_index(drop=True)
        same_comp["savings_total"] = (query_price - same_comp["price"]).round(2)
        same_comp["savings_per_unit"] = (
            query_price_per_unit - same_comp["price_per_unit"]
        ).round(2)
        same_comp["savings_pct"] = (
            (same_comp["savings_total"] / query_price * 100)
            .clip(lower=0)
            .round(1)
        )

        # Mark cheapest
        same_comp["is_cheapest"] = False
        if not same_comp.empty:
            same_comp.loc[same_comp.index[0], "is_cheapest"] = True

        recommendations = [
            self._row_to_dict(row, extra={
                "savings_total": row["savings_total"],
                "savings_per_unit": row["savings_per_unit"],
                "savings_pct": row["savings_pct"],
                "similarity_score": round(float(row["similarity_score"]) * 100, 1),
                "is_cheapest": bool(row["is_cheapest"]),
            })
            for _, row in same_comp.iterrows()
        ]

        return {
            "status": "success",
            "query_medicine": self._row_to_dict(query_row),
            "composition": composition,
            "total_alternatives": len(recommendations),
            "recommendations": recommendations,
            "cheapest_alternative": recommendations[0] if recommendations else None,
            "max_savings": float(same_comp["savings_total"].max()),
            "max_savings_pct": float(same_comp["savings_pct"].max()),
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _tfidf_fallback(self, medicine_name: str) -> dict:
        """Use TF-IDF cosine similarity when exact name not found."""
        query_vec = self.vectorizer.transform([medicine_name.lower()])
        scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        top_idx = np.argsort(scores)[::-1][:5]
        suggestions = self.df.iloc[top_idx]["medicine_name"].tolist()
        return {
            "status": "not_found",
            "query": medicine_name,
            "suggestions": suggestions,
            "message": f"Medicine '{medicine_name}' not found. Did you mean one of these?",
        }

    def _row_to_dict(self, row, extra: dict = None) -> dict:
        base = {
            "medicine_id":    int(row["medicine_id"]),
            "medicine_name":  str(row["medicine_name"]),
            "composition":    str(row["composition"]),
            "company":        str(row["company"]),
            "company_tier":   str(row["company_tier"]),
            "price":          round(float(row["price"]), 2),
            "pack_size":      int(row["pack_size"]),
            "price_per_unit": round(float(row["price_per_unit"]), 2),
            "dosage_form":    str(row["dosage_form"]),
            "category":       str(row["category"]),
            "use_case":       str(row["use_case"]),
            "availability":   str(row["availability"]),
            "is_prescription_required": bool(row["is_prescription_required"]),
        }
        if extra:
            base.update(extra)
        return base

    def get_stats(self) -> dict:
        """Return summary stats for the dataset."""
        return {
            "total_medicines": len(self.df),
            "total_compositions": self.df["composition"].nunique(),
            "total_companies": self.df["company"].nunique(),
            "categories": self.df["category"].nunique(),
            "avg_price": round(float(self.df["price"].mean()), 2),
        }

    def get_all_medicines(self, page: int = 1, per_page: int = 20) -> dict:
        """Paginated list of all medicines."""
        total = len(self.df)
        start = (page - 1) * per_page
        end   = start + per_page
        subset = self.df.iloc[start:end]
        medicines = [self._row_to_dict(row) for _, row in subset.iterrows()]
        return {
            "medicines": medicines,
            "total": total,
            "page": page,
            "per_page": per_page,
            "pages": (total + per_page - 1) // per_page,
        }
