# 💊 MedSave — ML-Powered Medicine Recommendation System

> **Find affordable substitute medicines with the same salt composition — save up to 60% on prescriptions without compromising effectiveness.**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green?logo=flask)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange?logo=scikitlearn)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [ML Pipeline](#ml-pipeline)
- [Setup & Installation](#setup--installation)
- [Docker Deployment](#docker-deployment)
- [API Reference](#api-reference)
- [Screenshots](#screenshots)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)

---

## 🎯 Overview

MedSave is a **Machine Learning-based Medicine Recommendation System** that helps patients find **cost-effective alternative medicines** with identical salt compositions but manufactured by different pharmaceutical companies.

**The problem it solves:** Brand-name medicines can cost 2–5× more than generic equivalents with identical active ingredients. Patients often don't know alternatives exist. MedSave bridges this gap using ML-based composition matching.

**How it works:**
1. User searches a medicine name (brand or generic)
2. System extracts the salt/composition profile
3. TF-IDF + Cosine Similarity matches medicines with the same composition
4. Results are ranked by price (ascending), with savings calculated
5. A clean, responsive UI presents alternatives instantly

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 **Smart Search** | Fuzzy medicine name search with autocomplete |
| 🧬 **Composition Matching** | TF-IDF vectorization + cosine similarity on salt content |
| 💰 **Price Comparison** | Full price table: pack price, per-unit cost, total savings |
| 🏭 **Multi-Company View** | 25 pharmaceutical companies across budget/mid/premium tiers |
| 📊 **Savings Analytics** | Percentage savings, max savings banner, sortable results |
| 🤖 **ML-Powered** | scikit-learn pipeline with persistent model caching |
| 🌐 **REST API** | Clean JSON API with autocomplete, recommendations, and stats |
| 🐳 **Docker Ready** | Multi-stage Dockerfile + docker-compose for one-command deploy |
| 📱 **Responsive UI** | Mobile-first dark-theme design built with vanilla CSS |
| ✅ **Test Suite** | Unit + integration tests with pytest |

---

## 🏗️ Architecture

```
User Browser
     │
     ▼
┌─────────────────────────────────────────────┐
│              Flask Web Server               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │ / (HTML) │  │ /api/*   │  │ /static  │  │
│  └──────────┘  └────┬─────┘  └──────────┘  │
│                     │                       │
│          ┌──────────▼──────────┐            │
│          │  MedicineRecommender│            │
│          │  ┌───────────────┐  │            │
│          │  │  TF-IDF Model │  │            │
│          │  │  (pkl cache)  │  │            │
│          │  └───────┬───────┘  │            │
│          │          │          │            │
│          │  ┌───────▼───────┐  │            │
│          │  │  medicines.csv│  │            │
│          │  │  (234+ rows)  │  │            │
│          │  └───────────────┘  │            │
│          └─────────────────────┘            │
└─────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
medicine-recommendation-system/
│
├── app/                          # Flask application package
│   ├── __init__.py               # Application factory
│   ├── routes.py                 # REST API endpoints
│   └── recommender.py            # Core ML recommendation engine
│
├── data/
│   └── medicines.csv             # 234+ medicine dataset (auto-generated)
│
├── models/
│   └── tfidf_vectorizer.pkl      # Trained TF-IDF model (auto-generated)
│
├── static/
│   ├── css/                      # Additional stylesheets
│   └── js/                       # Additional JS modules
│
├── templates/
│   └── index.html                # Single-page application
│
├── tests/
│   └── test_recommender.py       # pytest test suite
│
├── generate_dataset.py           # Synthetic dataset generator
├── main.py                       # Flask entry point
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Multi-stage Docker build
├── docker-compose.yml            # Docker Compose configuration
└── README.md                     # This file
```

---

## 🤖 ML Pipeline

### 1. Data Preprocessing
```python
# Composition text is normalized
"Paracetamol 500mg" → "paracetamol 500mg"
"Amoxicillin 250mg + Clavulanate 125mg" → "amoxicillin 250mg  clavulanate 125mg"
```

### 2. TF-IDF Vectorization
- **Analyzer**: Word-level tokens
- **N-grams**: (1, 2) — captures both "paracetamol" and "paracetamol 500mg"
- **Vocabulary**: Built from all composition strings in the dataset

### 3. Cosine Similarity
```python
similarity = cosine_similarity(query_vector, all_composition_vectors)
```
Compositions with **100% similarity** (same salt) are grouped and ranked by price.

### 4. Recommendation Ranking
```
Alternatives sorted by: price_per_unit ASC
Annotated with: savings_total, savings_pct, is_cheapest flag
```

### 5. Model Caching
The TF-IDF vectorizer + matrix are pickled to `models/tfidf_vectorizer.pkl` for fast cold starts.

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.12+
- pip

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-org/medicine-recommendation-system.git
cd medicine-recommendation-system

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the dataset
python generate_dataset.py

# 5. Run the application
python main.py
```

Open your browser at: **http://localhost:5000**

### Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

---

## 🐳 Docker Deployment

### Quick Start (Docker Compose)

```bash
# Build and start
docker compose up --build

# Run in background
docker compose up -d --build

# View logs
docker compose logs -f

# Stop
docker compose down
```

### Manual Docker Commands

```bash
# Build the image
docker build -t medsave:latest .

# Run the container
docker run -d \
  --name medsave-app \
  -p 5000:5000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  medsave:latest

# View logs
docker logs -f medsave-app

# Stop & remove
docker stop medsave-app && docker rm medsave-app

# Push to registry
docker tag medsave:latest your-registry/medsave:latest
docker push your-registry/medsave:latest
```

### Deploy to Cloud

**Railway:**
```bash
railway init && railway up
```

**Render:** Connect GitHub repo → set `Start Command: gunicorn main:app --bind 0.0.0.0:$PORT`

**Google Cloud Run:**
```bash
gcloud run deploy medsave \
  --source . \
  --port 5000 \
  --allow-unauthenticated
```

---

## 📡 API Reference

### `GET /api/recommend?medicine=<name>`

Returns cost-effective alternatives for the queried medicine.

**Request:**
```
GET /api/recommend?medicine=Sunmol
```

**Response (success):**
```json
{
  "status": "success",
  "query_medicine": {
    "medicine_name": "Sunmol",
    "composition": "Paracetamol 500mg",
    "company": "Sun Pharma",
    "company_tier": "premium",
    "price": 45.08,
    "pack_size": 60,
    "price_per_unit": 0.75
  },
  "composition": "Paracetamol 500mg",
  "total_alternatives": 5,
  "max_savings": 18.83,
  "max_savings_pct": 41.8,
  "recommendations": [
    {
      "medicine_name": "Arismol",
      "company": "Aristo Pharma",
      "company_tier": "budget",
      "price": 26.25,
      "pack_size": 15,
      "price_per_unit": 1.75,
      "savings_total": 18.83,
      "savings_pct": 41.8,
      "similarity_score": 100.0,
      "is_cheapest": true
    }
  ]
}
```

### `GET /api/search?q=<query>`

Autocomplete: returns matching medicine names.

```
GET /api/search?q=sun
→ ["Sunmol", "Sunvas", "Sunprz"]
```

### `GET /api/stats`

Returns dataset summary statistics.

```json
{
  "total_medicines": 234,
  "total_compositions": 35,
  "total_companies": 25,
  "categories": 16,
  "avg_price": 98.45
}
```

### `GET /api/medicines?page=1&per_page=20`

Paginated list of all medicines.

### `GET /api/health`

Health check endpoint.

---

## 📸 Screenshots

> *(Screenshots would be added after running the application)*

**Home Screen** — Search bar with autocomplete and live dataset stats

**Recommendations** — Alternative cards with price comparison and savings calculation

**Comparison Table** — Full sortable price table with per-unit costs

---

## 🔮 Future Improvements

### Near-term
- [ ] **Real Medicine Database** — Integrate with Indian Drug Database / Open FDA API
- [ ] **Pharmacy Locator** — Show nearby pharmacies that stock alternatives
- [ ] **User Accounts** — Save search history, favorite alternatives

### Mid-term
- [ ] **Pharmacy API Integration** — Real-time pricing from 1mg, PharmEasy, Netmeds
- [ ] **OCR Prescription Scanning** — Upload prescription image → auto-extract medicine names using Tesseract / Google Vision API
- [ ] **Multilingual Support** — Hindi, Tamil, Bengali, Telugu translations via i18n
- [ ] **Mobile App** — React Native / Flutter app

### Advanced
- [ ] **Drug Interaction Checker** — Warn about cross-medicine interactions
- [ ] **Side Effects Comparison** — NLP-extracted side effect profiles
- [ ] **Insurance Integration** — Show which alternatives are covered by common insurance plans
- [ ] **Doctor Portal** — Allow doctors to browse and pre-approve generic alternatives
- [ ] **AI Chat Assistant** — "I have a headache and fever, what should I take?" using Claude API

---

## 🧪 Dataset

The included dataset is **synthetically generated** for demonstration. It includes:
- **234 medicines** across **35 salt compositions**
- **25 pharmaceutical companies** (Sun Pharma, Cipla, Dr. Reddy's, etc.)
- **16 therapeutic categories** (Analgesics, Antibiotics, Antidiabetics, etc.)
- Price ranges reflecting real-world Indian pharmaceutical pricing

To use real data, replace `data/medicines.csv` with a real dataset and re-run `python generate_dataset.py` (or just run `main.py` — the model rebuilds automatically).

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/pharmacy-api`
3. Commit your changes: `git commit -m 'feat: add pharmacy API integration'`
4. Push to the branch: `git push origin feature/pharmacy-api`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## ⚕️ Medical Disclaimer

> This tool is for **informational purposes only** and does not constitute medical advice. Always consult a licensed healthcare professional before switching medications. Verify composition equivalence with a pharmacist.

---

*Built with ❤️ using Python, Flask, scikit-learn, and vanilla JavaScript.*
