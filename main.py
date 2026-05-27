"""
Medicine Recommendation System — Flask Entry Point
Run:
    python main.py
Or with gunicorn:
    gunicorn "app:create_app()" -b 0.0.0.0:5000
"""

import os
from app import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"\n🏥  Medicine Recommendation System running on http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
