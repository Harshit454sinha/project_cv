"""
Flask Application Factory
"""

from flask import Flask
from .routes import bp
from .recommender import MedicineRecommender


def create_app(config: dict = None):
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    app.config["JSON_SORT_KEYS"] = False

    if config:
        app.config.update(config)

    # Initialise recommender (loads data + model once)
    rec = MedicineRecommender()
    app.config["RECOMMENDER"] = rec

    app.register_blueprint(bp)
    return app
