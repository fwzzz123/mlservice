from flask import Flask

from app.api.health_check import bp as health_bp
from app.api.data_routes import bp as data_bp
from app.api.model_routes import bp as model_bp
from app.api.prediction_routes import bp as prediction_bp

def create_app():
    app = Flask(__name__)
    app.config.from_object("app.config.DevelopmentConfig")  # 可切换为 ProductionConfig
    app.register_blueprint(health_bp)
    app.register_blueprint(data_bp)
    app.register_blueprint(model_bp)
    app.register_blueprint(prediction_bp)
    return app
