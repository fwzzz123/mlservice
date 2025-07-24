from flask import Flask
from flask_cors import CORS
from app.api.health_check import bp as health_bp
from app.api.data_routes import bp as data_bp
from app.api.model_routes import bp as model_bp
from app.api.prediction_routes import bp as prediction_bp
from apscheduler.schedulers.background import BackgroundScheduler
from app.services.data_service import clean_expired_redis_data

def create_app():

    app = Flask(__name__)
    # 允许所有域名访问（开发环境用，生产环境需指定具体域名）
    CORS(app, resources={r"/*": {"origins": "*"}})
    app.config.from_object("app.config.DevelopmentConfig")  # 可切换为 ProductionConfig
    app.register_blueprint(health_bp)
    app.register_blueprint(data_bp)
    app.register_blueprint(model_bp)
    app.register_blueprint(prediction_bp)
    scheduler = BackgroundScheduler()
    scheduler.add_job(clean_expired_redis_data, 'interval', hours=1)
    scheduler.start()
    return app
