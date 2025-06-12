import os

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

class Config:
    # 通用配置
    DEBUG = False
    TESTING = False

    # 数据路径配置
    RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
    PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
    MODEL_DIR = os.path.join(BASE_DIR, 'data', 'models')
    LOG_DIR = os.path.join(BASE_DIR, 'logs')

    # 数据库连接参数（用于 psycopg2、ksycopg2 等）
    DB_NAME = os.getenv('DB_NAME', 'TEST')
    DB_USER = os.getenv('DB_USER', 'SYSTEM')
    DB_PASSWORD = os.getenv('DB_PASSWORD', '654321')
    DB_HOST = os.getenv('DB_HOST', '192.168.3.21')
    DB_PORT = os.getenv('DB_PORT', '54321')
    DB_TIMEOUT = int(os.getenv('DB_TIMEOUT', 5))

    @classmethod
    def get_db_connection_params(cls):
        return {
            "dbname": cls.DB_NAME,
            "user": cls.DB_USER,
            "password": cls.DB_PASSWORD,
            "host": cls.DB_HOST,
            "port": cls.DB_PORT,
            "connect_timeout": cls.DB_TIMEOUT
        }


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
