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

    # 临时目录
    UPLOAD_TEMP_DIR = './data/temp_uploads/'
    RAW_DATA_DIR = './data/raw/'



    # 数据库连接参数（用于 psycopg2、ksycopg2 等）
    DB_NAME = os.getenv('DB_NAME', 'TEST')
    DB_USER = os.getenv('DB_USER', 'SYSTEM')
    DB_PASSWORD = os.getenv('DB_PASSWORD', '654321')
    DB_HOST = os.getenv('DB_HOST', 'frp-dog.com')
    DB_PORT = os.getenv('DB_PORT', '30893')
    DB_TIMEOUT = int(os.getenv('DB_TIMEOUT', 5))

    # 连接redis数据库
    REDIS_HOST = os.getenv('REDIS_HOST', 'frp-dog.com')
    REDIS_PORT = os.getenv('REDIS_PORT', '47971')
    REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', None)
    REDIS_DB = os.getenv('REDIS_DB', '0')

    TARGET_COL = 'capacityInit'

    @classmethod
    def get_target_col(cls):
        return cls.TARGET_COL

    @classmethod
    def get_redis_connection_params(cls):
        return {
            "host": cls.REDIS_HOST,
            "port": cls.REDIS_PORT,
            "password": cls.REDIS_PASSWORD,
            "db": cls.REDIS_DB
        }

    @classmethod
    def get_db_connection_params(cls):
        return {
            # cls是该类，用于访问自己的属性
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
