import psycopg2
from psycopg2 import OperationalError
from app.config import DevelopmentConfig
import redis



def kingbase_connection():
    connection_params = DevelopmentConfig.get_db_connection_params()
    print("开始连接....")
    try:
        conn = psycopg2.connect(**connection_params, options="-c client_encoding=utf8")
        print("连接成功")
        return conn
    except OperationalError as e:
        print("连接失败:")
        print(f"  错误码: {e.pgcode}")  # 注意：属性名改为 pgcode
        print(f"  错误详情: {str(e)}")
        print(f"  诊断信息: {e.diag.message_detail}")
        raise e
    except Exception as e:
        print(f"发生未知错误: {str(e)}")
        raise e

def redis_connection():
    connection_params = DevelopmentConfig.get_redis_connection_params()
    print("开始连接....")
    try:
        conn = redis.Redis(**connection_params)
        print("连接成功")
        return conn
    except redis.ConnectionError as e:
        print("连接失败:")
        print(f"  错误详情: {str(e)}")
        raise e

