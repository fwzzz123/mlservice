# test_db_connection.py

import ksycopg2  # 注意你的库名是否真的是 ksycopg2
from app.config import DevelopmentConfig

def test_connection():
    connection_params = DevelopmentConfig.get_db_connection_params()

    try:
        conn = ksycopg2.connect(**connection_params)
        print("✅ 数据库连接成功")
        conn.close()
    except Exception as e:
        print("❌ 数据库连接失败:", e)

if __name__ == "__main__":
    test_connection()
