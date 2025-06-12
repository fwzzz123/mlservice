
import ksycopg2
from ksycopg2 import OperationalError


def test_kingbase_connection():
    connection_params = {
        "dbname": "TEST",
        "user": "SYSTEM",
        "password": "654321",
        "host": "192.168.3.21",
        "port": "54321",
        "connect_timeout": 5  # 缩短超时时间便于调试
    }

    try:
        conn = ksycopg2.connect(**connection_params)
        print("✅ 连接成功")
        conn.close()
        return True
    except OperationalError as e:
        # 打印详细错误信息（包含错误码和诊断信息）
        print("❌ 连接失败:")
        print(f"  错误码: {e.pgcode}")
        print(f"  错误详情: {e.pgerror}")
        print(f"  诊断信息: {e.diag.message_detail}")
        return False

# 执行测试
if __name__ == "__main__":
    test_kingbase_connection()
