
import ksycopg2
from ksycopg2 import OperationalError
from app.config import DevelopmentConfig



def kingbase_connnection():
    connection_params = DevelopmentConfig.get_db_connection_params()
    print("开始连接....")
    try:
        conn = ksycopg2.connect(**connection_params, options="-c client_encoding=utf8")
        print("连接成功")
        return conn
    except OperationalError as e:
        # 打印详细错误信息（包含错误码和诊断信息）
        print("连接失败:")
        print(f"  错误码: {e.kbcode}")
        print(f"  错误详情: {e.kberror}")
        print(f"  诊断信息: {e.diag.message_detail}")
        return False
    except Exception as e:
        # 捕获其他可能的异常
        print(f"发生未知错误: {str(e)}")
        return False



