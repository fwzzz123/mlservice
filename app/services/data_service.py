# app/services/data_service.py

import pandas as pd
import numpy as np
import os

from app.models import database


def read_uploaded_file(filepath: str) -> pd.DataFrame:
    ext = os.path.splitext(filepath)[1].lower()

    if ext == '.csv':
        return pd.read_csv(filepath, encoding='utf-8')
    elif ext in ['.xls', '.xlsx']:
        return pd.read_excel(filepath)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

def read_from_database(table_name: str = 'Well_ml') -> pd.DataFrame:
    """
    从PostgreSQL数据库读取指定表数据并返回DataFrame

    参数:
        table_name: str - 要读取的表名，默认为'Well_ml'

    返回:
        pd.DataFrame - 包含表数据的DataFrame

    异常:
        ValueError - 如果数据库操作失败
    """
    try:
        # 获取数据库连接
        conn = database.kingbase_connnection()

        # 使用pandas直接读取SQL表到DataFrame
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, conn)
        df.drop('Well_ID', axis=1, inplace=True)

        print(df)

        return df
    except Exception as e:
        raise ValueError(f"从数据库读取数据失败: {str(e)}")
    finally:
        if 'conn' in locals():
            conn.close()