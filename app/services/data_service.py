# app/services/data_service.py

import os

from app.utils import database
from app.utils.database import kingbase_connection, redis_connection
import base64
import pandas as pd
from redis import RedisError
import json
from datetime import datetime, timedelta
import uuid


def read_uploaded_file(filepath: str):
    ext = os.path.splitext(filepath)[1].lower()

    try:
        if ext == '.csv':
            return pd.read_csv(filepath)
        elif ext == '.xlsx':
            return pd.read_excel(filepath)
        else:
            return None
    except Exception as e:
        raise ValueError(f'读取文件失败: {str(e)}')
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
        conn = database.kingbase_connection()

        # 使用pandas直接读取SQL表到DataFrame
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, conn)
        df.drop('Well_ID', axis=1, inplace=True)
        return df
    except Exception as e:
        raise ValueError(f"从数据库读取数据失败: {str(e)}")
    finally:
        if 'conn' in locals():
            conn.close()

def get_training_data(model_name,target_col):
    """从training_data表读取指定模型的训练数据

    Args:
        model_name: 模型名称
        target_col: 目标列名列表

    Returns:
        pd.DataFrame: 包含特征和目标列的数据
    """
    if not isinstance(target_col, (list, tuple)):
        raise ValueError("feature_cols must be a list or tuple")

    conn = None
    cursor = None
    try:
        conn = kingbase_connection()
        cursor = conn.cursor()

        # 构建查询列列表
        columns = list(target_col)
        columns_str = ', '.join(f'"{col}"' for col in columns)

        # 使用参数化查询
        sql = f"""
        SELECT {columns_str}
        FROM training_data
        WHERE model_name = %s
        """

        print(sql)

        cursor.execute(sql, [model_name])
        data = cursor.fetchall()

        print(f"数据库中查询数据data:\n{data}")

        # 转换为DataFrame
        df = pd.DataFrame(data, columns=columns)

        # 检查空值(遵循数据预处理规范)
        if df.isnull().values.any():
            print("Warning: Training data contains null values")

        return df

    except Exception as e:
        raise ValueError(f"Failed to get training data: {str(e)}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

def isModelExist(model_name):
    """判断模型是否存在

    Args:
        model_name: 模型名称

    Returns:
        bool: 模型是否存在
    """

    try:
        print(f"model_name:{model_name}")
        conn = kingbase_connection()
        cursor = conn.cursor()

        # 使用参数化查询
        sql = """
        SELECT *
        FROM ml_models
        WHERE model_name = %s
        """
        cursor.execute(sql, (model_name,))
        result = cursor.fetchone()

        if result is not None:
            return True
        else:
            return False
    except Exception as e:

        raise ValueError(f"Failed to check model existence: {str(e)}")

def model_list():
    """获取所有模型列表

    Returns:
        list: 模型列表
    """
    try:
        conn = kingbase_connection()
        cursor = conn.cursor()
        sql = """
        SELECT model_name
        FROM ml_models
        """
        cursor.execute(sql)
        model_list = [row[0] for row in cursor.fetchall()]
        return model_list
    except Exception as e:
        raise ValueError(f"Failed to get model list: {str(e)}")

def delete_model(model_name):
    """删除模型
    Args:
        model_name: 模型名称

    Returns:
        bool: 删除成功与否
    """
    try:
        conn = kingbase_connection()
        cursor = conn.cursor()
        sql = """
        DELETE FROM ml_models
        WHERE model_name = %s
        """
        cursor.execute(sql, (model_name,))
        conn.commit()
        return True
    except Exception as e:
        raise ValueError(f"Failed to delete model: {str(e)}")




def save_to_redis(data: dict, expire_hours: int = 24) -> str:
    """保存训练结果到Redis

    Args:
        data: 要保存的训练结果数据
        expire_hours: 过期时间(小时)

    Returns:
        str: 生成的保存令牌(token)
    """
    try:
        r = redis_connection()
        token = str(uuid.uuid4())

        # 处理二进制数据
        if 'model' in data and isinstance(data['model'], bytes):
            data['model'] = base64.b64encode(data['model']).decode('utf-8')


        # 设置过期时间
        expire_at = datetime.now() + timedelta(hours=expire_hours)
        data['expire_at'] = expire_at.isoformat()

        r.set(f"model_train:{token}", json.dumps(data))
        r.expire(f"model_train:{token}", expire_hours * 3600)
        return token
    except RedisError as e:
        raise ValueError(f"Redis保存失败: {str(e)}")

def get_from_redis(token: str) -> dict:
    """从Redis获取训练结果

    Args:
        token: 保存时生成的令牌

    Returns:
        dict: 保存的训练数据
    """
    try:
        r = redis_connection()
        data = r.get(f"model_train:{token}")
        if not data:
            raise ValueError("令牌无效或数据已过期")
        # 解码二进制数据
        data_dict = json.loads(data)
        if 'model' in data_dict:
            data_dict['model'] = base64.b64decode(data_dict['model'].encode('utf-8'))
        return data_dict
    except RedisError as e:
        raise ValueError(f"Redis读取失败: {str(e)}")

def clean_expired_redis_data():
    """清理过期的Redis训练数据"""
    try:
        r = redis_connection()
        keys = r.keys("model_train:*")
        now = datetime.now()

        for key in keys:
            data = r.get(key)
            if data:
                data_dict = json.loads(data)
                expire_at = datetime.fromisoformat(data_dict['expire_at'])
                if now > expire_at:
                    r.delete(key)
    except RedisError as e:
        print(f"清理Redis过期数据失败: {str(e)}")
