# app/services/data_service.py

import os

from app.config import DevelopmentConfig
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
        SELECT model_name, algorithm_type
        FROM ml_models
        """
        cursor.execute(sql)
        model_list = {}
        for model_name, algorithm_type in cursor.fetchall():
            if algorithm_type not in model_list:
                model_list[algorithm_type] = [model_name]
            else:
                model_list[algorithm_type].append(model_name)
        return model_list
    except Exception as e:
        raise ValueError(f"Failed to get model list: {str(e)}")

def delete_model_database(model_name):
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

def get_model_metadata(model_name: str) -> dict:
    """获取模型元数据(评估指标和特征列表)

    Args:
        model_name: 模型名称

    Returns:
        dict: 包含model_metrics和feature_list的字典

    Raises:
        ValueError: 如果查询失败或模型不存在
    """
    conn = None
    cursor = None
    try:
        conn = kingbase_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT model_metrics, hyperparameters, train_data_info
            FROM ml_models 
            WHERE model_name = %s
        """, (model_name,))
        result = cursor.fetchone()

        if not result:
            raise ValueError(f"模型 {model_name} 不存在")

        return {
            "model_metrics": result[0] if result[0] else {},
            "target": DevelopmentConfig.get_target_col(),
            "initial_features": result[2]["initial_features"] if result[2] else [],
            "hyperparameters": result[1] if result[1] else {},
            "feature_list": result[2]["feature_columns"] if result[2] else [],
        }

    except Exception as e:
        raise ValueError(f"获取模型元数据失败: {str(e)}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

def get_model_training_data(model_name: str, limit: int = 1000) -> list:
    """获取模型的训练数据

    Args:
        model_name: 模型名称
        limit: 返回数据条数限制

    Returns:
        list: 训练数据列表(每行一个字典)

    Raises:
        ValueError: 如果查询失败
    """
    conn = None
    cursor = None
    try:
        conn = kingbase_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * 
            FROM training_data 
            WHERE model_name = %s
            LIMIT %s
        """, (model_name, limit))

        data = cursor.fetchall()
        # 获取列名
        col_names = [desc[0] for desc in cursor.description]

        return [dict(zip(col_names, row)) for row in data]

    except Exception as e:
        raise ValueError(f"获取训练数据失败: {str(e)}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

# 获取井数据
def get_well_info_by_wellId(well_list: list, feature_cols: list)->pd.DataFrame:
    try:
        import requests
        import json

        # 调用Java API获取井信息
        api_url = "https://frp-dog.com:49299/well/getWellInfoListByWellNames"

        # 发送POST请求，将井名列表作为请求体发送
        response = requests.post(
            api_url,
            json=well_list,
            headers={'Content-Type': 'application/json'},
            timeout=1000,
            verify=False
        )
        response.raise_for_status()

        # 解析返回的JSON数据
        well_data = response.json()

        # 将数据转换为DataFrame
        df = pd.DataFrame(well_data)

        # 如果指定了特征列，则只返回这些列
        if feature_cols:
            df = df[feature_cols]

        return df
    except Exception as e:
        raise ValueError(f"Failed to get well info: {str(e)}")

# 获取所有的模型名称和对应的特诊列表
def get_all_models_and_features() -> dict:
    """获取所有的模型名称和对应的特征列表

    Returns:
        dict: 模型名称和特征列表的字典
    """
    try:
        conn = kingbase_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT model_name, train_data_info
            FROM ml_models
        """)
        data = cursor.fetchall()
        res = {}
        # initial_features
        for model_name, feature_list in data:
            res[model_name] = feature_list["initial_features"]
        return res
    except Exception as e:
        raise ValueError(f"Failed to get all models and features: {str(e)}")

# Redis数据部分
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
        if 'model' in data:
            #
            for model_type, model in data['model'].items():
                if isinstance(model, bytes):
                    data['model'][model_type] = base64.b64encode(model).decode('utf-8')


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
        # print(data)
        if not data:
            raise ValueError("令牌无效或数据已过期")
        # 解码二进制数据
        data_dict = json.loads(data)
        if 'model' in data_dict:
            for model_type, model in data_dict['model'].items():
                data_dict['model'][model_type] = base64.b64decode(data_dict['model'][model_type].encode('utf-8'))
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

def is_token_expired(token: str) -> bool:
    """检查Redis中的token是否过期

    Args:
        token: 保存时生成的令牌

    Returns:
        bool: True表示已过期，False表示未过期
    """
    try:
        r = redis_connection()
        data = r.get(f"model_train:{token}")
        return data is None
    except RedisError:
        # 如果Redis连接出错，默认认为已过期
        return True
