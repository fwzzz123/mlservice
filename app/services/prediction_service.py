import pandas as pd
import joblib
import pickle
from pathlib import Path
from app.services.data_service import read_uploaded_file
from app.models import database  # 导入数据库连接模块
from psycopg2 import sql
import json

class PredictionService:
    def __init__(self, model_name='rf_model', model_version="1.0"):
        """
        从数据库加载模型和特征信息
        :param model_name: 模型名称
        :param model_version: 模型版本
        """
        # 从数据库获取模型和特征信息
        self.model, self.feature_info = self.load_model_from_db(model_name, model_version)

        # 设置必要的特征
        self.required_features = self.feature_info.get("features", [])
        self.target_column = self.feature_info.get("target", "")

        # 验证特征列表是否有效
        if not self.required_features:
            raise ValueError("从数据库获取的特征列表为空")
        if not self.target_column:
            raise ValueError("从数据库获取的目标列名为空")
    def load_model_from_db(self, model_name, model_version):
        """从数据库加载模型和特征信息"""
        try:
            conn = database.kingbase_connnection()
            cursor = conn.cursor()
            print("连接成功")

            # 使用简单SQL语句测试
            cursor.execute("SELECT 1")
            test_result = cursor.fetchone()
            print(f"测试查询成功: {test_result}")

            # 查询最新版本的模型
            '''
             # 查询最新版本的模型
            query = sql.SQL("""
            SELECT model_binary, feature_list 
            FROM ml_models 
            WHERE model_name = %s AND model_version = %s
            ORDER BY created_at DESC 
            LIMIT 1
            """)
            
            cursor.execute(query, (model_name, model_version))
            '''

            # 使用更安全的参数化查询
            # 使用"""直接创建sql语句，无需sql.SQL语句，后者甚至会报错，内容是访问了空指针
            query = """
            SELECT model_binary, feature_list 
            FROM ml_models 
            WHERE model_name = %s AND model_version = %s
            """
            print(f"准备查询: {model_name}@{model_version}")

            # 使用元组传递参数
            cursor.execute(query, (model_name, model_version))
            print("查询成功")
            result = cursor.fetchone()
            print(result)

            if not result:
                raise ValueError(f"未找到模型: {model_name} 版本: {model_version}")

            model_bytes = result[0]
            feature_info = result[1]

            # === 修复开始 ===
            # 统一转换为字节序列
            if isinstance(model_bytes, memoryview):
                model_bytes = model_bytes.tobytes()  # 转换memoryview为bytes

            # 确保总是使用pickle反序列化
            model = pickle.loads(model_bytes)
            # === 修复结束 ===

            return model, feature_info

        except Exception as e:
            raise ValueError(f"加载模型失败: {str(e)}")
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"关闭数据库连接时出错: {str(e)}")

    def validate_features(self, df):
        """验证特征是否完整"""
        missing_features = set(self.required_features) - set(df.columns)
        print(f"required_features{self.required_features}, columns{df.columns}")
        if missing_features:
            raise ValueError(f"缺少必要特征: {missing_features}")

        # 将数据转化为有效数据，比如字符串转化为数值
        df = df[self.required_features]
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                mean_val = pd.to_numeric(df[col], errors='coerce').mean()
                # 切片时 尽量使用中间变量去保存切片成果
                # series = pd.to_numeric(df[col], errors='coerce').fillna(mean_val)
                series = pd.to_numeric(df.loc[:, col], errors='coerce').fillna(mean_val)
                df.loc[:, col] = series

        return df.values


    def predict(self, file_path):
        """执行预测流程"""
        try:
            # 读取文件
            print(f"文件路径{file_path}")
            df = read_uploaded_file(file_path)
            print(df)

            # 验证特征
            features = self.validate_features(df)

            # 预测
            predictions = self.model.predict(features)

            # 拼接结果
            result_df = df.copy()
            result_df[self.target_column] = predictions

            # 只保留模型使用的特征和预测结果
            result_columns = self.required_features + [self.target_column]
            result_df = result_df[result_columns]

            # 保存结果
            result_path = Path('./data/temp_result/pre_result.csv')
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_df.to_csv(result_path, index=False)

            return {
                'status': 'success',
                'data': result_df.to_dict(orient='records'),
                'message': '预测成功',
                'result_path': str(result_path)
            }
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }