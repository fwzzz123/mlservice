import os
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
import joblib
from pathlib import Path
import pickle
from psycopg2 import Binary
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor

from app.services.data_service import read_from_database, read_uploaded_file

import json
from datetime import datetime
from app.models import database

from app.models.ml_models import Trainner
from app.utils.feature_engineering import select_features_test, select_features_by_CrossValidation,  select_features_by_correlation


class ModelService:
    def __init__(self, model_dir='./data/models/'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def preprocess_data(self, target_col):
        """预处理训练数据"""
        try:
            #数据来源于本地文件
            # train_data_path = 'D:\\海南项目\\data\\train_test_dropInvaildFeatures.csv'
            # df = read_uploaded_file(train_data_path)

            df = read_from_database('Well_ml')

            # null_counts = df.isnull().sum()
            # print("各列空值统计:\n", null_counts)

            # 筛选出有空值的列
            # columns_with_null = null_counts[null_counts > 0].index.tolist()
            # if columns_with_null:
            #     print(f"以下列包含空值: {columns_with_null}")


            '''
            如果后续需要在这里进行特征筛选，需要将该段复写为一个service,根据要求进行特征赛选
            '''
            # features = select_features_test(df)
            # features = select_features_by_CrossValidation(df)
            features = select_features_by_correlation(df)

            # 检查并处理非数值特征
            """
            这里作为数据处理部分
            目前数据处理方式为：将非数值类数据填充为该特征值数据集的均值。
            """
            for col in features.columns:
                if not pd.api.types.is_numeric_dtype(features[col]):
                    mean_val = pd.to_numeric(features[col], errors='coerce').mean()
                    features[col] = pd.to_numeric(features[col], errors='coerce').fillna(mean_val)
            print(features.columns)
            X = features.values
            y = df[target_col].values

            return X, y, features.columns, target_col
        except Exception as e:
            raise ValueError(f"Data preprocessing failed: {str(e)}")


    def save_model_to_db(self, model, model_name, feature_columns, target_column, metrics=None, model_version="1.0", created_by=None, description=None):
        """将模型保存到PostgreSQL数据库"""
        try:
            # 连接数据库
            conn = database.kingbase_connnection()
            cursor = conn.cursor()

            # 序列化模型并使用Binary包装
            model_bytes = pickle.dumps(model.best_estimator_)


            # 构建模型元数据
            model_metrics = {
                "best_score": -model.best_score_,
                **metrics
            } if metrics else {"best_score": -model.best_score_}

            hyperparams = model.best_params_

            # 插入数据
            sql = """
            INSERT INTO ml_models 
            (model_name, model_version, algorithm_type, model_binary, 
             model_metrics, hyperparameters, feature_list, 
             model_size, created_by, description)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """

            cursor.execute(sql, [
                model_name,
                model_version,
                model.best_estimator_.__class__.__name__,
                model_bytes,  # BYTEA类型
                json.dumps(model_metrics),  # JSONB
                json.dumps(hyperparams),    # JSONB
                json.dumps({
                    "features": list(feature_columns),
                    "target": target_column
                }),  # JSONB
                len(model_bytes),  # 模型大小
                created_by,        # 创建者
                description        # 描述
            ])

            conn.commit()
            print("提交成功")
            return True
        except Exception as e:
            print(f"Failed to save model to DB: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                    print("断开连接")
                except Exception as e:
                    print(f"Error closing connection: {str(e)}")

    def train_model(self, model_name='rf_model', model_version="1.0", created_by=None, description=None):
        """训练模型并保存"""
        try:
            X, y, feature_col, target_col = self.preprocess_data(target_col='AOF')

            # 采用封装的方法
            trainer = Trainner(X, y, SVR())
            model = trainer.train()

            # 保存最佳模型到本地
            model_path = self.model_dir / f"{model_name}.pkl"
            joblib.dump(model.best_estimator_, model_path)

            model_name = model.best_estimator_.__class__.__name__ + "_model"

            # 保存到数据库
            self.save_model_to_db(
                model=model,
                model_name=model_name,
                feature_columns=feature_col,
                target_column=target_col,
                metrics={
                    "mse": -model.best_score_,
                    "rmse": np.sqrt(-model.best_score_)
                },
                model_version=model_version,
                created_by=created_by,
                description=description
            )

            return {
                'status': 'success',
                'model_path': str(model_path),
                'best_params': model.best_params_,
                'best_score': -model.best_score_,
                'model_version': model_version
            }
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }


