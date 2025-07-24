import traceback
import pandas as pd
import pickle
from app.services.data_service import save_to_redis, get_from_redis, isModelExist, get_training_data, \
    get_well_info_by_wellId
from app.services.data_service import read_from_database, read_uploaded_file
import json
from app.utils import database
from app.models.ml_models import Trainner
from app.utils.feature_engineering import select_features_test, get_db_fields_from_property


class ModelService:
    def __init__(self):
        pass

    def preprocess_data(self, target_col, well_list, features_list):
        """
        预处理训练数据：
        1. 数据获取
        2. 特征处理
        3. 空值处理
        4. 特征筛选
        5. 归一化？？？
        6. 返回X y 和特征列名和标签名称 X y是numpy类型，可直接训练

        """
        try:
            # 数据来源于本地文件
            # train_data_path = 'D:\\海南项目\\Code\\Server_model\\mlservice\\data\\train_test_dropInvaildFeatures.xlsx'
            # train_data_path = "D:\\海南项目\\data\\train2.xlsx"
            #
            # df = read_uploaded_file(train_data_path)
            features_list = get_db_fields_from_property(features_list)
            df = get_well_info_by_wellId(well_list, features_list)

            if 'well_id' in df.columns:
                df = df.drop(columns=['well_id'])

            if '井名' in df.columns:
                df = df.drop(columns=['井名'])

            # df = read_from_database('Well_ml')

            # null_counts = df.isnull().sum()
            # print("各列空值统计:\n", null_counts)

            # 筛选出有空值的列
            # columns_with_null = null_counts[null_counts > 0].index.tolist()
            # if columns_with_null:
            #     print(f"以下列包含空值: {columns_with_null}")

            '''
            如果后续需要在这里进行特征筛选，需要将该段复写为一个service,根据要求进行特征赛选
            '''
            features = select_features_test(df)
            # features = select_features_by_CrossValidation(df)
            # features = select_features_by_correlation(df)

            # 检查并处理非数值特征
            """
            这里作为数据处理部分
            目前数据处理方式为：将非数值类数据填充为该特征值数据集的均值。
            """
            for col in features.columns:
                if not pd.api.types.is_numeric_dtype(features[col]):
                    mean_val = pd.to_numeric(features[col], errors='coerce').mean()
                    features[col] = pd.to_numeric(features[col], errors='coerce').fillna(mean_val)

            # 计算归一化参数
            feature_means = features.mean()
            feature_stds = features.std()

            # 处理零方差列
            zero_std_cols = feature_stds[feature_stds == 0].index
            if len(zero_std_cols) > 0:
                print(f"发现零方差列: {zero_std_cols}, 将使用1替代标准差进行归一化")
                feature_stds[zero_std_cols] = 1

            # 归一化处理
            normalized_features = (features - feature_means) / feature_stds

            X = normalized_features.astype(float).values

            y = df[target_col].astype(float).values

            return {
                'X': X,
                'y': y,
                'feature_columns': features.columns,
                'target_column': target_col,
                'normalization_params': {
                    'means': feature_means.to_dict(),
                    'stds': feature_stds.to_dict()
                }
            }
        except Exception as e:
            # 显示报错路径

            raise ValueError(f"Data preprocessing failed: {str(e)}")

    def save_model_to_db(self, model, model_name, feature_columns, target_column, metrics=None,  created_by=None, description=None, X=None, y=None, model_type=None, normalization_params=None):
        """将模型保存到PostgreSQL数据库"""
        try:
            # 连接数据库
            conn = database.kingbase_connection()
            cursor = conn.cursor()

            # 判断是否为GridSearchCV结果
            if hasattr(model, 'best_estimator_'):
                # 网格搜索优化的模型
                model_to_save = model.best_estimator_
                model_metrics = {
                    "best_score": -model.best_score_,
                    **metrics
                } if metrics else {"best_score": -model.best_score_}
                hyperparams = model.best_params_
                ml_type = model.best_estimator_.__class__.__name__,
            else:
                # 直接训练的单一模型
                model_to_save = model
                model_metrics = metrics if metrics else {}
                hyperparams = model.get_params()
                ml_type = model.__class__.__name__

            # 超参数保存
            from app.models.ml_models import Trainner
            params_list = list(Trainner.get_default_params(model_type).keys())

            hyperparams = {key: hyperparams.get(key) for key in params_list}
            # 序列化模型
            model_bytes = pickle.dumps(model_to_save)

            train_data_info = {
                "feature_columns": list(feature_columns),
                "target_column": target_column,
                "num_samples": len(X) if X is not None else 0,
                "normalization_params": normalization_params
            }
            model_name = model_name

            print(f"train_data_info{train_data_info}")

            # 插入数据
            sql = """
            INSERT INTO ml_models 
            (model_name, algorithm_type, model_binary, 
             model_metrics, hyperparameters, feature_list, 
             model_size, created_by, description, train_data_info)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """

            # 执行查询
            cursor.execute(sql, [
                model_name,
                ml_type,
                model_bytes,  # BYTEA类型
                json.dumps(model_metrics),  # JSONB
                json.dumps(hyperparams),    # JSONB
                json.dumps({
                    "features": list(feature_columns),
                    "target": target_column
                }),  # JSONB
                len(model_bytes),  # 模型大小
                created_by,        # 创建者
                description,       # 描述
                json.dumps(train_data_info)  # 训练数据信息
            ])

            # # 插入训练数据
            # insert_sql = """
            # INSERT INTO training_data (
            #     model_name,
            #     Pressure_Squared, Gas_Recovery_Index,
            #     Stratigraphic_Coefficients, Effective_Thickness,
            #     Logging_Permeability, Well_Test_Permeability,
            #     Formation_Pressure, AOF
            # ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            # """
            #
            # # 拼接X和y=>把y加到X的最后一列
            # df = pd.concat([X, y], axis=1)
            # print(f"打印模型保存中的数据DataFrame：\n {df}")
            #
            # # 批量插入数据
            # data_to_insert = []
            # for _, row in df.iterrows():
            #     data_to_insert.append([
            #         model_name,
            #         row.get('Pressure_Squared'),
            #         row.get('Gas_Recovery_Index'),
            #         row.get('Stratigraphic_Coefficients'),
            #         row.get('Effective_Thickness'),
            #         row.get('Logging_Permeability'),
            #         row.get('Well_Test_Permeability'),
            #         row.get('Formation_Pressure'),
            #         row.get('AOF')
            #     ])
            #
            # # 使用executemany批量插入提高性能
            # cursor.executemany(insert_sql, data_to_insert)

            conn.commit()
            print("提交成功")
            return True

        except Exception as e:
            print(f"Failed to save model to DB: {str(e)}")
            raise ValueError(f"Failed to save model to DB: {str(e)}")
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                    print("断开连接")
                except Exception as e:
                    print(f"Error closing connection: {str(e)}")

    def train_model(self, model_name, is_train_by_self, model_params=None, is_use_grid=0, well_list=None, features_list=None):
        """训练模型并保存"""
        try:
            # 这里数据处理，会直接返回特征，标签，特征列和标签名称

            # X, y, feature_col, target_col = self.preprocess_data(target_col='AOF')
            result_preprocess = self.preprocess_data(target_col='absolute_open_flow_init', well_list=well_list, features_list=features_list)
            X = result_preprocess['X']
            y = result_preprocess['y']
            feature_col, target_col = result_preprocess['feature_columns'], result_preprocess['target_column']
            normalization_params = result_preprocess['normalization_params']
            # print(X)

            trainner = Trainner(X, y, model_name, model_params, is_use_grid)
            # 这里选择判断模型
            if is_train_by_self == 1:
                # 用户自定义参数训练
                result_model = trainner.train_with_user_params()
            else:
                # 系统默认参数训练
                result_model = trainner.train_with_default_params()

            # 数据拼接X y 需要返回完整的dataFrame
            dataFrame_X = pd.DataFrame(data=X, columns=feature_col)
            dataFrame_y = pd.DataFrame(data=y, columns=[target_col])

            # 保存到数据库
            # 保存到Redis而不是直接存数据库
            save_data = {
                'model': {key: pickle.dumps(value['model']) for key, value in result_model['models_to_save'].items()},
                'model_name': model_name,
                'feature_columns': list(feature_col),
                'target_column': target_col,
                'metrics': {key: value['metrics'] for key, value in result_model['models_to_save'].items()},
                'created_by': 'user',
                'description': f"模型{model_name}训练结果",
                'X': dataFrame_X.to_dict(),
                'y': dataFrame_y.to_dict(),
                'normalization_params': normalization_params
            }

            token = save_to_redis(save_data)

            return {
                'status': 'success',
                'data': {
                    'token': token,
                    'best_model_type': result_model['best_model_name'],
                    'evaluation_results': result_model['evaluation_results']
                }
            }
        except Exception as e:
            print(traceback.format_exc())
            return {
                'status': 'error',
                'msg': "系统内部错误:"+str(e)
            }

    def get_model_info(self, model_name):
        """获取模型信息和训练数据"""
        try:

            conn = database.kingbase_connection()
            cursor = conn.cursor()

            sql = """
                SELECT model_binary, train_data_info, feature_list
                FROM ml_models
                WHERE model_name = %s
                """

            cursor.execute(sql, (model_name,))
            result = cursor.fetchone()

            return {
                'model_binary': result[0],
                'train_data_info': result[1] if result[1] else None,
                'feature_list': result[2] if result[2] else None
            }
        except Exception as e:
            raise ValueError(f"Failed to get model info: {str(e)}")
        finally:
            if 'conn' in locals():
                cursor.close()
                conn.close()

    def retrain_model(self, model_name, new_data_path):
        """重新训练模型"""
        try:
            # 获取旧模型信息
            model_info = self.get_model_info(model_name)

            # 加载旧模型
            # 统一转换为字节序列
            model_bytes = model_info['model_binary']
            if isinstance(model_bytes, memoryview):
                model_bytes = model_bytes.tobytes()  # 转换memoryview为bytes
            old_model = pickle.loads(model_bytes)

            # 加载旧数据信息
            old_data_info = model_info['feature_list']
            feature_cols = old_data_info['features']
            target_col = old_data_info['target']

            # 读取新数据
            new_df = read_uploaded_file(new_data_path)
            if new_df is None:

                return {
                    'status': 'error',
                    'msg': '文件加载失败，请重新上传正确格式文件'
                }

            # 预处理新数据(与旧数据相同的处理方式)
            for col in feature_cols:
                if not pd.api.types.is_numeric_dtype(new_df[col]):
                    mean_val = pd.to_numeric(new_df[col], errors='coerce').mean()
                    new_df[col] = pd.to_numeric(new_df[col], errors='coerce').fillna(mean_val)

            X_new = new_df[feature_cols]
            y_new = new_df[target_col]

            # 获取原来的训练数据
            target_columns = feature_cols + [target_col]
            old_df = get_training_data(model_name, target_columns)
            print(f"打印查询数据：{old_df}")

            # 确保列能对上
            X_old = old_df[feature_cols]
            y_old = old_df[target_col]

            # 合并数据(这里需要根据实际情况调整)
            X = pd.concat([X_old, X_new], ignore_index=True)
            y = pd.concat([y_old, y_new], ignore_index=True)

            # print(f"打印新数据：\n{X_new}")
            # print(f"打印旧数据：\n{X_old}")

            # 训练新模型
            trainer = Trainner(X, y, old_model.__class__())
            new_model = trainer.train_with_default_params()

            # 保存新模型
            res = self.save_model_to_db(
                model=new_model,
                model_name=model_name,
                feature_columns=feature_cols,
                target_column=target_col,
                X=X,
                y=y
            )

            return {
                'status': 'success',
                'msg': f"模型{model_name}已重新训练"
            }


        except Exception as e:
            raise ValueError(f"Retraining failed: {str(e)}")

    def confirm_save_model(self, token: str, model_type='RandomForest') -> dict:
        """从Redis获取数据并保存到正式数据库"""
        try:
            # 从Redis获取数据
            data = get_from_redis(token)
            model_name = data['model_name']
            if isModelExist(model_name):
                return {
                    'status': 'error',
                    'msg': f"模型{model_name}已经保存"
                }

            # 恢复数据格式
            X = pd.DataFrame.from_dict(data['X'])
            y = pd.DataFrame.from_dict(data['y'])

            # 保存到数据库
            self.save_model_to_db(
                model=pickle.loads(data['model'][model_type]),
                model_name=data['model_name'],
                feature_columns=data['feature_columns'],
                target_column=data['target_column'],
                metrics=data['metrics'][model_type],
                created_by=data['created_by'],
                description=data['description'],
                X=X,
                y=y,
                model_type=model_type,
                normalization_params=data['normalization_params']
            )

            return {
                'status': 'success',
                'msg': f"模型{data['model_name']}已成功保存"
            }
        except Exception as e:
            raise ValueError(f"保存失败: {str(e)}")
