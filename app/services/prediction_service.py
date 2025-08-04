import pandas as pd

import pickle

from app.services import data_service
from app.services.data_service import read_uploaded_file
from app.utils import database

import json

from io import BytesIO

from app.utils.feature_engineering import get_property_from_db_fields, get_db_fields_from_property, feature_enhancement
from app.utils.tool import is_subset


class PredictionService:
    def __init__(self):

        # 从数据库获取模型和特征信息
        self.model_name = None
        self.model, self.feature_info = None, None

        # 设置必要的特征
        self.required_features = None
        self.target_column = None
        self.en_features = None

        # 训练集归一化参数
        self.stds = None
        self.means = None


    def load_model_from_db(self, model_name):
        """从数据库加载模型和特征信息"""
        try:
            conn = database.kingbase_connection()
            cursor = conn.cursor()
            print("连接成功")

            # 使用简单SQL语句测试
            cursor.execute("SELECT 1")
            test_result = cursor.fetchone()
            print(f"测试查询成功: {test_result}")

            # 使用"""直接创建sql语句，无需sql.SQL语句，后者甚至会报错，内容是访问了空指针
            query = """
            SELECT model_binary, train_data_info 
            FROM ml_models 
            WHERE model_name = %s
            """
            # 使用元组传递参数
            cursor.execute(query, (model_name,))
            # print("查询成功")
            result = cursor.fetchone()
            # print(result)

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
        # 判断df的列是否存在空值,如果有则获取所在列的名称,并组成列表
        missing_cols = None
        if df.isnull().values.any():
            missing_cols = [col for col in df.columns if df[col].isnull().values.any()]
            # 转化为中文
            missing_cols = get_property_from_db_fields(missing_cols)



        # 如果这里返回的是字典，则说明有缺失特征，返回错误信息
        if missing_cols:
            return {
                'status': 'error',
                'data': None,
                'msg': f'以下特征列存在空值:{missing_cols}'
            }

        # 把特征换成统一的中文
        df.columns = get_property_from_db_fields(df.columns)

        df = df.astype('float')

        # 将数据转化为有效数据，比如字符串转化为数值
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                mean_val = pd.to_numeric(df[col], errors='coerce').mean()
                # 切片时 尽量使用中间变量去保存切片成果
                series = pd.to_numeric(df.loc[:, col], errors='coerce').fillna(mean_val)
                df.loc[:, col] = series


        # 特征加强f
        X_en = feature_enhancement(df)
        df = X_en[self.en_features]

        # 归一化
        # print(f"归一化前{df}")
        for col in self.en_features:
            if self.stds.get(col):
                df[col] = (df[col] - self.means[col]) / self.stds[col]

        # print(f"归一化后{df}")

        return df.values

    def predict(self, well_list, pre_name):
        """执行预测流程"""
        try:
            # 采用文件读取的方式获取需要预测的值
            initial_features_transformed = get_db_fields_from_property(self.required_features)
            df = data_service.get_well_info_by_wellId(well_list=well_list, feature_cols=initial_features_transformed)
            print(f"df1:{df}")

            features = self.validate_features(df)
            # 判断features是不是字典
            if isinstance(features, dict):
                return features
            print(f"df2:{df}")


            # 预测
            predictions = self.model.predict(features)

            # 拼接结果
            result_df = df.copy()
            result_df[self.target_column] = predictions

            # print("井名")
            # print(result_df)

            # 只保留模型使用的特征和预测结果
            result_columns = self.required_features + [self.target_column]
            result_df = result_df[result_columns]
            result_df["井名"] = well_list

            # 保存在数据库中
            self.save_prediction_to_db(result_df, pre_name)

            # 另外修改目前代码，使得预测返回给前端的数据只有20条，如果本来就没有20条，则有多少返回多少
            if len(result_df) > 20:
                result_df = result_df.head(20)

            data = {
                'predictions_data': result_df.to_dict(orient='records'),
                'pre_name': pre_name
            }

            return {
                'status': 'success',
                'data': data,
                'message': '预测成功',
            }
        except Exception as e:
            raise ValueError(f"预测失败: {str(e)}")

    def get_train_features(self):
        # return self.required_features
        try:
            train_features = self.required_features
            return {
                'status': 'success',
                'data': train_features,
                'message': '获取特征列表成功'
            }
        except Exception as e:
            raise ValueError(f"获取特征列表失败: {str(e)}")

    def set_model(self, model_name):
        """动态设置模型名称和版本"""
        try:
            model, feature_info = self.load_model_from_db(model_name)
            print(feature_info)
            # 原子性更新：所有属性更新成功后再修改实例状态
            self.model = model
            self.feature_info = feature_info
            self.model_name = model_name
            self.required_features = feature_info.get("initial_features", [])
            self.en_features = feature_info.get("feature_columns", [])

            self.target_column = feature_info.get("target_column", "")
            self.stds = feature_info.get("normalization_params").get("stds")
            print(f"方差打印{self.stds}")
            self.means = feature_info.get("normalization_params").get("means")

            return True
        except Exception as e:
            raise ValueError(f"设置模型失败: {str(e)}")

    def get_model_info(self):
        """获取当前模型信息"""
        try:
            return {
                'status': 'success',
                'data': {
                    'model_name': self.model_name,
                    'required_features': self.required_features,
                    'target_column': self.target_column
                },
                'message': '获取模型信息成功'
            }
        except Exception as e:
            return {}


    def save_prediction_to_db(self, result_df, pre_name):
        """将预测结果保存到数据库"""
        try:
            conn = database.kingbase_connection()
            cursor = conn.cursor()

            # 准备插入数据 - 将整个预测结果集作为JSON存储
            prediction_data = result_df.to_dict(orient='records')

            query = """
            INSERT INTO prediction_results (
                pre_name,
                model_name, 
                prediction_data
            ) VALUES (%s, %s, %s)
            RETURNING id
            """

            cursor.execute(query, (
                pre_name,
                self.model_name,
                json.dumps(prediction_data)
            ))

            conn.commit()
            return True
        except Exception as e:
            # 按照数据库异常处理规范记录详细错误信息
            raise ValueError(f"预测结果保存在数据库保存失败: {str(e)}")
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"关闭数据库连接时出错: {str(e)}")

    def export_prediction_result(self, pre_name):
        """导出预测结果到Excel"""
        try:
            conn = database.kingbase_connection()
            cursor = conn.cursor()

            query = """
            SELECT model_name, prediction_time, prediction_data
            FROM prediction_results
            WHERE pre_name = %s
            """

            cursor.execute(query, (pre_name,))
            result = cursor.fetchone()

            if not result:
                return {
                    'status': 'error',
                    'msg': f'名称为{pre_name}预测结果不存在'
                }

            model_name, prediction_time, prediction_data = result
            print(prediction_data)

            # 处理时区问题：转换为无时区的时间字符串
            if prediction_time.tzinfo is not None:
                prediction_time_str = prediction_time.astimezone().strftime('%Y-%m-%d %H:%M:%S')
            else:
                prediction_time_str = prediction_time.strftime('%Y-%m-%d %H:%M:%S')

            # print(prediction_time_str)

            # 创建Excel文件
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                # Sheet1: 预测结果
                df_prediction = pd.DataFrame(prediction_data)
                df_prediction.to_excel(writer, sheet_name='预测结果', index=False)

                # Sheet2: 模型信息
                df_info = pd.DataFrame([{
                    '模型名称': model_name,
                    '预测时间': prediction_time_str
                }])
                df_info.to_excel(writer, sheet_name='模型信息', index=False)

            # 指针放在开头
            output.seek(0)
            return {
                'status': 'success',
                'data': output,
                'msg': '导出预测结果成功'
            }

        except Exception as e:
            raise ValueError(f"导出预测结果失败: {str(e)}")
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"关闭数据库连接时出错: {str(e)}")


def get_model_list_by_features(origin_data, feature_list):
    res = []

    for key in origin_data.keys():
        print(f"key:{key}, vale:{origin_data[key]}")
        if is_subset(origin_data[key], feature_list):
            res.append(key)
    return res