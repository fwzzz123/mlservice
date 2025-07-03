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
        self.model_name = model_name
        self.model_version = model_version
        self.model, self.feature_info = self.load_model_from_db(self.model_name, self.model_version)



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

            # 保存在数据库中
            prediction_id = self.save_prediction_to_db(result_df)

            # # 保存结果
            # result_path = Path('./data/temp_result/pre_result.csv')
            # result_path.parent.mkdir(parents=True, exist_ok=True)
            # result_df.to_csv(result_path, index=False)



            # 另外修改目前代码，使得预测返回给前端的数据只有20条，如果本来就没有20条，则有多少返回多少
            if len(result_df) > 20:
                result_df = result_df.head(20)

            return {
                'status': 'success',
                'data': result_df.to_dict(orient='records'),
                'message': '预测成功',
                'prediction_id': prediction_id
            }
        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }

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
            return {
                'status': 'error',
                'message': str(e)
            }



    def set_model(self, model_name, model_version):
        """动态设置模型名称和版本"""
        try:
            model, feature_info = self.load_model_from_db(model_name, model_version)
            # 原子性更新：所有属性更新成功后再修改实例状态
            self.model = model
            self.feature_info = feature_info
            self.model_name = model_name
            self.model_version = model_version
            self.required_features = feature_info.get("features", [])
            self.target_column = feature_info.get("target", "")
            return {
                'status': 'success',
                'message': f'模型已切换至 {model_name}@{model_version}'
            }
        except Exception as e:
            return {
                'status': 'error',
                'message': f'模型切换失败: {str(e)}'
            }

    def get_model_info(self):
        """获取当前模型信息"""
        try:
            return {
                'status': 'success',
                'data': {
                    'model_name': self.model_name,
                    'model_version': self.model_version,
                    'required_features': self.required_features,
                    'target_column': self.target_column
                },
                'message': '获取模型信息成功'
            }
        except Exception as e:
            return {}


    def save_prediction_to_db(self, result_df):
        """将预测结果保存到数据库"""
        try:
            conn = database.kingbase_connnection()
            cursor = conn.cursor()

            # 准备插入数据 - 将整个预测结果集作为JSON存储
            prediction_data = result_df.to_dict(orient='records')

            query = """
            INSERT INTO prediction_results (
                model_name, 
                model_version, 
                prediction_data
            ) VALUES (%s, %s, %s)
            RETURNING id
            """

            cursor.execute(query, (
                self.model_name,
                self.model_version,
                json.dumps(prediction_data)
            ))

            inserted_id = cursor.fetchone()[0]
            conn.commit()
            return inserted_id
        except Exception as e:
            # 按照数据库异常处理规范记录详细错误信息
            print(f"保存预测结果到数据库失败: {str(e)}")
            print(f"错误类型: {type(e).__name__}")
            if hasattr(e, 'pgcode'):
                print(f"PostgreSQL错误码: {getattr(e, 'pgcode', '无')}")
            print(f"完整堆栈跟踪:")
            import traceback
            traceback.print_exc()
            raise ValueError(f"数据库保存失败: {str(e)}")
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"关闭数据库连接时出错: {str(e)}")

    # ... existing code ...
    def export_prediction_result(self, prediction_id):
        """导出预测结果到Excel"""
        try:
            conn = database.kingbase_connnection()
            cursor = conn.cursor()

            query = """
            SELECT model_name, model_version, prediction_time, prediction_data
            FROM prediction_results
            WHERE id = %s
            """

            cursor.execute(query, (prediction_id,))
            result = cursor.fetchone()

            if not result:
                raise ValueError(f"未找到预测记录: {prediction_id}")

            model_name, model_version, prediction_time, prediction_data = result

            # 创建Excel文件
            from io import BytesIO
            import pandas as pd
            output = BytesIO()
            # 确保数据有效
            # print(prediction_data)
            # prediction_json = json.loads(prediction_data)

            # 处理时区问题：转换为无时区的时间字符串
            if prediction_time.tzinfo is not None:
                prediction_time_str = prediction_time.astimezone().strftime('%Y-%m-%d %H:%M:%S')
            else:
                prediction_time_str = prediction_time.strftime('%Y-%m-%d %H:%M:%S')

            print(prediction_time_str)


            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                # Sheet1: 预测结果

                # json.loads(prediction_data[0])
                df_prediction = pd.DataFrame(prediction_data)
                df_prediction.to_excel(writer, sheet_name='预测结果', index=False)

                # Sheet2: 模型信息
                print()
                df_info = pd.DataFrame([{
                    '模型名称': model_name,
                    '模型版本': model_version,
                    '预测时间': prediction_time_str
                }])
                df_info.to_excel(writer, sheet_name='模型信息', index=False)

            # 指针放在开头
            output.seek(0)
            return output

        except Exception as e:
            raise ValueError(f"导出预测结果失败: {str(e)}")
        finally:
            if 'conn' in locals():
                try:
                    cursor.close()
                    conn.close()
                except Exception as e:
                    print(f"关闭数据库连接时出错: {str(e)}")

