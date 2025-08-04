import traceback

from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os

from app.services.data_service import isModelExist, model_list, get_model_training_data, get_model_metadata, \
    get_all_models_and_features
from app.response import AppResponse
from app.services.prediction_service import PredictionService, get_model_list_by_features
from app.config import Config
import logging
from flask import make_response

bp = Blueprint('prediction', __name__)


@bp.route('/predict', methods=['POST'])
def predict():
    """预测API"""
    try:
        data = request.get_json()

        if "well_list" not in data:
            return AppResponse.JsonResponse.error(status="error", msg='井列表不能为空'), 400

        if "model_name" not in data:
            return AppResponse.JsonResponse.error(status="error", msg='模型名称不能为空'), 400

        if "pre_name" not in data:
            return AppResponse.JsonResponse.error(status="error", msg='预测名称不能为空'), 400

        well_list = data['well_list']
        model_name = data['model_name']
        if not isModelExist(model_name):
            return AppResponse.JsonResponse.error(status="error", msg=f"模型{model_name}不存在"), 400
        pre_name = data['pre_name']


        # 将纯如模型设置为使用模型
        # 获取模型参数
        prediction_service = PredictionService()
        prediction_service.set_model(model_name)

        # 执行预测 需要传入参数来设置模型名称和版本
        result = prediction_service.predict(well_list, pre_name)

        if result['status'] == 'success':
            return AppResponse.JsonResponse.success(status="success", msg="预测成功", data=result['data']), 200
        else:
            return AppResponse.JsonResponse.success(status=result['status'], msg=result['msg']), 400

    except Exception as e:
        logging.error(f"预测失败: {str(e)}")
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(status="error", msg="服务内部问题"), 500

@bp.route('/getTrainFeatures', methods=['Post'])
def getTrainFeatures():
    """获取训练特征"""
    try:

        model_name = request.form.get('model_name')
        if not isModelExist(model_name):
            return AppResponse.JsonResponse.error(status="error", msg=f"模型{model_name}不存在"), 400

        # 设置模型
        prediction_service = PredictionService()
        prediction_service.set_model(model_name)
        # 获取训练特征
        result = prediction_service.get_train_features()

        return AppResponse.JsonResponse.success(status="success", msg="获取训练特征成功", data=result['data'])
    except Exception as e:
        logging.error(f"获取训练特征失败: {str(e)}")
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(status="error", msg="服务内部问题:获取训练特征失败"), 500

@bp.route('/exportPrediction', methods=['POST'])
def export_prediction():
    """导出预测结果API"""
    try:
        pre_name = request.form.get('pre_name')
        print(pre_name)
        if not pre_name:
            return AppResponse.JsonResponse.error(status="error", msg="缺少预测名称参数"), 400

        # 获取Excel文件流
        prediction_service = PredictionService()
        result = prediction_service.export_prediction_result(pre_name)

        if result['status'] == 'error':
            return AppResponse.JsonResponse.success(status="error", msg=result['msg']), 400
        else:
            # 创建响应对象
            excel_stream = result['data']
            response = make_response(excel_stream.getvalue())
            response.headers['Content-Type'] = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
            # 对文件名进行URL编码以避免latin-1编码错误
            from urllib.parse import quote
            filename = f'prediction_{pre_name}.xlsx'
            response.headers['Content-Disposition'] = f'attachment; filename*=UTF-8\'\'{quote(filename)}'
            return response

    except Exception as e:
        logging.error(f"导出预测结果失败: {str(e)}")
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(status="error", msg="服务内部问题"), 500

@bp.route('/getModelList', methods=['GET'])
def get_model_list():
    """获取模型列表"""
    try:
        result = model_list()
        return AppResponse.JsonResponse.success(status="success", msg="获取模型列表成功", data=result)
    except Exception as e:
        logging.error(f"获取模型列表失败: {str(e)}")
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(status="error", msg="服务内部问题"), 500

@bp.route('/getModelDetails', methods=['POST'])
def get_model_details():
    try:
        model_name = request.form.get('model_name')

        if not model_name:
            return AppResponse.JsonResponse.error(status="error", msg="缺少模型名称参数"), 400

        if not isModelExist(model_name):
            return AppResponse.JsonResponse.error(status="error", msg=f"模型{model_name}不存在"), 400

        # 获取模型元数据
        metadata = get_model_metadata(model_name)

        return AppResponse.JsonResponse.success(
            status="success",
            msg="获取模型详情成功",
            data={
                "model_metrics": metadata["model_metrics"],
                "feature_list": metadata["initial_features"],
                "target": metadata["target"],
                "hyperparameters": metadata["hyperparameters"]
            }
        )

    except ValueError as e:
        logging.error(f"获取模型详情失败: {str(e)}")
        return AppResponse.JsonResponse.error(status="error", msg=str(e)), 400

    except Exception as e:
        logging.error(f"请求处理失败: {str(e)}")
        return AppResponse.JsonResponse.error(status="error", msg="服务内部问题"), 500

@bp.route('/getModelListByFeatures', methods=['POST'])
def get_model_list_by_data():
    try:
        data = request.get_json()
        feature_list = list(data.get('feature_list'))
        origin_data = get_all_models_and_features()
        result = get_model_list_by_features(origin_data, feature_list)
        return AppResponse.JsonResponse.success(status="success", msg="获取模型列表成功", data=result)
    except Exception as e:
        print(traceback.format_exc())
        logging.error(f"获取模型列表失败: {str(e)}")
        return AppResponse.JsonResponse.error(status="error", msg="服务内部问题"), 500

