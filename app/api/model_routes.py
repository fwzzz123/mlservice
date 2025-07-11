from flask import Blueprint, request

from app.utils import database
from app.response import AppResponse
from app.services.model_service import ModelService

from werkzeug.utils import secure_filename
import os
from app.config import Config
import logging
import traceback
from app.services.data_service import isModelExist

model_service = ModelService()
bp = Blueprint('model_routes', __name__)
@bp.route('/train', methods=['POST'])
def train_model():
    """训练模型API"""

    try:
        # 当客户端没有传入路径时，使用第二参数作为默认路径
        '''
        这里处理的比较见简单，直接调用本地的数据进行训练，故而用户不需要传任何东西。
        后续需要做修该，肯定不能直接这样。
        '''
        # 确保请求内容是JSON格式
        if not request.is_json:
            return AppResponse.JsonResponse.error(msg="请求内容必须是JSON格式"), 400

        data = request.get_json()
        # 验证嵌套JSON结构
        if 'model_params' not in data or not isinstance(data['model_params'], dict):
            return AppResponse.JsonResponse.error(msg="缺少或格式错误的model_params参数"), 400

        model_name = data['model_name']
        if isModelExist(model_name):
            return AppResponse.JsonResponse.error(status="error", msg=f"模型{model_name}已经存在，请重新名命"), 400

        # 调用服务层处理
        result = model_service.train_model(
            model_name=data['model_name'],
            is_train_by_self=data['is_train_by_self'],
            model_params=data['model_params']
        )

        if result['status'] == 'success':
            logging.info(f"Model trained successfully: {result}")
            return AppResponse.JsonResponse.success(data=result['data']), 200
        else:
            logging.error(f"Model training failed: {result['msg']}")
            return AppResponse.JsonResponse.error(msg=result['msg']), 400
    except Exception as e:
        logging.error(f"Error in model training route: {str(e)}")
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(msg=f"服务内部问题"), 500


@bp.route('/retrain', methods=['POST'])
def retrain_model():
    """重新训练模型API"""
    try:
        if 'file' not in request.files:
            # jsonify({"error": "请上传CSV或Excel文件"}), 400
            return AppResponse.JsonResponse.error(msg="请上传CSV或Excel文件"), 400

        file = request.files['file']
        if file.filename == '':
            # jsonify({"error": "未选择文件"}), 400
            return AppResponse.JsonResponse.error(msg="未选择文件")

        model_name = request.form.get('model_name')

        if not database.isModelExist(model_name=model_name):
            return AppResponse.JsonResponse.error(msg=f"f模型{model_name}不存在"), 400

        filename = secure_filename(file.filename)

        temp_path = os.path.join(Config.UPLOAD_TEMP_DIR, filename)
        os.makedirs(Config.UPLOAD_TEMP_DIR, exist_ok=True)

        file.save(temp_path)

        if not all([model_name, temp_path]):
            return AppResponse.JsonResponse.error(msg="请填写完整参数信息"), 400

        result = model_service.retrain_model(model_name, temp_path)
        # 移除临时文件
        os.remove(temp_path)

        if result['status'] == 'success':
            return AppResponse.JsonResponse.error(msg=result['msg']), 400
        else:
            return AppResponse.JsonResponse.error(msg=result['msg']), 400
    except Exception as e:
        logging.error(f"Error in model retraining route: {str(e)}")
        # 打印错误堆栈
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(msg=f"服务内部问题"), 500

@bp.route('/deleteModel', methods=['POST'])
def delete_model():
    """删除模型API"""
    try:
        model_name = request.form.get('model_name')
        if not model_name:
            return AppResponse.JsonResponse.error(msg="没有传入模型名称"), 400

        if not database.isModelExist(model_name=model_name):
            return AppResponse.JsonResponse.error(msg=f"模型{model_name}不存在"), 400

        result = database.delete_model(model_name)

        if result:
            return AppResponse.JsonResponse.success(msg=f"模型{model_name}删除成功")
    except Exception as e:
        logging.error(f"Error in model deletion route: {str(e)}")
        # 打印错误堆栈
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(msg=f"服务内部问题"), 500

@bp.route('/confirmSave', methods=['POST'])
def confirm_save():
    """确认保存模型API"""
    try:
        token = request.form.get('token')

        result = model_service.confirm_save_model(token)

        if result['status'] == 'success':
            return AppResponse.JsonResponse.success(msg=result['msg']), 200
        else:
            return AppResponse.JsonResponse.error(msg=result['msg']), 400
    except Exception as e:
        logging.error(f"Error in model confirmation route: {str(e)}")
        print(traceback.format_exc())
        return AppResponse.JsonResponse.error(msg=f"服务内部问题"), 500