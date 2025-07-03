from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os
from app.services.prediction_service import PredictionService
from app.config import Config
import logging

bp = Blueprint('prediction', __name__)

prediction_service = PredictionService()
@bp.route('/predict', methods=['POST'])
def predict():
    """预测API"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "请上传CSV或Excel文件"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "未选择文件"}), 400

        # 获取模型参数
        model_name = request.form.get('model_name', prediction_service.get_model_info()['data']['model_name'])
        model_version = request.form.get('model_version', prediction_service.get_model_info()['data']['model_version'])
        set_result = prediction_service.set_model(model_name, model_version)

        if set_result['status'] != 'success':
            return jsonify(set_result), 400

        # 保存临时文件
        filename = secure_filename(file.filename)
        temp_path = os.path.join(Config.UPLOAD_TEMP_DIR, filename)
        os.makedirs(Config.UPLOAD_TEMP_DIR, exist_ok=True)

        file.save(temp_path)

        # 执行预测 需要传入参数来设置模型名称和版本

        result = prediction_service.predict(temp_path)

        # 清理临时文件
        os.remove(temp_path)

        if result['status'] == 'success':
            return jsonify(result), 200
        else:
            return jsonify(result), 400

    except Exception as e:
        logging.error(f"预测失败: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f"预测失败: {str(e)}"
        }), 500

@bp.route('/getTrainFeatures', methods=['Post'])
def getTrainFeatures():
    """获取训练特征"""
    try:
        model_name = request.form.get('model_name', prediction_service.get_model_info()['data']['model_name'])
        model_version = request.form.get('model_version', prediction_service.get_model_info()['data']['model_version'])

        set_result = prediction_service.set_model(model_name, model_version)
        if set_result['status'] != 'success':
            return jsonify(set_result), 400

        result = prediction_service.get_train_features()
        if result['status'] == 'success':
            return jsonify(result), 200
        else:
            return jsonify(result), 400
    except Exception as e:
        logging.error(f"获取训练特征失败: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f"获取训练特征失败: {str(e)}"
        }), 500


@bp.route('/exportPrediction', methods=['POST'])
def export_prediction():
    """导出预测结果API"""
    try:
        prediction_id = request.form.get('prediction_id')
        if not prediction_id:
            return jsonify({"error": "缺少预测ID参数"}), 400

        # 获取Excel文件流
        excel_stream = prediction_service.export_prediction_result(prediction_id)

        # 创建响应对象
        from flask import make_response
        response = make_response(excel_stream.getvalue())
        response.headers['Content-Type'] = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        response.headers['Content-Disposition'] = f'attachment; filename=prediction_{prediction_id}.xlsx'

        return response

    except Exception as e:
        logging.error(f"导出预测结果失败: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f"导出预测结果失败: {str(e)}"
        }), 500


