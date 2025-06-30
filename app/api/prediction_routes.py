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

        # 保存临时文件
        filename = secure_filename(file.filename)
        temp_path = os.path.join(Config.UPLOAD_TEMP_DIR, filename)
        os.makedirs(Config.UPLOAD_TEMP_DIR, exist_ok=True)

        file.save(temp_path)

        # 执行预测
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
