from flask import Blueprint, request, jsonify
from app.services.model_service import ModelService
import logging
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
        result = model_service.train_model()

        if result['status'] == 'success':
            logging.info(f"Model trained successfully: {result}")
            return jsonify(result), 200
        else:
            logging.error(f"Model training failed: {result['message']}")
            return jsonify(result), 400
    except Exception as e:
        logging.error(f"Error in model training route: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f"Internal server error: {str(e)}"
        }), 500
