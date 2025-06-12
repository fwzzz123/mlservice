# app/api/data_routes.py

from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os
import pandas as pd

from app.services.data_service import read_uploaded_file
from app.config import Config

bp = Blueprint('data_routes', __name__)

@bp.route("/upload", methods=["POST"])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "未找到文件，请使用 multipart/form-data 形式上传"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(Config.RAW_DATA_DIR, filename)
    os.makedirs(Config.RAW_DATA_DIR, exist_ok=True)
    file.save(save_path)

    try:
        df = read_uploaded_file(save_path)
        return jsonify({
            "filename": filename,
            "preview": df.head(5).to_dict(orient="records"),
            "columns": list(df.columns),
            "message": "文件上传并解析成功"
        }), 200
    except Exception as e:
        return jsonify({"error": f"文件读取失败: {str(e)}"}), 500
