from flask import Blueprint, jsonify

bp = Blueprint('health_check', __name__)

@bp.route("/ping", methods=["GET"])
def ping():
    return jsonify({"message": "pong"})
