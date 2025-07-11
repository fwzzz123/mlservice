from flask import make_response, jsonify

class JsonResponse:
    def __init__(self, status, msg, data=None):
        self.status = status
        self.msg = msg
        self.data = data

    @classmethod
    def success(cls, status="success", msg=None, data=None):

        return jsonify(cls(status, msg, data).to_dict())

    @classmethod
    def error(cls, status="error", msg=None, data=None):
        return jsonify(cls(status, msg, data).to_dict())

    def to_dict(self):
        return {
            "status": self.status,
            "msg": self.msg,
            "data": self.data
        }