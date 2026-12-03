"""Định nghĩa lỗi nghiệp vụ trả về cho client dưới dạng JSON thống nhất."""


class ExtractError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message

    def to_dict(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}
