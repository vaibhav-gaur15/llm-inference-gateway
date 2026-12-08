from fastapi import Request
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """An error returned to the client in the OpenAI error shape."""

    def __init__(self, status: int, message: str, type_: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.headers = headers or {}


async def api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": exc.message, "type": exc.type}},
        status_code=exc.status,
        headers=exc.headers,
    )
