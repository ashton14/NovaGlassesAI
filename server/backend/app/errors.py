"""Domain errors that map directly onto HTTP status codes (see main.py exception handler)."""

from __future__ import annotations


class AppError(Exception):
    status_code: int = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidImageError(AppError):
    status_code = 400


class UnauthorizedError(AppError):
    status_code = 401


class ImageTooLargeError(AppError):
    status_code = 413


class UnsupportedImageTypeError(AppError):
    status_code = 415


class InvalidInputError(AppError):
    """Bad ROI, FOV or other request parameter."""

    status_code = 422


class ModelUnavailableError(AppError):
    status_code = 503
