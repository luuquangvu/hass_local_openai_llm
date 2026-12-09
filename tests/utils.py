"""Shared helpers for integration tests."""

from __future__ import annotations

import httpx2
import openai

_MODELS_URL = "http://localhost:8000/v1/models"


def _request() -> httpx2.Request:
    """Return a request used to build OpenAI client errors."""
    return httpx2.Request("GET", _MODELS_URL)


def authentication_error() -> openai.AuthenticationError:
    """Return a 401 client error."""
    return openai.AuthenticationError(
        "Unauthorized",
        response=httpx2.Response(401, request=_request()),
        body=None,
    )


def not_found_error() -> openai.NotFoundError:
    """Return a 404 client error."""
    return openai.NotFoundError(
        "Not Found",
        response=httpx2.Response(404, request=_request()),
        body=None,
    )


def connection_error() -> openai.APIConnectionError:
    """Return a connection error."""
    return openai.APIConnectionError(request=_request())
