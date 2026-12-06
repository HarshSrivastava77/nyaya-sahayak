import hmac
from ipaddress import ip_address

from fastapi import Request
from slowapi.util import get_remote_address

from nyaya.config import Settings


def trusted_visitor(headers: dict[str, str], settings: Settings) -> str | None:
    headers = {key.lower(): value for key, value in headers.items()}
    secret = settings.ui_proxy_key.get_secret_value()
    supplied = headers.get("x-nyaya-proxy-key", "")
    if not secret or not hmac.compare_digest(secret, supplied):
        return None
    try:
        return str(ip_address(headers.get("x-nyaya-client-ip", "")))
    except ValueError:
        return None


def rate_identity(request: Request, settings: Settings) -> str:
    return trusted_visitor(dict(request.headers), settings) or get_remote_address(request)
