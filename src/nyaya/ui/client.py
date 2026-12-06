from collections.abc import Iterator

import httpx

from nyaya.api.schemas import Mode, StreamEvent
from nyaya.config import Settings
from nyaya.models import AskRequest


class ApiUnavailable(RuntimeError):
    pass


class ApiClient:
    def __init__(self, settings: Settings, visitor_ip: str | None = None) -> None:
        self.settings = settings
        self.visitor_ip = visitor_ip

    def stream(self, question: str, mode: Mode) -> Iterator[StreamEvent]:
        payload = AskRequest(question=question)
        try:
            with (
                httpx.Client(
                    transport=httpx.HTTPTransport(retries=2),
                    timeout=httpx.Timeout(self.settings.api_timeout_seconds, connect=5),
                ) as client,
                client.stream(
                    "POST",
                    self.settings.api_url.rstrip("/") + "/ask/stream",
                    params={"mode": mode},
                    json=payload.model_dump(mode="json"),
                    headers=(
                        {
                            "X-Nyaya-Client-IP": self.visitor_ip,
                            "X-Nyaya-Proxy-Key": self.settings.ui_proxy_key.get_secret_value(),
                        }
                        if self.visitor_ip
                        else {}
                    ),
                ) as response,
            ):
                if response.status_code != 200:
                    raise ApiUnavailable(
                        f"API returned HTTP {response.status_code}. "
                        "Check service availability or wait before retrying."
                    )
                final = False
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        event = StreamEvent.model_validate_json(line[6:])
                        if event.error:
                            delay = event.error.retry_after
                            raise ApiUnavailable(
                                event.error.detail
                                + (f" Retry after {delay} seconds." if delay else "")
                            )
                        final = final or event.event == "final"
                        yield event
                if not final:
                    raise ApiUnavailable("Connection ended before a complete answer arrived")
        except httpx.HTTPError:
            raise ApiUnavailable(
                "Cannot reach the API. Check that the service is running."
            ) from None
