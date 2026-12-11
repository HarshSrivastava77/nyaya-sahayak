import time


class CallLimitReached(RuntimeError):
    pass


class CallBudget:
    def __init__(self, limit: int, interval_seconds: float) -> None:
        self.limit = limit
        self.interval_seconds = interval_seconds
        self.used = 0
        self.slept = 0.0
        self.last_call: float | None = None

    def reserve(self) -> None:
        if self.used >= self.limit:
            raise CallLimitReached("Call allowance reached; rerun the same command to resume")
        if self.last_call is not None:
            delay = self.interval_seconds - (time.monotonic() - self.last_call)
            if delay > 0:
                time.sleep(delay)
                self.slept += delay
        self.used += 1
        self.last_call = time.monotonic()
