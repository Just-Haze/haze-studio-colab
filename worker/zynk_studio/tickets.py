"""Download tickets. The page asks (with the bearer token) for a ticket, then points the browser's own download at
/api/file/<ticket>, which carries no header. A ticket is 32 random bytes, bound to one job, and valid for 120 s from issue. It
may be used repeatedly in that time, because a browser resumes or retries a download with Range requests on the same link."""
import secrets
import threading
import time
from typing import Callable

TTL_S = 120
MAX_OUTSTANDING = 200


class Tickets:
    def __init__(self, ttl: float = TTL_S, clock: Callable[[], float] = time.monotonic):
        self.ttl, self.clock = ttl, clock
        self._items: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def issue(self, job_id: str) -> str:
        now = self.clock()
        with self._lock:
            for t in [t for t, (_, exp) in self._items.items() if exp <= now]:
                del self._items[t]
            if len(self._items) >= MAX_OUTSTANDING:  # a runaway page cannot grow this without bound
                del self._items[min(self._items, key=lambda t: self._items[t][1])]
            ticket = secrets.token_hex(32)
            self._items[ticket] = (job_id, now + self.ttl)
            return ticket

    def redeem(self, ticket: str) -> str | None:
        """The job id the ticket was made for, as often as asked until it expires. None when it is unknown or expired."""
        with self._lock:
            item = self._items.get(ticket) if isinstance(ticket, str) else None
            if item is not None and item[1] <= self.clock():
                del self._items[ticket]
                item = None
        return item[0] if item else None

    def revoke_job(self, job_id: str) -> None:
        with self._lock:
            for t in [t for t, (j, _) in self._items.items() if j == job_id]:
                del self._items[t]
