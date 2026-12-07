"""Per-request end-to-end timeline marks for latency profiling.

Off unless ``enable(path)`` runs before ``omlx.server`` is imported (bench
launchers only). Call sites test ``ENABLED`` first, so the off path is one
attribute load. Marks are kept in memory and written as JSON lines at exit:
one ``{"t", "tid", "key", "stage", ...}`` object per mark, ``t`` from
``time.perf_counter()`` (mach_absolute_time on macOS, one clock for every
process on the host), then one ``{"threads": {tid: [name, native_id]}}`` line.
"""

import atexit
import json
import threading
import time

ENABLED = False
_path = None
_marks: list[tuple] = []
_threads: dict[int, list] = {}


def enable(path: str) -> None:
    """Record marks from now on and write them to *path* at exit."""
    global ENABLED, _path
    _path = path
    ENABLED = True
    atexit.register(flush)


def mark(key: str | None, stage: str, **fields) -> None:
    """Record *stage* for request *key* (None: not tied to one request)."""
    tid = threading.get_ident()
    if tid not in _threads:
        _threads[tid] = [threading.current_thread().name, threading.get_native_id()]
    _marks.append((time.perf_counter(), tid, key, stage, fields))


def flush() -> None:
    """Write every mark recorded so far to the enabled path."""
    with open(_path, "w") as out:
        for t, tid, key, stage, fields in list(_marks):
            out.write(
                json.dumps({"t": t, "tid": tid, "key": key, "stage": stage, **fields})
                + "\n"
            )
        out.write(json.dumps({"threads": _threads}) + "\n")


class TraceMiddleware:
    """ASGI middleware marking the HTTP edges of requests with X-Request-Id."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        key = None
        if scope["type"] == "http":
            key = dict(scope["headers"]).get(b"x-request-id")
        if key is None:
            await self.app(scope, receive, send)
            return
        key = key.decode()
        mark(key, "http_start")
        sent = 0

        async def traced_receive():
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body"):
                mark(key, "body_end", bytes=len(message.get("body", b"")))
            return message

        async def traced_send(message):
            nonlocal sent
            if message["type"] != "http.response.body":
                mark(key, "response_start")
                await send(message)
                return
            sent += len(message.get("body", b""))
            mark(key, "send", bytes=sent)
            await send(message)
            mark(key, "sent", bytes=sent)
            if not message.get("more_body"):
                mark(key, "response_end")

        await self.app(scope, traced_receive, traced_send)
