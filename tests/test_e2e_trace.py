import json
import threading

import pytest
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from omlx import e2e_trace


@pytest.fixture
def trace(monkeypatch, tmp_path):
    monkeypatch.setattr(e2e_trace, "_marks", [])
    monkeypatch.setattr(e2e_trace, "_threads", {})
    monkeypatch.setattr(e2e_trace, "_path", str(tmp_path / "trace.jsonl"))
    return tmp_path / "trace.jsonl"


async def _stream(request):
    await request.body()

    async def body():
        yield b"data: 1\n\n"
        yield b"data: 22\n\n"

    return StreamingResponse(body(), media_type="text/event-stream")


def _client():
    app = Starlette(routes=[Route("/s", _stream, methods=["POST"])])
    app.add_middleware(e2e_trace.TraceMiddleware)
    return TestClient(app)


def test_off_by_default():
    assert e2e_trace.ENABLED is False


def test_flush_writes_marks_then_threads(trace):
    e2e_trace.mark("c1", "handler", tokens=3)
    e2e_trace.mark(None, "step")
    e2e_trace.flush()
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [(m["key"], m["stage"]) for m in lines[:2]] == [
        ("c1", "handler"),
        (None, "step"),
    ]
    assert lines[0]["tokens"] == 3
    assert lines[0]["t"] <= lines[1]["t"]
    [(name, native_id)] = lines[2]["threads"].values()
    assert name == "MainThread"
    assert native_id == threading.get_native_id()


def test_middleware_marks_http_edges_with_cumulative_bytes(trace):
    response = _client().post("/s", content=b"{}", headers={"X-Request-Id": "c1"})
    assert response.text == "data: 1\n\ndata: 22\n\n"
    marks = [(m[2], m[3], m[4].get("bytes")) for m in e2e_trace._marks]
    stages = [stage for _, stage, _ in marks]
    assert {key for key, _, _ in marks} == {"c1"}
    assert stages[:3] == ["http_start", "body_end", "response_start"]
    assert stages[-1] == "response_end"
    sent = [nbytes for _, stage, nbytes in marks if stage == "sent"]
    assert sent[:2] == [9, 19]


def test_middleware_ignores_requests_without_id(trace):
    assert _client().post("/s", content=b"{}").status_code == 200
    assert e2e_trace._marks == []
