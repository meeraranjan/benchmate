"""FastAPI routes for BenchMate (AGENTS.md §5.11).

The HTTP layer is thin: it validates input, publishes the user's chat line, and hands the
work to the orchestrator through a `Bridge`. It never touches the arm.

    POST /command      202  text or voice in -> classify -> orchestrator; returns the robot's
                            first chat reply ("reply") if it comes within REPLY_WAIT_S
    POST /resume       202  CONTROL continue/done
    POST /estop        200  returned only after bench.stop() finished
    POST /reset        202  new task session (runs in the background)
    GET  /state             get_state() snapshot
    GET  /stream            SSE: a snapshot, recent history, then every bus event, plus
                            named `event: frame` messages (base64 JPEG, VIDEO_FPS);
                            `?video=0` turns the frames off
    GET  /video             MJPEG (alias /video_feed), kept as a fallback
    GET  /camera            the full-window camera page (static/camera.html)
    POST /debug/hand   202  mock/sim only

Errors always come back as JSON: {"error": "<code>", "detail": ...}.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.schemas import Accepted, CommandIn, CommandOut, DebugHandIn, EstopOut
from app.contracts import Event, EventBus, EventType

log = logging.getLogger("benchmate.api")

BENCH_ROOT = Path(__file__).resolve().parents[2]  # benchmate/
STATIC_DIR = BENCH_ROOT / "static"
SAFETY_DIR = BENCH_ROOT / "data" / "safety"

# Time we wait for the orchestrator before answering with 504. The work itself is shielded
# and keeps running: cancelling a half-done stop or command is worse than answering late.
COMMAND_TIMEOUT_S = 2.0
RESUME_TIMEOUT_S = 2.0
ESTOP_TIMEOUT_S = 5.0
REPLY_WAIT_S = 1.5  # after on_command returns, how long /command waits for a robot chat line

SSE_HEARTBEAT_S = 15.0
SSE_REPLAY = 100  # recent events re-sent after the snapshot, so a reload keeps the chat
SSE_REPLAY_TYPES = {
    EventType.CHAT, EventType.QUESTION, EventType.TASK, EventType.SKILL,
    EventType.INVENTORY, EventType.SAFETY, EventType.PHASE, EventType.CONTRACT,
}
VIDEO_FPS = 10


@dataclass
class Bridge:
    """What the HTTP layer needs from the orchestrator. Signatures from AGENTS.md §5.11."""

    get_state_fn: Callable[[], dict]
    get_frame_fn: Callable[[], bytes | None]  # latest annotated JPEG
    on_command_fn: Callable[[str, str], Awaitable[dict]]  # returns {"accepted","kind","verb"}
    on_resume_fn: Callable[[], Awaitable[None]]
    on_estop_fn: Callable[[], Awaitable[None]]
    on_reset_fn: Callable[[], Awaitable[None]]
    on_debug_hand_fn: Callable[[bool], None] | None = None


def api_error(status: int, code: str, detail: Any = None) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": code, "detail": detail})


_STATUS_CODES = {404: "not_found", 405: "method_not_allowed", 409: "conflict", 504: "timeout"}


def create_app(bridge: Bridge, bus: EventBus) -> FastAPI:
    app = FastAPI(title="BenchMate", docs_url="/docs", redoc_url=None)
    background: set[asyncio.Task] = set()  # keeps fire-and-forget tasks alive

    # ---- helpers ------------------------------------------------------------------------

    def publish_error(text: str) -> None:
        log.error(text)
        with suppress(Exception):
            bus.publish(EventType.LOG, "hud", {"level": "error", "text": text})

    def report_late_failure(name: str) -> Callable[[asyncio.Task], None]:
        def _done(task: asyncio.Task) -> None:
            if not task.cancelled() and task.exception() is not None:
                publish_error(f"{name} failed after timeout: {task.exception()!r}")
        return _done

    async def call_bridge(name: str, fn: Callable[..., Awaitable[Any]], *args: Any,
                          timeout: float) -> Any:
        task = asyncio.ensure_future(fn(*args))
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout)
        except TimeoutError:
            task.add_done_callback(report_late_failure(name))
            publish_error(f"{name} did not finish within {timeout:.1f}s")
            raise api_error(504, f"{name}_timeout", f"no answer from the orchestrator in {timeout:.1f}s")
        except HTTPException:
            raise
        except Exception as exc:
            publish_error(f"{name} failed: {exc!r}")
            raise api_error(500, f"{name}_failed", str(exc))

    def spawn(name: str, coro: Awaitable[Any]) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        task.set_name(name)
        background.add(task)
        task.add_done_callback(background.discard)
        task.add_done_callback(report_late_failure(name))
        return task

    def snapshot_event() -> Event:
        try:
            return Event(EventType.SNAPSHOT, "hud", bridge.get_state_fn())
        except Exception as exc:
            publish_error(f"get_state failed: {exc!r}")
            return Event(EventType.LOG, "hud", {"level": "error", "text": f"state unavailable: {exc}"})

    # ---- error handlers -----------------------------------------------------------------

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            body = exc.detail
        else:
            body = {"error": _STATUS_CODES.get(exc.status_code, "http_error"), "detail": exc.detail}
        return JSONResponse(body, status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        detail = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "")} for e in exc.errors()]
        return JSONResponse({"error": "invalid_request", "detail": detail}, status_code=422)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        publish_error(f"{request.method} {request.url.path} crashed: {exc!r}")
        return JSONResponse({"error": "internal_error", "detail": str(exc)}, status_code=500)

    # ---- page and files -----------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            raise api_error(404, "not_found", "static/index.html is missing")
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/camera", include_in_schema=False)
    async def camera() -> FileResponse:
        page = STATIC_DIR / "camera.html"
        if not page.is_file():
            raise api_error(404, "not_found", "static/camera.html is missing")
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")
    app.mount("/data/safety", StaticFiles(directory=SAFETY_DIR, check_dir=False), name="safety")

    # ---- commands -----------------------------------------------------------------------

    @app.post("/command", status_code=202, response_model=CommandOut)
    async def command(body: CommandIn) -> CommandOut:
        # Subscribe before publishing, so a reply the orchestrator sends synchronously inside
        # on_command is not missed. The reply still goes to every /stream client as usual.
        events = bus.subscribe()
        pending = asyncio.ensure_future(anext(events))
        await asyncio.sleep(0)  # let the subscription register its queue
        try:
            bus.publish(EventType.CHAT, "hud", {"role": "user", "text": body.text, "source": body.source})
            result = await call_bridge("command", bridge.on_command_fn, body.text, body.source,
                                       timeout=COMMAND_TIMEOUT_S)
            try:
                out = CommandOut(**result)
            except Exception as exc:
                publish_error(f"on_command returned {result!r}")
                raise api_error(500, "bad_bridge_reply", str(exc))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + REPLY_WAIT_S
            while (remaining := deadline - loop.time()) > 0:
                done, _ = await asyncio.wait({pending}, timeout=remaining)
                if not done:
                    break
                event = pending.result()
                if event.type == EventType.CHAT and event.payload.get("role") == "robot":
                    out.reply = event.payload.get("text")
                    break
                pending = asyncio.ensure_future(anext(events))
            return out
        finally:
            pending.cancel()
            with suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                await pending
            with suppress(Exception):
                await events.aclose()

    @app.post("/resume", status_code=202, response_model=Accepted)
    async def resume() -> Accepted:
        await call_bridge("resume", bridge.on_resume_fn, timeout=RESUME_TIMEOUT_S)
        return Accepted()

    @app.post("/estop", status_code=200, response_model=EstopOut)
    async def estop() -> EstopOut:
        # 200 only once bench.stop() returned. A 504/500 here means "not confirmed".
        await call_bridge("estop", bridge.on_estop_fn, timeout=ESTOP_TIMEOUT_S)
        return EstopOut()

    #redundant
    @app.post("/reset", status_code=202, response_model=Accepted)
    async def reset() -> Accepted:
        # Re-detecting the inventory takes seconds, so accept now and report through the bus.
        if any(t.get_name() == "reset" and not t.done() for t in background):
            raise api_error(409, "reset_in_progress", "a reset is already running")
        spawn("reset", bridge.on_reset_fn())
        return Accepted()

    @app.post("/debug/hand", status_code=202, response_model=Accepted)
    async def debug_hand(body: DebugHandIn) -> Accepted:
        if bridge.on_debug_hand_fn is None:
            raise api_error(404, "not_available", "hand injection is mock/sim only")
        try:
            bridge.on_debug_hand_fn(body.in_zone)
        except Exception as exc:
            publish_error(f"debug_hand failed: {exc!r}")
            raise api_error(500, "debug_hand_failed", str(exc))
        return Accepted()

    # ---- reads --------------------------------------------------------------------------

    @app.get("/state")
    async def state() -> dict:
        try:
            return bridge.get_state_fn()
        except Exception as exc:
            publish_error(f"get_state failed: {exc!r}")
            raise api_error(503, "state_unavailable", str(exc))

    @app.get("/stream")
    async def stream(request: Request, video: bool = True) -> StreamingResponse:
        return StreamingResponse(
            _sse(request, video),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    frame_failing = False

    def video_frame() -> str | None:
        """One `event: frame` SSE message, or None if there is no frame right now.

        Frames are made per connection and never published on the bus, so they don't fill
        the bus history or the replay, and they carry no `id:` (Last-Event-ID is untouched).
        """
        nonlocal frame_failing
        try:
            jpeg = bridge.get_frame_fn()
            frame_failing = False
        except Exception as exc:
            if not frame_failing:  # report once per outage, not ten times a second
                publish_error(f"get_frame failed: {exc!r}")
            frame_failing = True
            return None
        if not jpeg:
            return None
        data = {"type": str(EventType.FRAME), "ts": time.time(),
                "payload": {"jpeg_b64": base64.b64encode(jpeg).decode("ascii")}}
        return f"event: frame\ndata: {json.dumps(data)}\n\n"

    async def _sse(request: Request, video: bool) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        events = bus.subscribe()
        pending = asyncio.ensure_future(anext(events))
        await asyncio.sleep(0)  # let the subscription register its queue before we snapshot
        try:
            yield "retry: 2000\n\n"
            yield _sse_frame(snapshot_event())
            for event in bus.recent(SSE_REPLAY, SSE_REPLAY_TYPES):
                yield _sse_frame(event)  # may repeat a queued event; the page dedupes by id
            period = 1.0 / VIDEO_FPS
            next_frame = loop.time()
            last_sent = loop.time()
            while True:
                now = loop.time()
                if video and now >= next_frame:
                    next_frame = max(next_frame + period, now)
                    if (msg := video_frame()) is not None:
                        yield msg
                        last_sent = now
                    continue
                wait = (next_frame - now) if video else SSE_HEARTBEAT_S
                done, _ = await asyncio.wait({pending}, timeout=wait)
                if await request.is_disconnected():
                    break
                if done:
                    yield _sse_frame(pending.result())
                    last_sent = loop.time()
                    pending = asyncio.ensure_future(anext(events))
                elif loop.time() - last_sent >= SSE_HEARTBEAT_S:
                    yield ": ping\n\n"
                    last_sent = loop.time()
        finally:
            pending.cancel()
            with suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                await pending
            with suppress(Exception):
                await events.aclose()

    async def _mjpeg(request: Request) -> AsyncIterator[bytes]:
        period = 1.0 / VIDEO_FPS
        failing = False
        while not await request.is_disconnected():
            try:
                frame = bridge.get_frame_fn()
                failing = False
            except Exception as exc:
                if not failing:  # report once per outage, not ten times a second
                    publish_error(f"get_frame failed: {exc!r}")
                failing, frame = True, None
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
            await asyncio.sleep(period)

    @app.get("/video")
    @app.get("/video_feed", include_in_schema=False)
    async def video(request: Request) -> StreamingResponse:
        return StreamingResponse(
            _mjpeg(request),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache"},
        )

    return app


def _sse_frame(event: Event) -> str:
    return f"id: {event.id}\ndata: {json.dumps(event.to_dict(), default=str)}\n\n"
