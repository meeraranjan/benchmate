"""Live hand-centre tracking, viewed in a browser.

    uv run python scripts/hand_test.py                          # webcam /dev/video0
    uv run python scripts/hand_test.py --source local:1         # another webcam
    uv run python scripts/hand_test.py --source phone_overhead  # a station camera, turned upright
    uv run python scripts/hand_test.py --source clip.mp4        # video file
    uv run python scripts/hand_test.py --source photo.jpg       # one image, saved annotated

Open http://127.0.0.1:8802 to watch. Hand centres print in the terminal. Ctrl+C quits.
The phone frame is turned 90 degrees counter-clockwise before detection (--no-rotate to
keep it raw), so printed pixels match the images scripts/assist.py saves.
"""

import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import cyclopts
import numpy as np

from skills.assist import upright
from skills.hand_tracker import HandTracker, draw_hands

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
app = cyclopts.App(help=__doc__)


class Latest:
    jpeg: bytes = b""


def serve(latest: Latest, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<body style='margin:0;background:#111'><img src=/stream style='max-width:100%'>")
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    if latest.jpeg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + latest.jpeg + b"\r\n")
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


async def frames(source: str):
    """Yield BGR frames from a webcam, a video file or a station camera."""
    if source.startswith("local:") or Path(source).is_file():
        capture = cv2.VideoCapture(int(source[6:]) if source.startswith("local:") else source)
        if not capture.isOpened():
            raise SystemExit(f"cannot open {source} (check: ls /dev/video*)")
        try:
            while True:
                ok, frame = await asyncio.to_thread(capture.read)
                if not ok:
                    return
                yield frame
        finally:
            capture.release()
    else:
        from hebbian_rua import StationClient

        async with StationClient() as station:
            while True:
                jpeg = (await station.camera_jpeg(source)).jpeg
                yield cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


@app.default
async def main(
    *, source: str = "local:0", port: int = 8802, max_hands: int = 2, rotate: bool | None = None
) -> None:
    """
    Parameters
    ----------
    rotate: Turn frames 90 degrees counter-clockwise. Default: only for phone_overhead.
    """
    turn = source == "phone_overhead" if rotate is None else rotate
    path = Path(source)
    if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
        image = cv2.imread(source)
        image = upright(image) if turn else image
        with HandTracker(video=False, max_hands=max_hands) as tracker:
            hands = tracker.detect(image)
        for hand in hands:
            print(f"{hand.handedness}: centre ({hand.centre[0]:.0f}, {hand.centre[1]:.0f}) box {hand.box}")
        out = path.with_name(path.stem + "_hands.jpg")
        cv2.imwrite(str(out), draw_hands(image, hands))
        print(f"{len(hands)} hand(s); saved {out}")
        return
    latest = Latest()
    server = serve(latest, port)
    print(f"watch http://127.0.0.1:{port}  (Ctrl+C to quit)")
    count, spent, reported = 0, 0.0, time.monotonic()
    try:
        with HandTracker(max_hands=max_hands) as tracker:
            async for frame in frames(source):
                frame = upright(frame) if turn else frame
                began = time.monotonic()
                hands = await asyncio.to_thread(tracker.detect, frame)
                spent += time.monotonic() - began
                count += 1
                latest.jpeg = cv2.imencode(".jpg", draw_hands(frame, hands))[1].tobytes()
                if time.monotonic() - reported > 0.5:
                    centres = ", ".join(f"({h.centre[0]:.0f}, {h.centre[1]:.0f})" for h in hands)
                    print(f"{count / (time.monotonic() - reported):4.1f} fps, detect {spent / count * 1000:3.0f} ms,"
                          f" hands: {centres or 'none'}", flush=True)
                    count, spent, reported = 0, 0.0, time.monotonic()
    finally:
        server.shutdown()


if __name__ == "__main__":
    app()
