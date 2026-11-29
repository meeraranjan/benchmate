"""Read the phone straight from a LiveKit room, for when the station cannot see it.

A restarted station opens a new room; a phone still streaming to the old one keeps working
this way without reconnecting. Needs `uv run --with livekit --with livekit-api` and the
LIVEKIT_* keys in .env. Subscribe only: nothing is published.
"""

import asyncio
import os
import uuid
from pathlib import Path

import cv2
import numpy as np

ENV = Path(__file__).resolve().parents[1] / ".env"
IDENTITY = "phone_overhead"


def _keys() -> dict[str, str]:
    lines = (l.split("=", 1) for l in ENV.read_text().splitlines() if "=" in l and not l.startswith("#"))
    return {**{k.strip(): v.strip().strip("\"'") for k, v in lines}, **os.environ}


async def grab(room_name: str, size: tuple[int, int], timeout: float = 20.0) -> np.ndarray:
    """One BGR frame of `size` (width, height) from the phone in `room_name`."""
    from livekit import api, rtc

    keys = _keys()
    token = (
        api.AccessToken(keys["LIVEKIT_API_KEY"], keys["LIVEKIT_API_SECRET"])
        .with_identity(f"assist-{uuid.uuid4().hex[:8]}")
        .with_grants(api.VideoGrants(room_join=True, room=room_name, can_publish=False, can_publish_data=False))
        .to_jwt()
    )
    room = rtc.Room()
    found = asyncio.get_running_loop().create_future()

    @room.on("track_subscribed")
    def on_track(track, publication, participant):
        if participant.identity == IDENTITY and track.kind == rtc.TrackKind.KIND_VIDEO and not found.done():
            found.set_result(track)

    turns = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}

    async def read() -> np.ndarray:
        await room.connect(keys["LIVEKIT_URL"], token)
        stream = rtc.VideoStream(await found, capacity=1)
        count = 0
        async for event in stream:
            rgb = event.frame.convert(rtc.VideoBufferType.RGB24)
            frame = cv2.cvtColor(np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3), cv2.COLOR_RGB2BGR)
            if int(event.rotation) in turns:
                frame = cv2.rotate(frame, turns[int(event.rotation)])
            count += 1
            # The first frames arrive small or blocky while the stream ramps up.
            if count > 15 and (frame.shape[1], frame.shape[0]) == size:
                return frame
        raise RuntimeError("the phone stream ended")

    try:
        return await asyncio.wait_for(read(), timeout)
    finally:
        await room.disconnect()
