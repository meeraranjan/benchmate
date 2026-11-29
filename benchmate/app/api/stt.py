"""Speech to text on the server, for browsers whose Web Speech API cannot work (Chromium has
no Google speech keys, Firefox has no API). The HUD records a push-to-talk clip with
MediaRecorder and POSTs it to /stt; Gemini transcribes it.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "Transcribe exactly what the person says in this short clip. They are talking to a robot "
    "arm on a workbench (e.g. 'stop', 'continue', 'pass me a motor', 'hold my board at 45 "
    "degrees'). Reply with only the words, no quotes. If nothing is said, reply with nothing."
)
_client = None


async def transcribe(audio: bytes, mime_type: str = "audio/webm") -> str:
    global _client
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    if _client is None:
        load_dotenv(ROOT / ".env")
        _client = genai.Client()
    settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text())
    response = await _client.aio.models.generate_content(
        model=settings["model"],
        contents=[PROMPT, types.Part.from_bytes(data=audio, mime_type=mime_type)],
        config=types.GenerateContentConfig(max_output_tokens=256,
                                           thinking_config=types.ThinkingConfig(thinking_level="low")),
    )
    return (response.text or "").strip().strip('"')
