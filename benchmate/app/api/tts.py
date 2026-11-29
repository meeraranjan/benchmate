"""Server-side text to speech for the HUD's spoken replies, with Kokoro-82M (Apache 2.0).

Kokoro runs locally on the CPU through ONNX Runtime (the `kokoro-onnx` package, the same
engine Pipecat's KokoroTTSService uses). No API key and no network after the model download.
About 0.3-0.6 s per reply on a laptop CPU, several times faster than real time.

Setup (from benchmate/), files land in the git-ignored models/ folder:

    pip install onnxruntime espeakng-loader phonemizer-fork
    pip install --no-deps kokoro-onnx          # add --ignore-requires-python on Python 3.14
    curl -fL -o models/kokoro-v1.0.int8.onnx \\
      https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx
    curl -fL -o models/voices-v1.0.bin \\
      https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

Settings (config/settings.yaml, all optional):

    tts: {engine: kokoro, model: models/kokoro-v1.0.int8.onnx, voices: models/voices-v1.0.bin,
          voice: af_heart, speed: 1.05, lang: en-us}

If the package or the model files are missing, `status()` says why and the HUD falls back to
the browser's own speechSynthesis.
"""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("benchmate.tts")

BENCH_ROOT = Path(__file__).resolve().parents[2]  # benchmate/
DEFAULTS: dict[str, Any] = {
    "engine": "kokoro",
    "model": "models/kokoro-v1.0.int8.onnx",
    "voices": "models/voices-v1.0.bin",
    "voice": "af_heart",
    "speed": 1.05,
    "lang": "en-us",
}
MAX_CHARS = 400
CACHE_SIZE = 64


def load_settings() -> dict:
    """The `tts:` block of config/settings.yaml over the defaults."""
    settings = dict(DEFAULTS)
    try:
        import yaml

        data = yaml.safe_load((BENCH_ROOT / "config" / "settings.yaml").read_text()) or {}
        settings.update(data.get("tts") or {})
    except Exception as exc:  # no yaml or no file: the defaults still work
        log.debug("tts settings not read: %r", exc)
    return settings


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BENCH_ROOT / path


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class KokoroTTS:
    """Lazy-loaded Kokoro voice. All methods are safe to call from the event loop."""

    def __init__(self, settings: dict | None = None) -> None:
        self.settings = {**DEFAULTS, **(settings or {})}
        self._model: Any = None
        self._error: str | None = None
        self._load_lock = threading.Lock()
        self._run_lock = asyncio.Lock()  # one synthesis at a time: it is CPU-bound anyway
        self._cache: OrderedDict[tuple, bytes] = OrderedDict()

    # ---- loading ---------------------------------------------------------------------------

    def _load(self) -> Any:
        with self._load_lock:
            if self._model is not None or self._error is not None:
                return self._model
            try:
                from kokoro_onnx import Kokoro
            except Exception as exc:
                self._error = f"kokoro-onnx is not installed ({exc.__class__.__name__}); see app/api/tts.py"
                return None
            model, voices = _path(self.settings["model"]), _path(self.settings["voices"])
            missing = [str(p.relative_to(BENCH_ROOT)) for p in (model, voices) if not p.is_file()]
            if missing:
                self._error = f"model files missing: {', '.join(missing)} (download steps in app/api/tts.py)"
                return None
            try:
                self._model = Kokoro(str(model), str(voices))
            except Exception as exc:
                self._error = f"Kokoro failed to load: {exc!r}"
                return None
            log.info("Kokoro TTS loaded (%s, voice %s)", model.name, self.settings["voice"])
            return self._model

    async def status(self) -> dict:
        """Loads the model on first call (about 0.5 s, off the event loop)."""
        model = await asyncio.to_thread(self._load)
        voices: list[str] = []
        if model is not None:
            try:
                voices = sorted(model.get_voices())
            except Exception:
                voices = []
        return {
            "available": model is not None,
            "engine": "kokoro" if model is not None else None,
            "voice": self.settings["voice"],
            "voices": voices,
            "reason": self._error,
        }

    # ---- synthesis -------------------------------------------------------------------------

    async def synthesize(self, text: str, voice: str | None = None, speed: float | None = None) -> bytes:
        """WAV bytes (16-bit mono, 24 kHz). Raises RuntimeError if TTS is unavailable."""
        text = " ".join(text.split())[:MAX_CHARS]
        voice = voice or self.settings["voice"]
        speed = float(speed or self.settings["speed"])
        key = (text, voice, round(speed, 2))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        model = await asyncio.to_thread(self._load)
        if model is None:
            raise RuntimeError(self._error or "TTS unavailable")
        async with self._run_lock:
            samples, rate = await asyncio.to_thread(
                model.create, text, voice=voice, speed=speed, lang=self.settings["lang"])
        audio = _wav_bytes(np.asarray(samples, dtype=np.float32), int(rate))
        self._cache[key] = audio
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return audio


_engine: KokoroTTS | None = None


def get_engine() -> KokoroTTS:
    global _engine
    if _engine is None:
        _engine = KokoroTTS(load_settings())
    return _engine
