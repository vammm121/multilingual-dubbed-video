"""KittenTTS 2 adapter for multilingual in-context voice cloning.

Unlike the preset adapters, KittenTTS keeps the enrolled reference recording as
an auditable, portable artifact.  The ``*.npz`` profile file is a ZIP container
for compatibility with the profile bundle format; it contains reference.wav
and metadata.json, not an arbitrary pickle or executable model state.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Any

from . import clipcache
from .engine import EngineUnavailable
from .engine38 import UnknownVoice
from .wavio import write_pcm16_wav

logger = logging.getLogger("vd_tts_engine.kitten")

SAMPLE_RATE = 24_000
MODEL_ID = "KittenML/kitten-tts-2"
ENGINE_VERSION = "kittenml-0.9.9/kitten-tts-2"


class KittenEngine:
    name = "kittentts"
    variant = "kittentts-2"
    sample_rate = SAMPLE_RATE
    supports_cloning = True
    supports_speed = False
    takes_language = True
    sdk_version = lambda self: "0.9.9"

    def __init__(self) -> None:
        self._backend: Any = None
        self._lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._load_error: str | None = None
        self._device = "cpu"
        self._reference_cache: dict[str, Path] = {}
        self._temp_dir = Path(os.environ.get("VD_PACK_DIR", tempfile.gettempdir())) / "kittentts-references"

    @property
    def device(self) -> str:
        return self._device

    @property
    def device_name(self) -> None:
        return None

    @property
    def device_note(self) -> str:
        return "KittenTTS 2 voice cloning runs on CPU; first load downloads the 1.7B model."

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def available(self) -> bool:
        try:
            return importlib.util.find_spec("kittenml") is not None
        except Exception:
            return False

    def loaded(self) -> bool:
        return self._backend is not None

    def warmup(self) -> None:
        try:
            self._ensure_loaded()
            self._load_error = None
        except Exception as exc:
            self._load_error = str(exc)
            raise

    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return
        with self._lock:
            if self._backend is not None:
                return
            if not self.available():
                raise EngineUnavailable("kittenml is not installed in this engine pack.")
            from kittenml import KittenTTS  # noqa: PLC0415

            cache_dir = os.environ.get("HF_HOME") or os.environ.get("VD_MODEL_CACHE")
            kwargs: dict[str, Any] = {"backend": "torch", "device": "cpu"}
            if cache_dir:
                kwargs["cache_dir"] = cache_dir
            self._backend = KittenTTS(MODEL_ID, **kwargs)

    @staticmethod
    def _fingerprint(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _unpack_reference(self, ref: Any) -> tuple[Path, str]:
        source = Path(str(ref.file))
        if not source.is_file():
            raise FileNotFoundError(source)
        fingerprint = str(ref.fingerprint)
        target = self._reference_cache.get(fingerprint)
        if target and target.is_file():
            return target, fingerprint
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        target = self._temp_dir / f"{fingerprint}.wav"
        try:
            with zipfile.ZipFile(source) as bundle:
                info = bundle.getinfo("reference.wav")
                if info.file_size <= 30 * 1024 * 1024:
                    with bundle.open(info) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                else:
                    raise ValueError("enrollment reference is too large")
        except zipfile.BadZipFile as exc:
            raise ValueError("invalid KittenTTS enrollment artifact") from exc
        self._reference_cache[fingerprint] = target
        return target, fingerprint

    def enroll(self, reference_path: str, out_path: str, denoise: bool = True) -> dict[str, Any]:
        source = Path(reference_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        # Validate the input before creating a profile artifact. Kitten's model
        # expects a single-speaker WAV reference, ideally 5-30 seconds long.
        import wave

        with wave.open(str(source), "rb") as wav:
            if wav.getnchannels() < 1 or wav.getframerate() <= 0:
                raise ValueError("reference recording has no audio")
            duration = wav.getnframes() * 1000 / wav.getframerate()
        if duration < 5_000 or duration > 30_000:
            raise ValueError("reference recording must be between 5 and 30 seconds")
        fingerprint = self._fingerprint(source)
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(output.suffix + ".partial")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(source, "reference.wav")
            bundle.writestr("metadata.json", json.dumps({
                "engine": self.name,
                "model": MODEL_ID,
                "engineVersion": ENGINE_VERSION,
                "fingerprint": fingerprint,
            }, sort_keys=True))
        tmp.replace(output)
        return {"fingerprint": fingerprint, "engineVersion": ENGINE_VERSION, "codeFrames": 0}

    def validate_voice(self, voice_id: str | None, voice_ref: Any = None) -> None:
        if voice_ref is None:
            raise UnknownVoice("KittenTTS 2 requires an enrolled reference voice; it has no preset voice in VideoDubber.")
        self._unpack_reference(voice_ref)

    def clip_key(self, text: str, voice_id: str | None, voice_ref: Any = None, language: str | None = None, speed: float = 1.0) -> str:
        if not (text or "").strip():
            raise ValueError("empty text")
        self.validate_voice(voice_id, voice_ref)
        return clipcache.clip_key(self.variant, f"{voice_ref.fingerprint}|{(language or '').lower()}", text, ENGINE_VERSION)

    def synth_many(self, texts: list[str], out_paths: list[str], voice_id: str | None, speed: float, voice_ref: Any = None, language: str | None = None) -> list[BaseException | None]:
        self._ensure_loaded()
        reference, _ = self._unpack_reference(voice_ref)
        errors: list[BaseException | None] = []
        for text, out_path in zip(texts, out_paths):
            try:
                clean = (text or "").strip()
                if not clean:
                    raise ValueError("empty text")
                with self._synth_lock:
                    audio = self._backend.generate(clean, reference=str(reference))
                write_pcm16_wav(out_path, audio, self.sample_rate)
                errors.append(None)
            except BaseException as exc:  # keep per-segment fallback contract
                logger.warning("KittenTTS segment failed: %s", exc)
                errors.append(exc)
        return errors


def make_adapter(name: str) -> KittenEngine | None:
    return KittenEngine() if name.strip().lower() == "kittentts" else None
