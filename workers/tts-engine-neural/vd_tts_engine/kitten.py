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
from .kitten_voices import DEFAULT_VOICE, KITTEN_PRESET_VOICES, PRESET_BY_KEY
from .presets import PresetVoice, base_language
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

    @staticmethod
    def _cache_dir() -> str | None:
        return os.environ.get("HF_HOME") or os.environ.get("VD_MODEL_CACHE")

    @classmethod
    def _cached_snapshot_dir(cls, cache_dir: str | None = None) -> Path | None:
        """Return a local Hugging Face snapshot directory for MODEL_ID when already cached."""
        root = cache_dir if cache_dir is not None else cls._cache_dir()
        if not root:
            return None
        repo_dir = f"models--{MODEL_ID.replace('/', '--')}"
        base = Path(root)
        for candidate in (base / repo_dir / "snapshots", base / "hub" / repo_dir / "snapshots"):
            if not candidate.is_dir():
                continue
            for snap in candidate.iterdir():
                if snap.is_dir() and (snap / "config.json").is_file():
                    return snap
        return None

    @property
    def device_note(self) -> str:
        if self._backend is not None or self._cached_snapshot_dir() is not None:
            return "KittenTTS 2 runs on CPU from local cache (1.7B model)."
        return "KittenTTS 2 runs on CPU; first load downloads the 1.7B model."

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

            cache_dir = self._cache_dir()
            kwargs: dict[str, Any] = {"backend": "torch", "device": "cpu"}
            if cache_dir:
                kwargs["cache_dir"] = cache_dir

            if self._cached_snapshot_dir(cache_dir) is not None:
                prev_offline = os.environ.get("HF_HUB_OFFLINE")
                os.environ["HF_HUB_OFFLINE"] = "1"
                try:
                    self._backend = KittenTTS(MODEL_ID, **kwargs)
                    return
                except Exception as exc:  # noqa: BLE001 - fall back to online download if cache is partial
                    logger.warning("KittenTTS offline cache load failed (%s); retrying online.", exc)
                finally:
                    if prev_offline is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev_offline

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

    def voices(self, language: str | None = None) -> list[PresetVoice]:
        """Return built-in KittenTTS 2 preset voices, filtered by base language when given."""
        if not language:
            return list(KITTEN_PRESET_VOICES)
        want = base_language(language)
        return [v for v in KITTEN_PRESET_VOICES if any(base_language(l) == want for l in v.languages)]

    def _resolve_preset_voice(self, voice_id: str | None) -> str:
        """Resolve a catalog id ('kittentts-Bruno') or SDK name ('Bruno') to the SDK voice name."""
        raw = (voice_id or "").strip()
        if not raw:
            return DEFAULT_VOICE
        hit = PRESET_BY_KEY.get(raw.lower())
        if hit is not None:
            return hit.sdk_name
        stripped = raw[len("kittentts-") :] if raw.lower().startswith("kittentts-") else raw
        hit = PRESET_BY_KEY.get(stripped.lower())
        if hit is not None:
            return hit.sdk_name
        # Also allow voices reported dynamically by a loaded backend.
        available = getattr(self._backend, "available_voices", None)
        if isinstance(available, (list, tuple, set, dict)):
            for candidate in available:
                if str(candidate).lower() == stripped.lower():
                    return str(candidate)
        raise UnknownVoice(f"Unknown KittenTTS 2 voice '{voice_id}'.")

    def validate_voice(self, voice_id: str | None, voice_ref: Any = None) -> None:
        if voice_ref is not None:
            self._unpack_reference(voice_ref)
            return
        self._resolve_preset_voice(voice_id)

    def clip_key(self, text: str, voice_id: str | None, voice_ref: Any = None, language: str | None = None, speed: float = 1.0) -> str:
        if not (text or "").strip():
            raise ValueError("empty text")
        self.validate_voice(voice_id, voice_ref)
        if voice_ref is not None:
            voice_tag = str(voice_ref.fingerprint)
        else:
            voice_tag = f"preset:{self._resolve_preset_voice(voice_id)}"
        return clipcache.clip_key(self.variant, f"{voice_tag}|{(language or '').lower()}", text, ENGINE_VERSION)

    def synth_many(self, texts: list[str], out_paths: list[str], voice_id: str | None, speed: float, voice_ref: Any = None, language: str | None = None) -> list[BaseException | None]:
        self._ensure_loaded()
        reference: Path | None = None
        preset_voice: str | None = None
        if voice_ref is not None:
            reference, _ = self._unpack_reference(voice_ref)
        else:
            preset_voice = self._resolve_preset_voice(voice_id)
        errors: list[BaseException | None] = []
        for text, out_path in zip(texts, out_paths):
            try:
                clean = (text or "").strip()
                if not clean:
                    raise ValueError("empty text")
                with self._synth_lock:
                    if reference is not None:
                        audio = self._backend.generate(clean, reference=str(reference))
                    else:
                        audio = self._backend.generate(clean, voice=preset_voice)
                write_pcm16_wav(out_path, audio, self.sample_rate)
                errors.append(None)
            except BaseException as exc:  # keep per-segment fallback contract
                logger.warning("KittenTTS segment failed: %s", exc)
                errors.append(exc)
        return errors


def make_adapter(name: str) -> KittenEngine | None:
    return KittenEngine() if name.strip().lower() == "kittentts" else None
