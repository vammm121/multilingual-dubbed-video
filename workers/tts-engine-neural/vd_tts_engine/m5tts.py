"""M5-TTS 50M (ONNX) adapter for fast CPU multilingual voice cloning.

Uses the official FP32 ONNX bundle (``ASLP-lab/M5-TTS-50M-ONNX``, Apache-2.0)
with pure ONNX Runtime — no PyTorch, no FlashAttention, faster than real time
on a 4-core CPU (RTF ~0.65). Supports 6 languages: Chinese, English, German,
French, Japanese, and Korean at 24 kHz mono.

Enrollment bundles (``*.npz``) are auditable ZIP containers holding
``reference.wav`` and ``metadata.json`` (including ``referenceText``).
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
import urllib.request
import zipfile
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np

from . import clipcache, hfcache
from .engine import EngineUnavailable
from .engine38 import UnknownVoice
from .presets import PresetVoice, base_language, engine_threads
from .synthesis_errors import M5Truncated
from .wavio import write_pcm16_wav

hfcache.disable_shared_blob_store()

logger = logging.getLogger("vd_tts_engine.m5tts")

SAMPLE_RATE = 24_000
MODEL_ID = "ASLP-lab/M5-TTS-50M-ONNX"
MODEL_REVISION = "6a009494173b36257c1dc8611625956de08b27f3"
ENGINE_VERSION = f"m5tts-50m-onnx/{MODEL_REVISION[:8]}"
# Old M5 clip keys may point to a valid WAV that ended without EOS.
CLIP_VERSION = f"{ENGINE_VERSION}/require-eos-v1"

# Cached-codec ONNX bundle files (omits unused non-cached codec_decoder.onnx to save ~435 MB).
ONNX_FILES = (
    "manifest.json",
    "tokenizer.json",
    "text_embeddings.npy",
    "audio_embeddings.npy",
    "backbone.onnx",
    "depth_frame.onnx",
    "codec_encoder.onnx",
    "codec_decoder_cached.onnx",
    "codec_cached.json",
    "codec_identity.json",
    "checksums.json",
)

CONTROL_TOKENS = (
    "<|caption_begin|>",
    "<|caption_end|>",
    "<|lang_begin|>",
    "<|lang_end|>",
    "<|accent_begin|>",
    "<|accent_end|>",
    "<|speaker_start|>",
    "<|speaker_end|>",
)

LANG_MAP: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "de": "German",
    "fr": "French",
    "ja": "Japanese",
    "ko": "Korean",
}

DEFAULT_PRESET_ID = "m5tts-default"
DEFAULT_PRESET_URL = (
    "https://raw.githubusercontent.com/ASLP-lab/M5-TTS/"
    "7b82cece14214243c444ae857260b60f41c169b7/assets/aslp_default_voice.wav"
)
# Official verbatim transcript of assets/aslp_default_voice.wav from ASLP-lab/M5-TTS README.
DEFAULT_PRESET_TEXT = "猪携带该疾病，然后通过蚊子传染给人类。"

M5_PRESET_VOICES: tuple[PresetVoice, ...] = (
    PresetVoice(
        id=DEFAULT_PRESET_ID,
        sdk_name="default",
        display_name="M5 Default",
        gender="female",
        languages=("zh", "en", "de", "fr", "ja", "ko"),
        recommended=True,
    ),
)


def map_language(tag: str | None) -> str:
    """Map a BCP-47 language tag to M5-TTS's conditioning language name."""
    base = base_language(tag)
    if base in LANG_MAP:
        return LANG_MAP[base]
    return "English"


def _strip_control_tokens(text: str) -> str:
    out = text
    for tok in CONTROL_TOKENS:
        out = out.replace(tok, "")
    return out


def _conditioned_text(text: str, lang: str) -> str:
    clean_text = _strip_control_tokens(text)
    clean_lang = _strip_control_tokens(lang).strip()
    return (
        "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
        "<|speaker_start|>None<|speaker_end|>"
        f"<|lang_begin|>{clean_lang}<|lang_end|>{clean_text}"
    )


def _read_reference(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    import soundfile as sf  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Empty or invalid reference audio: {path}")
    if sr != sample_rate:
        divisor = gcd(int(sr), sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, int(sr) // divisor).astype(np.float32)
    audio = audio / (float(np.max(np.abs(audio))) + 1e-8)
    threshold = 0.02 if len(audio) > 10 * sample_rate else 0.015
    speech = np.flatnonzero(np.abs(audio) > threshold)
    if len(speech):
        cuts = np.flatnonzero(np.diff(speech) > int(0.15 * sample_rate))
        starts = np.r_[speech[0], speech[cuts + 1]]
        final_end = speech[-1] + 1 if len(audio) - speech[-1] - 1 >= int(0.15 * sample_rate) else len(audio)
        ends = np.r_[speech[cuts] + 1, final_end]
        audio = np.concatenate([audio[max(0, a - 1200) : min(len(audio), b + 1200)] for a, b in zip(starts, ends)])
    return np.ascontiguousarray(audio, dtype=np.float32)


class _M5OnnxRuntime:
    """Minimal FP32 ONNX Runtime wrapper for ASLP-lab/M5-TTS-50M-ONNX (cached codec)."""

    def __init__(self, root: Path, threads: int) -> None:
        import onnxruntime as ort  # noqa: PLC0415
        from tokenizers import Tokenizer  # noqa: PLC0415

        self.root = root
        self.meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.meta["sample_rate"])
        self.hop_length = int(self.meta["hop_length"])
        self.codec_meta = json.loads((root / "codec_cached.json").read_text(encoding="utf-8"))

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        self.sessions = {
            "backbone": ort.InferenceSession(str(root / "backbone.onnx"), sess_options=options, providers=providers),
            "depth_frame": ort.InferenceSession(str(root / "depth_frame.onnx"), sess_options=options, providers=providers),
            "codec_encoder": ort.InferenceSession(str(root / "codec_encoder.onnx"), sess_options=options, providers=providers),
            "codec_decoder": ort.InferenceSession(
                str(root / "codec_decoder_cached.onnx"), sess_options=options, providers=providers
            ),
        }
        self.text_embeddings = np.load(root / "text_embeddings.npy", mmap_mode="r", allow_pickle=False)
        self.audio_embeddings = np.load(root / "audio_embeddings.npy", mmap_mode="r", allow_pickle=False)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.offsets = np.arange(16) * int(self.meta["audio_vocab"])
        self._encoded_cache: dict[str, np.ndarray] = {}

    def encode_reference(self, cache_key: str, wav_path: Path) -> np.ndarray:
        cached = self._encoded_cache.get(cache_key)
        if cached is not None:
            return cached
        audio = _read_reference(wav_path, self.sample_rate)
        codes = self.sessions["codec_encoder"].run(None, {"audio": audio[None]})[0]
        codes = codes[0, :, : int(np.ceil(len(audio) / self.hop_length))].T.copy()
        if codes.ndim != 2 or codes.shape[1] != 16 or not len(codes) or np.any(codes < 0) or np.any(codes > 2047):
            raise ValueError("Invalid reference codec output")
        self._encoded_cache[cache_key] = codes
        return codes

    def infer(
        self,
        text: str,
        prompt_wav: Path,
        prompt_text: str,
        *,
        cache_key: str,
        lang: str,
        seed: int = 1234,
        max_frames: int = 500,
    ) -> np.ndarray:
        if not text.strip() or not prompt_text.strip():
            raise ValueError("Target text and reference transcript are required for M5-TTS.")
        prompt = self.encode_reference(cache_key, prompt_wav)
        sentence = _conditioned_text(prompt_text.strip() + " " + text.strip(), lang)
        ids = np.array(self.tokenizer.encode(sentence).ids, dtype=np.int64)
        prefix = self.audio_embeddings[prompt + 1 + self.offsets].sum(axis=1)
        hidden = np.concatenate((self.text_embeddings[ids], prefix), axis=0)[None]
        max_seq = int(self.meta["max_sequence"])
        context_frames = max_seq - hidden.shape[1]
        if context_frames < 16:
            raise M5Truncated("The reference and text leave too little room in the model context.")
        budget = min(max_frames, context_frames)

        past = np.empty(
            (self.meta["layers"], 2, 1, self.meta["kv_heads"], 0, self.meta["head_dim"]),
            dtype=np.float32,
        )
        positions = np.arange(hidden.shape[1], dtype=np.int64)[None]
        rng = np.random.default_rng(seed)
        generated: list[np.ndarray] = []
        min_frames = int(self.meta["min_frames"])
        audio_vocab = int(self.meta["audio_vocab"])

        for index in range(budget):
            last, past = self.sessions["backbone"].run(None, {"hidden": hidden, "positions": positions, "past": past})
            noise = rng.exponential(size=(16, 1, audio_vocab)).astype(np.float32)
            noise = np.maximum(noise, np.finfo(np.float32).tiny)
            codes, hidden = self.sessions["depth_frame"].run(
                None,
                {"hidden": last, "noise": noise, "allow_eos": np.array([index > min_frames])},
            )
            if np.all(codes == 0):
                break
            generated.append(np.clip(codes[0] - 1, 0, 2047))
            positions = positions[:, -1:] + 1
        else:
            limit = "context limit" if context_frames < max_frames else "frame limit"
            raise M5Truncated(f"The {limit} ({budget} frames) was reached before end of speech.")

        if not generated:
            raise RuntimeError("M5-TTS generated no audio frames.")

        # Decode prompt + generated frames through the stateful cached codec decoder,
        # then slice off the prompt prefix and the trailing 2400-sample lookahead pad.
        gen_arr = np.stack(generated).astype(np.int64)
        all_codes = np.concatenate((prompt.astype(np.int64), gen_arr), axis=0)
        cmeta = self.codec_meta
        codec_offset = 0
        codec_past = np.zeros((cmeta["layers"], 2, 1, cmeta["kv_heads"], 0, cmeta["head_dim"]), np.float32)
        codec_states = [np.zeros(spec["shape"], np.float32) for spec in cmeta["states"]]
        chunks: list[np.ndarray] = []
        for i in range(0, len(all_codes), 32):
            block = np.ascontiguousarray(all_codes[i : i + 32].T[None], dtype=np.int64)
            feed = dict(zip(cmeta["inputs"], [block, np.array([codec_offset], np.int64), codec_past, *codec_states]))
            pcm, codec_past, *codec_states = self.sessions["codec_decoder"].run(None, feed)
            codec_offset += block.shape[-1]
            chunks.append(pcm.reshape(-1))
        full_pcm = np.concatenate(chunks)
        out = full_pcm[len(prompt) * self.hop_length :]
        if len(out) > 2400:
            out = out[:-2400]
        if not len(out) or not np.isfinite(out).all():
            raise RuntimeError("M5-TTS codec returned invalid PCM.")
        return out.astype(np.float32)


class M5TtsEngine:
    name = "m5tts"
    variant = "m5tts-50m-onnx"
    sample_rate = SAMPLE_RATE
    supports_cloning = True
    supports_speed = False
    takes_language = True
    sdk_version = lambda self: MODEL_REVISION[:8]

    def __init__(self) -> None:
        self._backend: Any = None
        self._lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._load_error: str | None = None
        self._device = "cpu"
        self._reference_cache: dict[str, tuple[Path, str]] = {}
        self._temp_dir = Path(os.environ.get("VD_PACK_DIR", tempfile.gettempdir())) / "m5tts-references"

    @staticmethod
    def _cache_dir() -> str | None:
        return os.environ.get("HF_HOME") or os.environ.get("VD_MODEL_CACHE")

    @classmethod
    def _cached_snapshot_dir(cls, cache_dir: str | None = None) -> Path | None:
        root = cache_dir if cache_dir is not None else cls._cache_dir()
        if not root:
            return None
        repo_dir = f"models--{MODEL_ID.replace('/', '--')}"
        base = Path(root)
        for candidate in (base / repo_dir / "snapshots", base / "hub" / repo_dir / "snapshots"):
            if not candidate.is_dir():
                continue
            for snap in candidate.iterdir():
                if snap.is_dir() and (snap / "manifest.json").is_file() and (snap / "backbone.onnx").is_file():
                    return snap
        return None

    @property
    def device(self) -> str:
        return self._device

    @property
    def device_name(self) -> None:
        return None

    @property
    def device_note(self) -> str:
        if self._backend is not None or self._cached_snapshot_dir() is not None:
            return "M5-TTS 50M runs on CPU (ONNX) from local cache."
        return "M5-TTS 50M runs on CPU (ONNX); first load downloads the ~1.3 GB model."

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def available(self) -> bool:
        try:
            return (
                importlib.util.find_spec("onnxruntime") is not None
                and importlib.util.find_spec("tokenizers") is not None
                and importlib.util.find_spec("soundfile") is not None
            )
        except Exception:  # noqa: BLE001
            return False

    def loaded(self) -> bool:
        return self._backend is not None

    def warmup(self) -> None:
        try:
            self._ensure_loaded()
            self._load_error = None
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            raise

    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return
        with self._lock:
            if self._backend is not None:
                return
            if not self.available():
                raise EngineUnavailable("onnxruntime / tokenizers are not installed in the M5-TTS engine pack.")
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            cache_dir = self._cache_dir()
            snap = self._cached_snapshot_dir(cache_dir)
            model_dir: Path
            if snap is not None:
                try:
                    model_dir = Path(
                        snapshot_download(
                            MODEL_ID,
                            revision=MODEL_REVISION,
                            cache_dir=cache_dir,
                            local_files_only=True,
                            allow_patterns=list(ONNX_FILES),
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("M5-TTS offline cache load failed (%s); retrying online.", exc)
                    model_dir = Path(
                        snapshot_download(
                            MODEL_ID,
                            revision=MODEL_REVISION,
                            cache_dir=cache_dir,
                            allow_patterns=list(ONNX_FILES),
                        )
                    )
            else:
                model_dir = Path(
                    snapshot_download(
                        MODEL_ID,
                        revision=MODEL_REVISION,
                        cache_dir=cache_dir,
                        allow_patterns=list(ONNX_FILES),
                    )
                )
            self._backend = _M5OnnxRuntime(model_dir, threads=engine_threads())

    def _default_preset_reference(self) -> tuple[Path, str]:
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        target = self._temp_dir / "aslp_default_voice.wav"
        if not target.is_file() or target.stat().st_size < 1024:
            tmp = target.with_suffix(".wav.partial")
            urllib.request.urlretrieve(DEFAULT_PRESET_URL, str(tmp))  # noqa: S310
            tmp.replace(target)
        return target, DEFAULT_PRESET_TEXT

    @staticmethod
    def _fingerprint(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _unpack_reference(self, ref: Any) -> tuple[Path, str, str]:
        source = Path(str(ref.file))
        if not source.is_file():
            raise FileNotFoundError(source)
        fingerprint = str(ref.fingerprint)
        cached = self._reference_cache.get(fingerprint)
        if cached and cached[0].is_file():
            return cached[0], cached[1], fingerprint
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        target = self._temp_dir / f"{fingerprint}.wav"
        reference_text = ""
        try:
            with zipfile.ZipFile(source) as bundle:
                info = bundle.getinfo("reference.wav")
                if info.file_size > 30 * 1024 * 1024:
                    raise ValueError("enrollment reference is too large")
                with bundle.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if "metadata.json" in bundle.namelist():
                    meta = json.loads(bundle.read("metadata.json").decode("utf-8"))
                    reference_text = str(meta.get("referenceText") or "").strip()
        except zipfile.BadZipFile as exc:
            raise ValueError("invalid M5-TTS enrollment artifact") from exc
        if not reference_text:
            raise ValueError("M5-TTS enrollment artifact is missing referenceText (verbatim transcript of reference.wav).")
        self._reference_cache[fingerprint] = (target, reference_text)
        return target, reference_text, fingerprint

    def voices(self, language: str | None = None) -> list[PresetVoice]:
        if not language:
            return list(M5_PRESET_VOICES)
        want = base_language(language)
        return [v for v in M5_PRESET_VOICES if any(base_language(l) == want for l in v.languages)]

    def enroll(
        self,
        reference_path: str,
        out_path: str,
        denoise: bool = True,
        reference_text: str | None = None,
    ) -> dict[str, Any]:
        del denoise
        source = Path(reference_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        clean_text = (reference_text or "").strip()
        if not clean_text:
            raise ValueError("M5-TTS requires the verbatim transcript (referenceText) of the reference recording.")
        import wave  # noqa: PLC0415

        with wave.open(str(source), "rb") as wav:
            if wav.getnchannels() < 1 or wav.getframerate() <= 0:
                raise ValueError("reference recording has no audio")
            duration = wav.getnframes() * 1000 / wav.getframerate()
        if duration < 3_000 or duration > 15_000:
            raise ValueError("reference recording must be between 3 and 15 seconds for M5-TTS")
        fingerprint = self._fingerprint(source)
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(output.suffix + ".partial")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(source, "reference.wav")
            bundle.writestr(
                "metadata.json",
                json.dumps(
                    {
                        "engine": self.name,
                        "model": MODEL_ID,
                        "revision": MODEL_REVISION,
                        "engineVersion": ENGINE_VERSION,
                        "fingerprint": fingerprint,
                        "referenceText": clean_text,
                    },
                    sort_keys=True,
                ),
            )
        tmp.replace(output)
        return {"fingerprint": fingerprint, "engineVersion": ENGINE_VERSION, "codeFrames": 0}

    def validate_voice(self, voice_id: str | None, voice_ref: Any = None) -> None:
        if voice_ref is not None:
            self._unpack_reference(voice_ref)
            return
        raw = (voice_id or "").strip().lower()
        if raw in ("", DEFAULT_PRESET_ID, "default"):
            return
        raise UnknownVoice(f"Unknown M5-TTS voice '{voice_id}'.")

    def clip_key(
        self,
        text: str,
        voice_id: str | None,
        voice_ref: Any = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> str:
        del speed
        if not (text or "").strip():
            raise ValueError("empty text")
        self.validate_voice(voice_id, voice_ref)
        voice_tag = str(voice_ref.fingerprint) if voice_ref is not None else f"preset:{DEFAULT_PRESET_ID}"
        return clipcache.clip_key(self.variant, f"{voice_tag}|{map_language(language).lower()}", text, CLIP_VERSION)

    def synth_many(
        self,
        texts: list[str],
        out_paths: list[str],
        voice_id: str | None,
        speed: float,
        voice_ref: Any = None,
        language: str | None = None,
    ) -> list[BaseException | None]:
        del speed
        self._ensure_loaded()
        if voice_ref is not None:
            ref_wav, ref_text, cache_key = self._unpack_reference(voice_ref)
        else:
            ref_wav, ref_text = self._default_preset_reference()
            cache_key = f"preset:{DEFAULT_PRESET_ID}"
        lang_name = map_language(language)
        seed = int(hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)

        errors: list[BaseException | None] = []
        for text, out_path in zip(texts, out_paths):
            try:
                clean = (text or "").strip()
                if not clean:
                    raise ValueError("empty text")
                with self._synth_lock:
                    audio = self._backend.infer(
                        clean,
                        ref_wav,
                        ref_text,
                        cache_key=cache_key,
                        lang=lang_name,
                        seed=seed,
                    )
                write_pcm16_wav(out_path, audio, self.sample_rate)
                errors.append(None)
            except BaseException as exc:  # keep per-segment fallback contract
                logger.warning("M5-TTS segment failed: %s", exc)
                errors.append(exc)
        return errors


def make_adapter(name: str) -> M5TtsEngine | None:
    return M5TtsEngine() if name.strip().lower() == "m5tts" else None
