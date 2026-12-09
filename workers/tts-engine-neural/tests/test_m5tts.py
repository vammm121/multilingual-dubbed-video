"""Unit tests for M5-TTS 50M (ONNX) adapter."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vd_tts_engine.engine38 import UnknownVoice, VoiceRef
from vd_tts_engine.m5tts import DEFAULT_PRESET_ID, M5TtsEngine, map_language


class _FakeM5Backend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "text": text,
                "prompt_wav": str(prompt_wav),
                "prompt_text": prompt_text,
                "cache_key": cache_key,
                "lang": lang,
                "seed": seed,
            }
        )
        return np.zeros(2400, dtype=np.float32)


def _make_wav(path: Path, seconds: float = 5.0) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * int(24000 * seconds))


def test_lists_default_preset_for_6_languages_and_excludes_vi() -> None:
    engine = M5TtsEngine()
    assert len(engine.voices()) == 1
    assert engine.voices()[0].id == DEFAULT_PRESET_ID
    for lang in ("zh-CN", "en-US", "de-DE", "fr-FR", "ja-JP", "ko-KR"):
        assert len(engine.voices(lang)) == 1
    assert engine.voices("vi-VN") == []
    assert map_language("ko-KR") == "Korean"
    assert map_language("ja-JP") == "Japanese"
    assert map_language("zh-CN") == "Chinese"


def test_enroll_and_synth_cloned_voice(tmp_path: Path) -> None:
    engine = M5TtsEngine()
    fake = _FakeM5Backend()
    engine._backend = fake

    ref_wav = tmp_path / "sample.wav"
    _make_wav(ref_wav, 6.0)
    bundle = tmp_path / "profile.npz"

    with pytest.raises(ValueError, match="referenceText"):
        engine.enroll(str(ref_wav), str(bundle), reference_text="")

    enrolled = engine.enroll(str(ref_wav), str(bundle), reference_text="Hello, this is a reference clip.")
    assert enrolled["fingerprint"]
    ref = VoiceRef(file=str(bundle), fingerprint=enrolled["fingerprint"])

    out_wav = tmp_path / "out.wav"
    errors = engine.synth_many(["안녕하세요"], [str(out_wav)], "vp_test", 1.0, voice_ref=ref, language="ko-KR")
    assert errors == [None]
    assert out_wav.is_file()
    assert len(fake.calls) == 1
    assert fake.calls[0]["prompt_text"] == "Hello, this is a reference clip."
    assert fake.calls[0]["lang"] == "Korean"


def test_rejects_unknown_preset_voice() -> None:
    engine = M5TtsEngine()
    with pytest.raises(UnknownVoice):
        engine.validate_voice("m5tts-nonexistent")


def test_device_note_reflects_local_onnx_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    engine = M5TtsEngine()
    assert "first load downloads" in engine.device_note

    snap = tmp_path / "models--ASLP-lab--M5-TTS-50M-ONNX" / "snapshots" / "6a009494"
    snap.mkdir(parents=True)
    (snap / "manifest.json").write_text("{}", encoding="utf-8")
    (snap / "backbone.onnx").write_bytes(b"fake")
    assert "local cache" in engine.device_note
