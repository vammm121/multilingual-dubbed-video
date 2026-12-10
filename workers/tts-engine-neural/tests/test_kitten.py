"""Unit tests for KittenTTS 2 preset voices and voice cloning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vd_tts_engine.engine38 import UnknownVoice
from vd_tts_engine.kitten import KittenEngine


class _FakeKittenBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.available_voices = ["Bruno", "Bella", "JapaneseTrainConductor"]

    def generate(self, text: str, **kwargs: Any) -> np.ndarray:
        self.calls.append({"text": text, **kwargs})
        return np.zeros(2400, dtype=np.float32)


def test_lists_preset_voices_and_filters_by_language() -> None:
    engine = KittenEngine()
    all_voices = engine.voices()
    assert len(all_voices) == 115
    assert any(v.id == "kittentts-Bruno" for v in all_voices)
    ja = engine.voices("ja-JP")
    assert len(ja) >= 4
    assert all(v.languages == ("ja",) for v in ja)
    ko = engine.voices("ko-KR")
    assert len(ko) >= 3
    assert all(v.languages == ("ko",) for v in ko)


def test_synthesizes_with_preset_voice_without_voice_ref(tmp_path: Path) -> None:
    engine = KittenEngine()
    fake = _FakeKittenBackend()
    engine._backend = fake

    out_wav = tmp_path / "line1.wav"
    errors = engine.synth_many(["Hello world"], [str(out_wav)], "kittentts-JapaneseTrainConductor", 1.0)
    assert errors == [None]
    assert out_wav.is_file()
    assert fake.calls == [{"text": "Hello world", "voice": "JapaneseTrainConductor"}]


def test_rejects_unknown_preset_voice() -> None:
    engine = KittenEngine()
    with pytest.raises(UnknownVoice):
        engine.validate_voice("kittentts-DoesNotExist")


def test_clip_key_differs_between_preset_voices() -> None:
    engine = KittenEngine()
    k1 = engine.clip_key("Hello", "kittentts-Bruno", language="en")
    k2 = engine.clip_key("Hello", "kittentts-Bella", language="en")
    assert k1 != k2


def test_app_allows_cloned_voice_ref_for_target_language(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import wave
    import zipfile
    from fastapi.testclient import TestClient
    from vd_tts_engine import app as app_mod

    # Create a minimal valid 6s WAV + enrollment bundle
    wav_path = tmp_path / "ref.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 24000 * 6)
    bundle = tmp_path / "profile.npz"
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.write(wav_path, "reference.wav")

    engine = KittenEngine()
    fake = _FakeKittenBackend()
    engine._backend = fake
    monkeypatch.setattr(app_mod, "_engine", engine)

    client = TestClient(app_mod.app)
    resp = client.post(
        "/synthesize-segments",
        json={
            "language": "ko",
            "voiceId": "vp_proj_test.12345678",
            "voiceRef": {"file": str(bundle), "fingerprint": "abcdef0123456789"},
            "segments": [{"id": "seg_0001", "text": "안녕하세요", "startMs": 0, "endMs": 1000}],
            "outputDir": str(tmp_path / "out"),
            "speed": 1.0,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(fake.calls) == 1
    assert "reference" in fake.calls[0]


def test_device_note_reflects_local_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    engine = KittenEngine()
    assert "first load downloads" in engine.device_note

    snap = tmp_path / "models--KittenML--kitten-tts-2" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    assert "local cache" in engine.device_note

