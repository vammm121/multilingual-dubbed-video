"""Regression tests for M5's stop condition (deterministic ONNX stand-ins, no weights)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vd_tts_engine import app, clipcache
from vd_tts_engine.m5tts import DEFAULT_PRESET_ID, ENGINE_VERSION, M5TtsEngine, _M5OnnxRuntime
from vd_tts_engine.synthesis_errors import M5Truncated


def runtime(context_frames: int, eos_on: int | None):
    rt = _M5OnnxRuntime.__new__(_M5OnnxRuntime)
    # Prefix = one text token plus one reference frame.
    rt.meta = dict(max_sequence=2 + context_frames, layers=1, kv_heads=1, head_dim=1, min_frames=0, audio_vocab=2)
    rt.codec_meta = dict(layers=1, kv_heads=1, head_dim=1, states=[], inputs=["codes", "offset", "past"])
    rt.tokenizer = Mock()
    rt.tokenizer.encode.return_value = SimpleNamespace(ids=[0])
    rt.encode_reference = Mock(return_value=np.zeros((1, 16), np.int64))
    rt.text_embeddings = np.zeros((1, 1), np.float32)
    rt.audio_embeddings = np.zeros((2, 1), np.float32)
    rt.offsets = np.zeros(16, np.int64)
    rt.hop_length = 1
    rt.sessions = {name: Mock() for name in ("backbone", "depth_frame", "codec_decoder")}
    rt.sessions["backbone"].run.side_effect = lambda _, feed: (feed["hidden"][:, -1:], feed["past"])

    def depth(_, feed):
        eos = rt.sessions["depth_frame"].run.call_count == eos_on and feed["allow_eos"].item()
        return np.full((1, 16), 0 if eos else 1, np.int64), feed["hidden"]

    rt.sessions["depth_frame"].run.side_effect = depth
    rt.sessions["codec_decoder"].run.side_effect = lambda _, feed: (
        np.ones(feed["codes"].shape[-1], np.float32), feed["past"]
    )
    return rt


def infer(rt, frames: int):
    return rt.infer("line", Path("unused.wav"), "ref", cache_key="fake", lang="English", max_frames=frames)


class M5TruncationTests(unittest.TestCase):
    def test_frame_cap_without_eos_does_not_decode(self):
        rt = runtime(24, None)
        with self.assertRaisesRegex(M5Truncated, "frame limit"):
            infer(rt, 3)
        self.assertEqual(rt.sessions["depth_frame"].run.call_count, 3)
        rt.sessions["codec_decoder"].run.assert_not_called()

    def test_context_cap_without_eos_does_not_decode(self):
        rt = runtime(16, None)
        with self.assertRaisesRegex(M5Truncated, "context limit"):
            infer(rt, 20)
        self.assertEqual(rt.sessions["depth_frame"].run.call_count, 16)
        rt.sessions["codec_decoder"].run.assert_not_called()

    def test_long_prefix_stops_before_backbone_or_decode(self):
        rt = runtime(15, None)
        with self.assertRaisesRegex(M5Truncated, "context"):
            infer(rt, 20)
        rt.sessions["backbone"].run.assert_not_called()
        rt.sessions["codec_decoder"].run.assert_not_called()

    def test_eos_exactly_on_last_allowed_iteration_decodes_normally(self):
        for context, frames in [(24, 3), (16, 20)]:
            with self.subTest(context=context, frames=frames):
                budget = min(context, frames)
                rt = runtime(context, budget)
                audio = infer(rt, frames)
                self.assertEqual(len(audio), budget - 1)
                rt.sessions["codec_decoder"].run.assert_called_once()

    def test_m5_clip_key_no_longer_reuses_pre_eos_fix_cache(self):
        old = clipcache.clip_key("m5tts-50m-onnx", f"preset:{DEFAULT_PRESET_ID}|english", "line", ENGINE_VERSION)
        self.assertNotEqual(M5TtsEngine().clip_key("line", DEFAULT_PRESET_ID, language="en"), old)

    def test_batch_returns_422_without_publishing_clips_silence_or_own_partials(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cache = clipcache.cache_dir(out)
            cache.mkdir()
            other = cache / "other-request.partial.wav"
            other.write_bytes(b"unrelated")
            engine = M5TtsEngine()

            def synth(texts, paths, *args, **kwargs):
                for dest in paths:
                    Path(dest).write_bytes(b"partial")
                return [None, M5Truncated("frame limit"), None]

            req = app.SynthesizeRequest(
                language="en", voiceId=DEFAULT_PRESET_ID, outputDir=str(out),
                segments=[app.SegmentIn(id=f"seg_{i:04d}", text=f"line {i}", startMs=i*100, endMs=i*100+100)
                          for i in range(1, 4)],
            )
            with patch.object(app, "_engine", engine), patch.object(engine, "synth_many", side_effect=synth):
                response = app.synthesize_segments(req)
            self.assertEqual(response.status_code, 422)
            error = json.loads(response.body)["error"]
            self.assertEqual(error["code"], "M5_TTS_TRUNCATED")
            self.assertIn("seg_0002", error["message"])
            self.assertEqual(list(cache.iterdir()), [other])
            self.assertEqual(list(out.glob("segment_*.wav")), [])
