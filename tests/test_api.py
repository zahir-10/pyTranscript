"""Integration tests for the HTTP and WebSocket API.

By default the real models are replaced with lightweight fakes, so the suite runs
in seconds on any machine (no GPU, no model downloads). The fakes exercise the
full request path: auth, rate limiting, validation, streaming encoders, the
WebSocket protocol and the streaming VAD/endpointing logic.

Set RUN_MODEL_TESTS=1 to also run a real Kokoro -> Whisper round trip.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import threading
from collections.abc import Iterator

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.main import create_app
from app.rate_limit import RateLimiter
from app.services.audio import float_to_pcm16, pcm16_to_float, wav_header
from app.services.stt_engine import STTEngine, TranscriptionResult
from app.services.tts_engine import TTSEngine, Voice

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}


# ============================================================================ fakes
class FakeTTSEngine(TTSEngine):
    name = "fake"
    sample_rate = 24000
    voice_aliases = {"alloy": "af_heart"}
    CHUNK_SAMPLES = 2400  # 100 ms
    CHUNKS = 3

    def load(self) -> None:
        self._loaded = True

    def list_voices(self) -> list[Voice]:
        return [
            Voice("af_heart", "Heart", "female", "American", "en-US", "fake", "Hello there."),
            Voice("bm_george", "George", "male", "British", "en-GB", "fake", "Hello there."),
        ]

    def generate(self, text: str, voice: str, speed: float, cancel: threading.Event) -> Iterator[np.ndarray]:
        t = np.arange(self.CHUNK_SAMPLES) / self.sample_rate
        tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        for _ in range(self.CHUNKS):
            if cancel.is_set():
                return
            yield tone


class FakeSTTEngine(STTEngine):
    """Returns a fixed transcript; uses an energy-based VAD instead of Silero."""

    TEXT = "hello world"

    def load(self) -> None:
        self.model = object()
        self.calls: list[dict] = []

    def transcribe(self, audio, **kwargs) -> TranscriptionResult:  # type: ignore[override]
        self.calls.append(kwargs)
        if isinstance(audio, np.ndarray):
            duration = audio.size / 16000
        else:
            data, sr = sf.read(audio)
            duration = len(data) / sr
        return TranscriptionResult(
            text=self.TEXT,
            language=kwargs.get("language") or "en",
            language_probability=0.99,
            duration=round(duration, 3),
            duration_after_vad=round(duration, 3),
            segments=[
                {"id": 1, "start": 0.0, "end": round(duration, 3), "text": self.TEXT,
                 "avg_logprob": -0.1, "no_speech_prob": 0.01, "compression_ratio": 1.1, "temperature": 0.0}
            ],
        )

    def speech_timestamps(self, audio, *, threshold=0.5, min_silence_ms=300):  # type: ignore[override]
        frame = 512
        n = audio.size // frame
        if n == 0:
            return []
        rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
        stamps, start = [], None
        for i, active in enumerate(rms > 0.02):
            if active and start is None:
                start = i
            elif not active and start is not None:
                stamps.append({"start": start * frame, "end": i * frame})
                start = None
        if start is not None:
            stamps.append({"start": start * frame, "end": n * frame})
        return stamps


# ========================================================================= fixtures
def make_settings(**overrides) -> Settings:
    values = dict(
        api_keys=[API_KEY],
        require_auth=True,
        rate_limit_per_minute=10_000,
        preload_models=True,
        preload_blocking=True,
        cors_origins=["https://app.example.com"],
        stream_partial_interval_ms=300,
        stream_endpoint_silence_ms=500,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def build_client(**overrides) -> TestClient:
    settings = make_settings(**overrides)
    app = create_app(settings, tts_engine=FakeTTSEngine(settings), stt_engine=FakeSTTEngine(settings))
    return TestClient(app)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with build_client() as c:
        yield c


def wav_bytes(seconds: float = 1.0, sr: int = 16000) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


EXPECTED_PCM_BYTES = FakeTTSEngine.CHUNK_SAMPLES * FakeTTSEngine.CHUNKS * 2


# =========================================================================== system
def test_health_is_public_and_reports_models(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["api_status"] == "ok"
    assert body["models"]["tts"]["status"] == "ready"
    assert body["models"]["tts"]["loaded"] is True
    assert body["models"]["tts"]["error"] is None
    assert body["models"]["stt"]["status"] == "ready"
    assert body["models"]["stt"]["loaded"] is True
    assert body["models"]["stt"]["error"] is None
    assert "cuda_available" in body["device"]
    assert resp.headers["X-Request-ID"]


def test_nonblocking_preload_health_and_single_flight() -> None:
    import concurrent.futures
    import time

    class SlowFakeTTSEngine(FakeTTSEngine):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.load_started = threading.Event()
            self.allow_finish = threading.Event()
            self.load_calls = 0

        def load(self) -> None:
            self.load_calls += 1
            self.load_started.set()
            assert self.allow_finish.wait(timeout=5.0)
            self._loaded = True

    settings = make_settings(preload_models=True, preload_blocking=False)
    tts = SlowFakeTTSEngine(settings)
    stt = FakeSTTEngine(settings)
    app = create_app(settings, tts_engine=tts, stt_engine=stt)

    with TestClient(app) as c:
        assert tts.load_started.wait(timeout=2.0)
        resp = c.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["api_status"] == "ok"
        assert body["status"] == "loading"
        assert body["models"]["tts"]["status"] == "loading"
        assert body["models"]["tts"]["loaded"] is False

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(c.post, "/v1/audio/speech", headers=AUTH, json={"text": "Hi", "format": "wav"})
                for _ in range(3)
            ]
            time.sleep(0.05)
            tts.allow_finish.set()
            results = [f.result(timeout=5.0) for f in futs]

        assert all(r.status_code == 200 for r in results)
        assert tts.load_calls == 1

        health_after = c.get("/health").json()
        assert health_after["status"] == "ok"
        assert health_after["models"]["tts"]["status"] == "ready"


def test_lazy_load_single_flight_and_failure_reporting() -> None:
    import concurrent.futures

    class CountingLazyTTS(FakeTTSEngine):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.load_calls = 0

        def load(self) -> None:
            self.load_calls += 1
            self._loaded = True

    settings = make_settings(preload_models=False, preload_blocking=False)
    tts = CountingLazyTTS(settings)
    app = create_app(settings, tts_engine=tts, stt_engine=FakeSTTEngine(settings))
    with TestClient(app) as c:
        initial = c.get("/health").json()
        assert initial["status"] == "ok"
        assert initial["models"]["tts"]["status"] == "unloaded"

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(c.post, "/v1/audio/speech", headers=AUTH, json={"text": "Hello", "format": "wav"})
                for _ in range(4)
            ]
            results = [f.result(timeout=5.0) for f in futs]
        assert all(r.status_code == 200 for r in results)
        assert tts.load_calls == 1

    class FailingTTS(FakeTTSEngine):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.load_calls = 0

        def load(self) -> None:
            self.load_calls += 1
            raise RuntimeError("Could not read /Users/alice/secret/model.pth with Bearer sk-secret123456")

    fail_settings = make_settings(preload_models=False, preload_blocking=False)
    failing_tts = FailingTTS(fail_settings)
    fail_app = create_app(fail_settings, tts_engine=failing_tts, stt_engine=FakeSTTEngine(fail_settings))
    with TestClient(fail_app) as c:
        r1 = c.post("/v1/audio/speech", headers=AUTH, json={"text": "Hello", "format": "wav"})
        r2 = c.post("/v1/audio/speech", headers=AUTH, json={"text": "Hello", "format": "wav"})
        assert r1.status_code == 503
        assert r2.status_code == 503
        assert failing_tts.load_calls == 1

        h = c.get("/health")
        assert h.status_code == 200
        hbody = h.json()
        assert hbody["status"] == "degraded"
        assert hbody["models"]["tts"]["status"] == "failed"
        err = hbody["models"]["tts"]["error"]
        assert err is not None
        assert "/Users/alice" not in err
        assert "sk-secret123456" not in err


def test_startup_fails_without_api_keys() -> None:
    settings = make_settings(api_keys=[])
    app = create_app(settings, tts_engine=FakeTTSEngine(settings), stt_engine=FakeSTTEngine(settings))
    with pytest.raises(RuntimeError, match="API_KEYS"):
        with TestClient(app):
            pass


def test_cors_preflight(client: TestClient) -> None:
    resp = client.options(
        "/v1/audio/speech",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "https://app.example.com"


# ============================================================================= auth
def test_missing_api_key_is_rejected(client: TestClient) -> None:
    resp = client.get("/v1/voices")
    assert resp.status_code == 401
    assert resp.json()["error"]["type"] == "authentication_error"


def test_invalid_api_key_is_rejected(client: TestClient) -> None:
    assert client.get("/v1/voices", headers={"X-API-Key": "nope"}).status_code == 401


def test_bearer_token_is_accepted(client: TestClient) -> None:
    assert client.get("/v1/voices", headers={"Authorization": f"Bearer {API_KEY}"}).status_code == 200


def test_rate_limit() -> None:
    with build_client(rate_limit_per_minute=2) as c:
        assert c.get("/v1/voices", headers=AUTH).status_code == 200
        assert c.get("/v1/voices", headers=AUTH).status_code == 200
        resp = c.get("/v1/voices", headers=AUTH)
        assert resp.status_code == 429
        assert int(resp.headers["Retry-After"]) >= 1


def test_rate_limiter_refills() -> None:
    limiter = RateLimiter(per_minute=60, burst=1)
    assert limiter.check("k").allowed
    result = limiter.check("k")
    assert not result.allowed and 0 < result.retry_after <= 1.0
    assert limiter.check("other").allowed  # buckets are per identity


# =========================================================================== voices
def test_list_voices(client: TestClient) -> None:
    resp = client.get("/v1/voices", headers=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_voice"] == "af_heart"
    ids = {v["id"] for v in body["voices"]}
    assert ids == {"af_heart", "bm_george"}
    heart = next(v for v in body["voices"] if v["id"] == "af_heart")
    assert heart["gender"] == "female"
    assert heart["is_default"] is True
    assert heart["aliases"] == ["alloy"]
    assert heart["preview_url"] == "/v1/voices/af_heart/preview"


def test_voice_preview_wav(client: TestClient) -> None:
    resp = client.get("/v1/voices/bm_george/preview?format=wav", headers=AUTH)
    assert resp.status_code == 200
    data, sr = sf.read(io.BytesIO(resp.content))  # finite WAV with real header sizes
    assert sr == 24000 and len(data) == EXPECTED_PCM_BYTES // 2


def test_voice_preview_unknown_voice(client: TestClient) -> None:
    assert client.get("/v1/voices/nobody/preview", headers=AUTH).status_code == 404


# ============================================================================== TTS
def test_speech_streams_wav(client: TestClient) -> None:
    resp = client.post("/v1/audio/speech", headers=AUTH, json={"text": "Hello world.", "voice": "af_heart", "format": "wav"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.headers["x-sample-rate"] == "24000"
    assert resp.content[:4] == b"RIFF" and resp.content[8:12] == b"WAVE"
    assert len(resp.content) == 44 + EXPECTED_PCM_BYTES


def test_speech_streams_raw_pcm(client: TestClient) -> None:
    with client.stream("POST", "/v1/audio/speech", headers=AUTH, json={"text": "Hi", "format": "pcm"}) as resp:
        assert resp.status_code == 200
        chunks = list(resp.iter_bytes())
    pcm = b"".join(chunks)
    assert len(pcm) == EXPECTED_PCM_BYTES
    assert np.abs(pcm16_to_float(pcm)).max() > 0.2


def test_speech_accepts_openai_field_names(client: TestClient) -> None:
    resp = client.post(
        "/v1/audio/speech",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": "tts-1", "input": "Hello", "voice": "alloy", "response_format": "wav"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-voice"] == "af_heart"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_speech_streams_mp3(client: TestClient) -> None:
    resp = client.post("/v1/audio/speech", headers=AUTH, json={"text": "Hello", "format": "mp3"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/mpeg"
    assert resp.content[:3] == b"ID3" or resp.content[0] == 0xFF


def test_compressed_format_without_ffmpeg_is_a_clear_error() -> None:
    with build_client(ffmpeg_path="/nonexistent/ffmpeg") as c:
        resp = c.post("/v1/audio/speech", headers=AUTH, json={"text": "Hello", "format": "mp3"})
        assert resp.status_code == 400
        assert "ffmpeg" in resp.json()["error"]["message"]


@pytest.mark.parametrize(
    ("payload", "status_code"),
    [
        ({"text": "Hello", "voice": "does_not_exist"}, 400),
        ({"text": ""}, 422),
        ({"text": "   "}, 400),
        ({"text": "Hello", "speed": 5}, 422),
        ({"text": "Hello", "format": "ogg-vorbis"}, 422),
        ({"voice": "af_heart"}, 422),
    ],
)
def test_speech_validation(client: TestClient, payload: dict, status_code: int) -> None:
    resp = client.post("/v1/audio/speech", headers=AUTH, json=payload)
    assert resp.status_code == status_code
    assert "error" in resp.json()


def test_speech_text_too_long() -> None:
    with build_client(tts_max_chars=10) as c:
        resp = c.post("/v1/audio/speech", headers=AUTH, json={"text": "x" * 11, "format": "wav"})
        assert resp.status_code == 413


# ============================================================================== STT
def test_transcription_json(client: TestClient) -> None:
    resp = client.post(
        "/v1/audio/transcriptions",
        headers=AUTH,
        files={"file": ("sample.wav", wav_bytes(1.5), "audio/wav")},
        data={"language": "en"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["text"] == "hello world"
    assert body["language"] == "en"
    assert body["duration"] == pytest.approx(1.5, abs=0.01)
    assert body["segments"][0]["text"] == "hello world"
    assert body["processing_time"] is not None


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [("text", "hello world"), ("srt", "1\n00:00:00,000 --> 00:00:01,000\nhello world"), ("vtt", "WEBVTT")],
)
def test_transcription_text_formats(client: TestClient, fmt: str, expected: str) -> None:
    resp = client.post(
        "/v1/audio/transcriptions",
        headers=AUTH,
        files={"file": ("a.wav", wav_bytes(1.0), "audio/wav")},
        data={"response_format": fmt},
    )
    assert resp.status_code == 200
    assert resp.text.startswith(expected)


def test_transcription_requires_file(client: TestClient) -> None:
    assert client.post("/v1/audio/transcriptions", headers=AUTH, data={"language": "en"}).status_code == 422


def test_transcription_rejects_empty_file(client: TestClient) -> None:
    resp = client.post("/v1/audio/transcriptions", headers=AUTH, files={"file": ("a.wav", b"", "audio/wav")})
    assert resp.status_code == 400


def test_transcription_rejects_large_upload() -> None:
    with build_client(stt_max_upload_mb=0.01) as c:  # ~10 KB
        resp = c.post("/v1/audio/transcriptions", headers=AUTH, files={"file": ("a.wav", wav_bytes(2.0), "audio/wav")})
        assert resp.status_code == 413


def test_transcription_requires_auth(client: TestClient) -> None:
    resp = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav_bytes(0.5), "audio/wav")})
    assert resp.status_code == 401


# ======================================================================== WebSocket
def _speech_then_silence(speech_s: float = 1.0, silence_s: float = 1.0, sr: int = 16000) -> bytes:
    t = np.arange(int(speech_s * sr)) / sr
    speech = 0.3 * np.sin(2 * np.pi * 220 * t)
    return float_to_pcm16(np.concatenate([speech, np.zeros(int(silence_s * sr))]))


def _collect_until_done(ws) -> list[dict]:
    events = []
    while True:
        event = ws.receive_json()
        events.append(event)
        if event["type"] == "done":
            return events


def test_ws_rejects_missing_key(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/v1/audio/stream-stt"):
            pass
    assert exc.value.code == 1008


def test_ws_streaming_transcription(client: TestClient) -> None:
    pcm = _speech_then_silence()
    with client.websocket_connect(f"/v1/audio/stream-stt?api_key={API_KEY}&language=en") as ws:
        ready = ws.receive_json()
        assert ready == {"type": "ready", "sample_rate": 16000, "encoding": "pcm_s16le", "language": "en", "partials": True}
        frame = 3200  # 100 ms of s16le @ 16 kHz
        for i in range(0, len(pcm), frame):
            ws.send_bytes(pcm[i : i + frame])
        ws.send_text(json.dumps({"type": "end"}))
        events = _collect_until_done(ws)

    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["text"] == "hello world"
    assert finals[0]["utterance_id"] == 0
    assert 0.0 <= finals[0]["start"] < finals[0]["end"] <= 2.0
    assert events[-1] == {"type": "done", "duration": 2.0}
    assert not [e for e in events if e["type"] == "error"]


def test_ws_header_auth_resampling_and_flush(client: TestClient) -> None:
    pcm = _speech_then_silence(1.0, 0.0, sr=48000)
    with client.websocket_connect("/v1/audio/stream-stt?sample_rate=48000&partials=false", headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(pcm)
        ws.send_text(json.dumps({"type": "flush"}))
        final = ws.receive_json()
        assert final["type"] == "final" and final["text"] == "hello world"
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json()["type"] == "done"


def test_ws_silence_produces_no_transcript(client: TestClient) -> None:
    with client.websocket_connect(f"/v1/audio/stream-stt?api_key={API_KEY}") as ws:
        ws.receive_json()
        ws.send_bytes(float_to_pcm16(np.zeros(32000)))
        ws.send_text(json.dumps({"type": "end"}))
        events = _collect_until_done(ws)
    assert [e["type"] for e in events] == ["done"]


def test_ws_reports_bad_frames_and_invalid_params(client: TestClient) -> None:
    with client.websocket_connect(f"/v1/audio/stream-stt?api_key={API_KEY}") as ws:
        ws.receive_json()
        ws.send_bytes(b"\x00\x01\x02")  # odd length for s16le
        assert ws.receive_json()["type"] == "error"
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json()["type"] == "done"

    with client.websocket_connect(f"/v1/audio/stream-stt?api_key={API_KEY}&sample_rate=1000") as ws:
        assert ws.receive_json()["type"] == "error"


# ============================================================================ units
def test_streaming_wav_header() -> None:
    header = wav_header(24000)
    assert len(header) == 44
    riff, _, wave, _, _, fmt, channels, rate = struct.unpack("<4sI4s4sIHHI", header[:28])
    assert (riff, wave, fmt, channels, rate) == (b"RIFF", b"WAVE", 1, 1, 24000)


def test_pcm_roundtrip() -> None:
    audio = np.array([0.0, 0.5, -0.5, 1.5, -1.5], dtype=np.float32)
    back = pcm16_to_float(float_to_pcm16(audio))
    np.testing.assert_allclose(back, [0.0, 0.5, -0.5, 1.0, -1.0], atol=1e-3)


# ================================================================ real-model smoke
@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="set RUN_MODEL_TESTS=1 to load real models")
def test_real_models_roundtrip() -> None:
    settings = make_settings(stt_model=os.getenv("STT_MODEL", "base"))
    with TestClient(create_app(settings)) as c:
        speech = c.post(
            "/v1/audio/speech", headers=AUTH, json={"text": "Hello world, this is a test.", "format": "wav"}
        )
        assert speech.status_code == 200
        pcm = speech.content[44:]
        buf = io.BytesIO(wav_header(24000, len(pcm)) + pcm)
        result = c.post("/v1/audio/transcriptions", headers=AUTH, files={"file": ("tts.wav", buf, "audio/wav")})
        assert result.status_code == 200
        assert "hello" in result.json()["text"].lower()
