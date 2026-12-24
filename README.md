# Voice API

Self-hosted speech-to-text and text-to-speech service with OpenAI-compatible endpoints.

- **STT:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`large-v3-turbo` by default) with Silero VAD
- **TTS:** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), streamed one sentence at a time for low time-to-first-byte
- **Transport:** REST + WebSocket, API keys, rate limiting, CORS
- **Deploy:** Docker with CUDA, falling back to CPU automatically

## Quick start

```bash
cp .env.example .env            # set API_KEYS
docker compose --profile gpu up -d --build     # or: --profile cpu
curl localhost:8000/health
```

The first start downloads the model weights (~1.7 GB) into the `model-cache` volume. Interactive docs are at `http://localhost:8000/docs`.

Local development (Python 3.11–3.12; Kokoro does not support 3.13+ yet):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && python -m spacy download en_core_web_sm
brew install ffmpeg espeak-ng   # or apt-get install ffmpeg espeak-ng
uvicorn app.main:app --reload
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Device (GPU/CPU) info and model status. No auth required |
| GET | `/v1/voices` | Voice catalog: ID, name, gender, accent, language, preview URL |
| GET | `/v1/voices/{id}/preview?format=mp3` | Short audio sample of a voice (cached) |
| POST | `/v1/audio/speech` | TTS, returns streamed audio |
| POST | `/v1/audio/transcriptions` | STT from an uploaded file |
| POST | `/v1/audio/translations` | Speech in any language to English text |
| WS | `/v1/audio/stream-stt` | Real-time STT with partial and final transcripts |

Authenticate with `X-API-Key: <key>` or `Authorization: Bearer <key>`. Errors use one format:
`{"error": {"message", "type", "code"}}`.

### Text-to-speech

```bash
curl -X POST localhost:8000/v1/audio/speech \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"text": "Hello from my own voice API!", "voice": "af_heart", "speed": 1.0, "format": "mp3"}' \
  --output hello.mp3
```

- Formats: `mp3`, `wav`, `pcm` (raw s16le mono, 24 kHz, see the `X-Sample-Rate` header), `opus`, `aac`, `flac`.
  For real-time playback, `pcm` has the lowest latency.
- OpenAI field names (`input`, `response_format`) and voice names (`alloy`, `nova`, `onyx`, …) also work. That means the OpenAI SDK works if you point `base_url` at this server.

### Speech-to-text

```bash
curl localhost:8000/v1/audio/transcriptions -H "X-API-Key: $KEY" \
  -F file=@meeting.m4a -F language=en      # optional: response_format=text|srt|vtt, word_timestamps=true
```

```json
{"text": "...", "language": "en", "language_probability": 0.99, "duration": 12.4,
 "duration_after_vad": 10.9, "processing_time": 0.41, "segments": [{"id": 1, "start": 0.0, "end": 4.2, "text": "..."}]}
```

### Real-time WebSocket STT

Connect to `wss://host/v1/audio/stream-stt?api_key=KEY&language=en&sample_rate=16000&encoding=pcm_s16le`. Native clients can send the `X-API-Key` header instead of the query parameter.

| Direction | Message |
|---|---|
| client → server | binary: mono PCM frames (20–250 ms each) |
| client → server | `{"type":"flush"}` finalizes the current utterance; `{"type":"end"}` finalizes and closes; `{"type":"config","language":"es"}` changes the language |
| server → client | `ready`, `partial {utterance_id, text}`, `final {utterance_id, text, language, start, end}`, `error {message}`, `done {duration}` |

An utterance is finalized after `STREAM_ENDPOINT_SILENCE_MS` of silence. Partial transcripts use a fast greedy decode; the final uses full beam search.

```js
const ws = new WebSocket(`wss://api.example.com/v1/audio/stream-stt?api_key=${KEY}&sample_rate=16000`);
ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.type === "partial") showDraft(msg.text);
  if (msg.type === "final") commit(msg.text);
};
// From an AudioWorklet: convert Float32 samples to Int16 and send them
ws.send(int16Array.buffer);
```

## Swapping the TTS engine

`app/services/tts_engine.py` defines the `TTSEngine` adapter. To add an engine such as Chatterbox or F5-TTS, implement `load`, `list_voices` and `generate`, which yields float32 audio chunks. Then call `register_tts_engine("chatterbox", ChatterboxEngine)` and set `TTS_ENGINE=chatterbox`. The routers stay the same. The module docstring has a skeleton.

## Production notes

- **One worker per container.** Each process loads its own copy of the models. To scale, run more containers or GPUs behind a load balancer. GPU concurrency inside a process is capped by `STT_MAX_CONCURRENCY` and `TTS_MAX_CONCURRENCY`.
- **Rate limits are kept in memory per process.** Use sticky routing, or move the buckets to Redis, if you run several replicas.
- **Terminate TLS at a reverse proxy** (nginx, Caddy, Traefik). Cap the body size there too (`client_max_body_size`), allow WebSocket upgrades, and turn off proxy buffering for `/v1/audio/speech`.
- **CPU-only hosts:** use `STT_MODEL=small` or `distil-large-v3` with `STT_COMPUTE_TYPE=int8`. Kokoro runs at roughly real time or faster on a modern CPU.
- **Other Kokoro languages:** install `misaki[ja]`, `misaki[zh]`, etc., and set `TTS_LANGUAGES=a,b,j,z`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                   # fake engines: no GPU, no downloads, about 2 s
RUN_MODEL_TESTS=1 pytest -k real_models   # real Kokoro to Whisper round trip (needs requirements.txt)
```
