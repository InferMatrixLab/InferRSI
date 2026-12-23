"""Stream timestamped speech in parallel with the MiniCPM native Realtime reader."""

import asyncio
import base64
import json
import time
import wave
from collections import Counter
from urllib.parse import urlencode

from optimization import MEASURE, SPEC


def audio_chunks(path):
    with wave.open(str(path)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16 kHz PCM16")
        pcm = wav.readframes(wav.getnframes())
    # Continue the input clock through the reply, including the quiet part of the turn.
    step = MEASURE["chunk_ms"] * 32
    stream = pcm.ljust(MEASURE["stream_ms"] * 32, b"\0")
    return [base64.b64encode(stream[i:i + step]).decode() for i in range(0, len(stream), step)]


async def exchange(ws, chunks, voice, *, warmup=False):
    session = {
        "model": SPEC["model"], "modalities": ["audio", "text"], "temperature": 0.0,
        "input_audio_format": "pcm16", "output_audio_format": "pcm16",
        "ref_audio": voice, "turn_detection": None, "overlap_policy": "listen_only",
        "extra_body": {"auto_response": True, "force_listen_count": 0},
    }
    await ws.send(json.dumps({"type": "session.update", "session": session}))
    events = []
    ready, finished = asyncio.Event(), asyncio.Event()

    async def read():
        async for message in ws:
            now = time.perf_counter_ns()
            event = json.loads(message)
            kind = event["type"]
            if kind in {"error", "audio.cancelled", "input.cancelled"}:
                raise ValueError(f"Duplex server rejected the session ({kind})")
            if kind not in {"session.created", "session.updated", "session.closed",
                            "response.created", "response.listen", "response.speak",
                            "response.output_audio.delta", "response.output_audio.done",
                            "response.output_audio_transcript.delta",
                            "response.output_audio_transcript.done", "response.done"}:
                continue
            # Keep only replay inputs. Session events can contain resume credentials.
            row = {"type": kind, "ns": now}
            if kind.startswith("response."):
                response = event.get("response", {})
                row["id"] = event.get("response_id") or response.get("id")
                if kind == "response.done":
                    row["status"] = response["status"]
                if kind.endswith(".delta"):
                    row["delta"] = event["delta"]
                if kind == "response.output_audio.delta":
                    row["rate"] = event["sample_rate_hz"]
                if kind == "response.output_audio_transcript.done":
                    row["transcript"] = event["transcript"]
            events.append(row)
            if kind == "session.updated":
                ready.set()
            elif kind == "response.done":
                finished.set()
            elif kind == "session.closed":
                return
        raise ValueError("Connection ended before session.closed")

    async def write():
        await ready.wait()
        step = MEASURE["chunk_ms"]
        # Simulate capture. Each block becomes available at its end on the media clock.
        start = time.perf_counter_ns()
        events.append({"type": "input.start", "ns": start})
        for i, chunk in enumerate(chunks, start=1):
            due = start + i * step * 1_000_000
            await asyncio.sleep(max(0, due - time.perf_counter_ns()) / 1e9)
            events.append({"type": "append", "ns": time.perf_counter_ns()})
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append", "audio": chunk,
                "input_audio_format": "pcm16", "sample_rate_hz": 16000,
                "duration_ms": step, "audio_end_ms": i * step,
            }))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
        await finished.wait()
        events.append({"type": "close", "ns": time.perf_counter_ns()})
        await ws.send(json.dumps({"type": "session.close"}))

    tasks = [asyncio.create_task(op()) for op in (read, write)]
    try:
        # The first request lazily captures Code2Wav graphs on Ascend.
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=360 if warmup else 120)
    except TimeoutError as exc:
        counts = Counter(row["type"] for row in events)
        raise TimeoutError(f"Duplex session timed out after {dict(counts)}") from exc
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return events


async def replay(port, fixture, model):
    import websockets

    chunks = audio_chunks(fixture)
    voice = base64.b64encode((model / "assets/HT_ref_audio.wav").read_bytes()).decode()
    query = urlencode({"duplex": 1, "autostart": 0, "model": SPEC["model"]})
    url = f"ws://127.0.0.1:{port}/v1/realtime?{query}"
    sessions = []
    for i in range(MEASURE["warmups"] + MEASURE["requests"]):
        async with websockets.connect(url, max_size=16 << 20) as ws:
            sessions.append(await exchange(ws, chunks, "data:audio/wav;base64," + voice,
                                           warmup=i < MEASURE["warmups"]))
    return sessions
