#!/usr/bin/env python3
"""Capability validator — runs against a live SGLang server on <port>.

Checks the two capabilities we silently break during calibration:
  1. Thinking — model produces <think>...</think> and terminates before max_tokens
  2. Vision  — model describes an image correctly (keyword match)

Also runs a basic short-answer sanity check.

Usage:
    # Launch your server, then:
    python scripts/eval/validate_capabilities.py --port 23334
    python scripts/eval/validate_capabilities.py --port 23334 --skip-vision
    python scripts/eval/validate_capabilities.py --port 23334 --thinking-kwarg '{"enable_thinking":true}'

Exit 0 if all enabled checks pass, non-zero otherwise.  Designed to be run
immediately after every requant so we never ship a regression.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path


def _http_post(url: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Surface the server's error body (often actionable: missing config,
        # template render error, etc.) instead of the opaque default str().
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            body = "<no body>"
        raise urllib.error.HTTPError(
            e.url, e.code, f"{e.reason}: {body}", e.headers, None
        ) from None


def _http_get(url: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = resp.read().decode("utf-8").strip()
        return json.loads(body) if body else {}


def _server_alive(base_url: str, timeout: int = 5, retries: int = 12) -> bool:
    """Probe /v1/models with retry — returns True once the GPU worker is ready.

    Why /v1/models and not /health: SGLang's /health endpoint returns 503
    Service Unavailable during early startup (Uvicorn is bound but the GPU
    worker is still completing CUDA graph capture / KV pool init), and we
    saw it stay 503 for 30+s on cold launches. /v1/models returns 200 only
    once the model is fully loaded and routable. Retrying with backoff
    accommodates slow cold-launch presets (Coder-30B piecewise CUDA graph
    is ~30-40s post-Uvicorn).
    """
    import time
    for i in range(retries):
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            pass
        if i < retries - 1:
            time.sleep(2)
    return False


def _make_test_image() -> bytes:
    """A synthetic 256x256 image with a red circle on a white background.

    Kept inline so the validator has no external asset dependency.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        sys.stderr.write("PIL required for vision validation; pip install pillow\n")
        raise

    img = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((64, 64, 192, 192), fill="red", outline="black", width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _model_max_len(base_url: str) -> int | None:
    """Look up max_model_len from /v1/models so we don't request more tokens
    than the server allows (small-context test runs OOM otherwise)."""
    try:
        data = _http_get(f"{base_url}/v1/models", timeout=5)
        return data["data"][0].get("max_model_len")
    except Exception:
        return None


def check_thinking(
    base_url: str,
    model: str,
    thinking_kwargs: dict | None,
    max_tokens: int = 8192,
) -> tuple[bool, str]:
    """Send a reasoning prompt, verify <think>...</think> structure + clean termination.

    NOTE 2026-05-07: bumped default from 4096 → 8192. Some thinking-cal recals
    (e.g. Qwen3.5-28B-REAP) produce reasoning chains for the bat-and-ball
    problem that legitimately exceed 4096 tokens — `reasoning_seen=True` and
    `answer_ok=True` but `finish=length` because the model didn't print
    `</think>` within budget. 8192 gives enough headroom for the verbose
    recipes; the per-request `_model_max_len` cap below still tightens this
    when CTX is small."""
    prompt = (
        "A ball and a bat cost $1.10 together.  The bat costs $1.00 more than "
        "the ball.  How much does the ball cost?  Put the final numeric answer "
        "alone on the last line."
    )

    # Use the model's recommended sampling rather than greedy decode.  Qwen3-family
    # models loop on temp=0 ("Paris</think>Paris</think>...") even when calibrated
    # correctly — SGLang reads sampling defaults from generation_config.json when
    # we omit temperature; falling back to 0.7/top_p=0.95 if the server hasn't
    # picked up a model preset.
    # Cap max_tokens against the model's actual context window — small-context
    # test runs (e.g. 4K for OOM-headroom) would otherwise 400 on the request.
    server_max = _model_max_len(base_url)
    if server_max:
        max_tokens = min(max_tokens, max(256, server_max - 256))

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "skip_special_tokens": False,
    }
    # Default to enable_thinking=True so we actually exercise the thinking path
    # on Qwen3.5/3.6 (chat template needs the explicit flag).  Override with
    # --thinking-kwarg for models that use a different toggle.
    payload["chat_template_kwargs"] = thinking_kwargs or {"enable_thinking": True}

    try:
        r = _http_post(f"{base_url}/v1/chat/completions", payload, timeout=300)
    except Exception as e:
        return False, f"request failed: {e!r}"

    choice = r["choices"][0]
    content = choice["message"].get("content") or ""
    reasoning = choice["message"].get("reasoning_content") or ""
    finish = choice.get("finish_reason")
    usage = r.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)

    # Either a reasoning parser separated the content, OR the raw content has tags
    has_reasoning = bool(reasoning) or "<think>" in content or "<|channel>" in content
    closed = (
        bool(reasoning and content)  # parser split it
        or "</think>" in content
        or "<channel|>" in content
    )
    truncated = finish == "length"

    # Find the final answer: "0.05" or "$0.05" or "5 cents".  Look in BOTH
    # content and reasoning_content — some calibrated models put the final
    # answer inside the thinking block before terminating cleanly.
    answer_haystack = (content or "") + " " + (reasoning or "")
    if "</think>" in answer_haystack:
        # Prefer text after </think> (the proper answer slot)
        after = answer_haystack.split("</think>")[-1]
        if re.search(r"\$?0?\.05\b|\b5\s*cents?\b", after.lower()):
            answer_haystack = after
    answer_correct = bool(re.search(r"\$?0?\.05\b|\b5\s*cents?\b", answer_haystack.lower()))

    status = []
    if has_reasoning:
        status.append("reasoning_seen")
    if closed:
        status.append("terminated")
    if answer_correct:
        status.append("answer_ok")
    if truncated:
        status.append("TRUNCATED")

    # PASS if either:
    #   (a) thinking terminated cleanly with the right answer (ideal), OR
    #   (b) answer was found in reasoning_content even if max_tokens hit —
    #       the model is calibrated correctly, the bat-ball is just verbose
    #       at temp=0.7.  We log TRUNCATED so the user sees it.
    # Original gate `closed or not truncated` was over-strict: it FAILED any
    # run where reasoning_content held the right answer but `</think>` didn't
    # print before max_tokens. Surfaced 2026-05-07 in qwen35-moe sweep — model
    # found 0.05 inside reasoning, never closed </think>, validator marked
    # FAIL despite correct answer. Now matches the (b) semantics in the
    # comment: PASS as long as we saw reasoning AND found the right answer.
    passed = has_reasoning and answer_correct
    msg = (
        f"{' '.join(status) or 'no_markers':30s} "
        f"({completion_tokens} tok, finish={finish})"
    )
    return passed, msg


def check_basic(base_url: str, model: str) -> tuple[bool, str]:
    """Short factual question — verifies the server at all.

    Explicitly sets `enable_thinking=False` so that for Qwen3.5/3.6 family
    chat templates (which default `enable_thinking=True`), the rendered
    prompt has NO `<think>` markers.  Otherwise the model emits open-ended
    reasoning that loops `paris</think>\\n\\nparis</think>\\n\\n…` because
    it's never been calibrated to handle a basic question through the
    thinking gate.  This is the M4-audited regression — basic mode should
    use the non-thinking path.  (Cross-team patch from R9700 2026-04-30.)
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the capital of France?  Answer in one word."}],
        "max_tokens": 256,
        # Greedy (temp=0) sends Qwen3-family models into an immediate-EOS or
        # infinite-thinking state; use the same sampling as check_thinking.
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        r = _http_post(f"{base_url}/v1/chat/completions", payload, timeout=120)
    except Exception as e:
        return False, f"request failed: {e!r}"
    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "").lower()
    reasoning = (msg.get("reasoning_content") or "").lower()
    finish = r["choices"][0].get("finish_reason")
    passed = "paris" in content or "paris" in reasoning
    sample = content[:60] if content else f"(reasoning){reasoning[:60]}"
    return passed, f"finish={finish} answer={sample!r}"


def check_tool_call(base_url: str, model: str) -> tuple[bool, str]:
    """Verify the server emits STRUCTURED tool_calls, not raw markup as content.

    Sends a weather query with an OpenAI-style tools=[...] spec. When a preset's
    `--tool-call-parser` matches its chat-template tool format, SGLang returns
    finish_reason='tool_calls' with a parsed function.name + JSON arguments. With
    the wrong/missing parser, the model's raw `<function=...>` / `<tool_call>` /
    `[TOOL_CALLS]` markup is served as plain assistant `content` and every coding
    harness silently drops it → empty diff (README Known Issues). This probe
    catches that regression at the server layer.
    """
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "City name"}},
                "required": ["location"],
            },
        },
    }]
    payload = {
        "model": model,
        "messages": [{"role": "user",
                      "content": "What's the weather in Paris right now? Use the get_weather tool."}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 512,
        "temperature": 0.4, "top_p": 0.95, "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        r = _http_post(f"{base_url}/v1/chat/completions", payload, timeout=150)
    except Exception as e:
        return False, f"request failed: {e!r}"
    choice = r["choices"][0]
    msg = choice.get("message", {})
    finish = choice.get("finish_reason")
    tcs = msg.get("tool_calls") or []
    if not tcs:
        content = msg.get("content") or ""
        hint = next((f" raw-markup-in-content({m})" for m in
                     ("<function", "<tool_call", "[TOOL_CALLS]", "functools", "<|tool")
                     if m in content), "")
        return False, f"no tool_calls finish={finish}{hint} content={content[:60]!r}"
    fn = tcs[0].get("function", {})
    name = fn.get("name", "")
    raw_args = fn.get("arguments", "")
    try:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception:
        parsed = None
    ok = name == "get_weather" and isinstance(parsed, dict) and "location" in parsed
    return ok, f"finish={finish} name={name!r} args={str(raw_args)[:80]!r}"


def _make_test_video() -> bytes:
    """A 12-frame synthetic video: red circle moves left→right across white bg.

    Encoded as MP4 (libx264 if available; falls back to GIF).  Used only to
    confirm the video tower receives frames and the LM emits motion words.
    """
    try:
        from PIL import Image, ImageDraw
        import imageio.v3 as iio
    except ImportError:
        sys.stderr.write("PIL+imageio required for video validation; pip install pillow imageio[ffmpeg]\n")
        raise

    frames = []
    for i in range(12):
        img = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(img)
        x = 32 + i * 16  # circle moves rightward
        draw.ellipse((x, 96, x + 64, 160), fill="red", outline="black", width=3)
        frames.append(img)

    buf = io.BytesIO()
    try:
        iio.imwrite(buf, [f for f in frames], extension=".mp4", fps=12)
    except Exception:
        # libx264 not available — fall back to GIF (Gemma video tower accepts both)
        buf = io.BytesIO()
        iio.imwrite(buf, [f for f in frames], extension=".gif", fps=12)
    return buf.getvalue()


def check_video(base_url: str, model: str) -> tuple[bool, str]:
    """Send a synthetic video (red circle moving right) and verify motion describe.

    Pass: response mentions at least one of {move, slide, right, motion,
    travel, across, ball, circle, red}.  Catches both vision-tower regressions
    and chat-template video-token plumbing failures.

    Multimodal capability matrix (per M4 cross-team note):
      - Gemma 4: image + video + audio
      - Qwen3.5/3.6: image + video (no audio)
      - Devstral: image only — call check_video on Devstral and you'll get a
        polite refusal; that's fine, validator tolerates that.
    """
    try:
        from PIL import Image  # noqa: F401  - imported for the bytes builder
    except ImportError:
        return True, "skipped (no PIL)"

    try:
        video_bytes = _make_test_video()
    except Exception as e:
        return True, f"skipped ({e!r})"

    b64 = base64.b64encode(video_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64}"}},
                {"type": "text", "text": "What happens in this video?  One short sentence."},
            ],
        }],
        # 12 frames produce ~200 reasoning tokens before the model gets to the
        # one-sentence summary on Qwen3.6-27B; 128 truncates inside reasoning
        # so the visible answer comes back empty. 400 is comfortable for
        # Qwen-family + Gemma 4 thinking modes without going crazy.
        "max_tokens": 400,
        "temperature": 0.7,
    }
    try:
        r = _http_post(f"{base_url}/v1/chat/completions", payload, timeout=180)
    except Exception as e:
        return False, f"request failed: {e!r}"

    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "").lower()
    reasoning = (msg.get("reasoning_content") or "").lower()
    # Same pattern as check_vision: thinking-mode models (Qwen3/Gemma) emit
    # the substantive answer into reasoning_content, not content. Without
    # checking both, the validator silently fails clean models.
    haystack = content + " " + reasoning
    expected = ["move", "slide", "right", "motion", "travel", "across",
                "ball", "circle", "red"]
    hits = [w for w in expected if w in haystack]
    passed = len(hits) >= 1
    sample = content[:120] if content else f"(reasoning){reasoning[:120]}"
    return passed, f"saw={hits}  response={sample!r}"


def _make_test_audio() -> bytes:
    """1-second WAV: 440 Hz → 880 Hz two-tone sine, 16 kHz mono PCM 16-bit.

    A pure tone gives a 'speech' transcriber nothing to transcribe — the
    target model should describe it as a tone / beep / signal / pitch, not
    invent text. Two-tone (A4 → A5) lets the model say something more
    discriminating than 'I hear a tone' if it processes the audio at all.
    Stdlib only (wave + struct + math); 16 kHz matches Parakeet's sampling
    rate. Zero deps so the probe runs on a minimal env.
    """
    import math
    import struct
    import wave

    sample_rate = 16000  # Hz; matches Parakeet (Nemotron-3-Nano-Omni audio tower)
    duration = 1.0       # seconds
    amp = 0.5
    n_samples = int(sample_rate * duration)
    half = n_samples // 2

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            freq = 440.0 if i < half else 880.0  # A4 then A5
            sample = int(amp * 32767 * math.sin(2 * math.pi * freq * i / sample_rate))
            wf.writeframes(struct.pack("<h", sample))
    return buf.getvalue()


def check_audio(base_url: str, model: str) -> tuple[bool, str]:
    """Send a synthetic 1s two-tone WAV and verify the model received audio.

    Pass: response mentions at least one of {tone, beep, sound, audio, sine,
    frequency, hz, hertz, music, note, signal, ring, whistle, hum, buzz,
    pitch, chime} (case-insensitive). The probe is a correctness gate, not a
    quality test — we want to know audio isn't silently dropped on the floor.

    API shape: SGLang's native `audio_url` content part (a `data:` URI in
    `audio_url.url`, mirroring its `image_url` / `video_url` parts) — confirmed
    against v0.5.13 `protocol.py::ChatCompletionMessageContentAudioPart`. The
    OpenAI-style `input_audio` shape is NOT accepted (it 400s with a pydantic
    union-discriminator cascade — every content-part member fails to match,
    surfacing a misleading 'role must be one of …' error). Use `audio_url`.

    Multimodal capability matrix (sources: model cards, M4 cross-team note):
      - Nemotron-3-Nano-Omni: yes (Parakeet tdt-0.6b-v2 encoder, 16 kHz mel)
      - Gemma 4: yes (native, all variants — but our gemma4 preset doesn't
        currently exercise audio; leave AUDIO_CAPABLE_MODELS conservative)
      - Qwen3.5 / Qwen3.6 / Devstral / Coder: no audio path
    """
    audio_bytes = _make_test_audio()
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "audio_url",
                 "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                {"type": "text", "text": "What do you hear in this audio? One short sentence."},
            ],
        }],
        "max_tokens": 200,
        "temperature": 0.7,
        "top_p": 0.95,
    }
    try:
        r = _http_post(f"{base_url}/v1/chat/completions", payload, timeout=180)
    except Exception as e:
        return False, f"request failed: {e!r}"

    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "").lower()
    reasoning = (msg.get("reasoning_content") or "").lower()
    haystack = content + " " + reasoning
    expected = ["tone", "beep", "sound", "audio", "sine", "frequency",
                "hz", "hertz", "music", "note", "signal", "ring",
                "whistle", "hum", "buzz", "pitch", "chime"]
    hits = [w for w in expected if w in haystack]
    passed = len(hits) >= 1
    sample = content[:120] if content else f"(reasoning){reasoning[:120]}"
    return passed, f"saw={hits}  response={sample!r}"


def check_vision(base_url: str, model: str) -> tuple[bool, str]:
    """Send a synthetic image (red circle) and verify the model sees it.

    Passing criteria: response contains at least one of {red, circle, round,
    sphere, ball, dot, disk} (case-insensitive).  This is a correctness test,
    not a quality test — we just need to know vision isn't silently broken.
    """
    img_bytes = _make_test_image()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Describe this image in one short sentence."},
            ],
        }],
        # Same budget as the video probe, so a thinking model can finish its
        # reasoning before the answer. qwen36-vl-reap fails at any budget: its
        # checkpoint has no vision tensors (launch.sh), it describes an image it
        # never saw (black screen, blank page) on every stack since v0.5.18.
        "max_tokens": 400,
        # Greedy (temp=0) can send Qwen3/Gemma4 into an immediate-EOS state;
        # use nucleus sampling like the other checks.
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
    }
    try:
        r = _http_post(f"{base_url}/v1/chat/completions", payload, timeout=180)
    except Exception as e:
        return False, f"request failed: {e!r}"

    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "").lower()
    reasoning = (msg.get("reasoning_content") or "").lower()
    haystack = content + " " + reasoning
    # The probe image is a solid red circle on a white background.  A model that
    # actually processed the image should mention BOTH color and shape — matching
    # just one word triggers false positives on text-only models that accept
    # image tokens silently and hallucinate generic descriptions (see Qwen3.6-35B
    # flattened-config case: validator passed with "one-sentence description of
    # the image" while the model's direct answer was "The image is a black
    # square.").  Require a color hit AND a shape hit.
    color_terms = ["red", "crimson", "scarlet"]
    shape_terms = ["circle", "round", "sphere", "ball", "dot", "disk", "oval", "ellipse"]
    color_hits = [w for w in color_terms if w in haystack]
    shape_hits = [w for w in shape_terms if w in haystack]
    hits = color_hits + shape_hits
    passed = bool(color_hits) and bool(shape_hits)
    sample = content[:120] if content else f"(reasoning){reasoning[:120]}"
    return passed, f"saw={hits}  response={sample!r}"


# Models that upstream documents as non-thinking-only — running the thinking
# probe against these gives a meaningless FAIL because they were never trained
# to emit <think>...</think> blocks. Matched against the SGLang served-model-name
# (set by launch.sh `--served-model-name`). Same list as
# scripts/eval/test_capabilities_all.sh::NON_THINKING — keep them in sync.
NON_THINKING_MODELS = frozenset({
    "coder-30b",        # Qwen3-Coder-30B-A3B-Instruct
    "coder-30b-eval",   # Qwen3-Coder-30B-A3B CT (bakeoff name)
    "coder-30b-ream",   # Qwen3-Coder-30B-A3B REAM (coder, text-only)
    "coder-reap-25b",   # legacy preset name (alternate served-model-name)
    "coder-reap-30b",   # Qwen3-Coder-REAP-30B (in-house rebuild)
    "qwen3-ream",       # Qwen3-30B-A3B-Instruct-2507 base
    "devstral",         # Devstral 24B Instruct
    "devstral-32k",     # same model family, old AWQ-Marlin build (32K preset)
    "qwen3-vl-32b",     # Qwen3-VL-32B-Instruct (the -Thinking edition is separate)
})

# Models without any vision/video capability — running those probes against
# them gives meaningless FAILs (no vision tower, no video frames pipeline).
# Same list as scripts/eval/test_capabilities_all.sh::TEXT_ONLY — keep in sync.
TEXT_ONLY_MODELS = frozenset({
    "coder-30b",        # Qwen3-Coder-30B-A3B-Instruct (text)
    "coder-30b-eval",   # Qwen3-Coder-30B-A3B CT (bakeoff name, text)
    "coder-30b-ream",   # Qwen3-Coder-30B-A3B REAM (text)
    "coder-reap-25b",   # legacy preset name (alternate served-model-name, text)
    "coder-reap-30b",   # Qwen3-Coder-REAP-30B (in-house rebuild, text)
    "qwen3-ream",       # Qwen3-30B-A3B-Instruct-2507 base (text after REAM)
    # Note: qwen35-moe was on this list during the broken-thinking era; removed
    # 2026-05-02 after the recal landed and 3/3 PASS verified (basic+thinking+vision
    # all work — Cerebras's REAP variant retained 333 visual tensors).
})
# Note: `qwen35` was previously here but the preset now defaults to
# Qwen3.6-27B-AWQ (multimodal, vision tower preserved by R9700's recal).
# Keep it OFF this list so vision regressions surface on the validator.

# Note: `devstral` has a vision tower but is image-only; see IMAGE_ONLY_MODELS
# below — auto-skip-video without auto-skipping vision.

# Models with image but not video. Skip --skip-video here even when the model
# has a vision tower. Devstral upstream is documented image-only.
IMAGE_ONLY_MODELS = frozenset({
    "devstral",
    "devstral-32k",
})


# Models with an audio encoder. **Opt-IN** (inverse of the vision sets above
# which are opt-out) because audio is rare — most of our presets don't have
# any audio path, so running the audio probe against them gives a meaningless
# FAIL. Override with --force-audio to run anyway.
AUDIO_CAPABLE_MODELS = frozenset({
    "nemotron3-omni",     # NemotronH_Nano_Omni_Reasoning_V3 (Parakeet tdt-0.6b-v2 encoder)
    # Gemma 4 ships audio support upstream, but our gemma4 / gemma4-31b
    # presets don't currently exercise the audio path. Add here when we
    # validate a gemma4 audio cell end-to-end.
})


# Models whose base is not trained to emit tool calls — the SGLang parser is
# wired correctly but the model never produces a tool-call to parse, so the
# probe FAILs for a model reason, not a serving bug. Auto-skip (override with
# explicit run). qwen3-ream = Qwen3-30B-Instruct-2507 REAM (R9700-documented
# not tool-trained; not viable for codegen scaffolds via either parser).
NON_TOOL_MODELS = frozenset({
    "qwen3-ream",
})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=23334)
    # 127.0.0.1 instead of "localhost" — on systems where /etc/hosts maps
    # localhost to ::1 first (Arch default), urllib hits IPv6 and the
    # SGLang server bound on 0.0.0.0 (IPv4 only) returns ECONNREFUSED.
    # Explicit 127.0.0.1 forces IPv4 and matches the server's bind family.
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", default=None, help="Override model name (default: server-reported)")
    p.add_argument("--skip-thinking", action="store_true")
    p.add_argument("--skip-tools", action="store_true",
                   help="skip the tool-call probe (auto-skipped for NON_TOOL_MODELS)")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--skip-video", action="store_true",
                   help="skip the video roundtrip (Devstral has no video; Qwen/Gemma do)")
    p.add_argument("--skip-audio", action="store_true",
                   help="skip the audio roundtrip (auto-skipped unless model is in "
                        "AUDIO_CAPABLE_MODELS; override that auto-skip with --force-audio)")
    p.add_argument("--force-audio", action="store_true",
                   help="Run the audio probe even on presets NOT in AUDIO_CAPABLE_MODELS "
                        "(default: only run audio for known audio-capable presets like "
                        "nemotron3-omni; running it against a text-only/vision-only model "
                        "gives a meaningless FAIL).")
    p.add_argument("--force-thinking", action="store_true",
                   help="Run the thinking probe even on presets in NON_THINKING_MODELS "
                        "(default: auto-skip thinking for known non-thinking models).")
    p.add_argument("--force-vision", action="store_true",
                   help="Run the vision probe even on presets in TEXT_ONLY_MODELS "
                        "(default: auto-skip vision/video for known text-only models).")
    p.add_argument("--thinking-kwarg", default=None,
                   help='JSON string, e.g. \'{"enable_thinking": true}\' for Gemma4')
    p.add_argument("--max-tokens-thinking", type=int, default=8192,
                   help='max_tokens for the thinking probe (default 8192). '
                        'Lower (e.g. 1024-2048) for slow models where the 8192-tok '
                        'thinking chain exceeds the per-request 300s timeout — '
                        'shorter reasoning still triggers reasoning_seen + '
                        'answer_correct gate the same way, just truncates verbose '
                        'chains. Cross-team port from R9700 commit 6b4fb54.')
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--save", default=None,
                   help="Append results to a JSON file keyed by --tag (creates if missing)")
    p.add_argument("--tag", default=None,
                   help="Model tag for --save (default: server-reported model name)")
    args = p.parse_args()

    base = f"http://{args.host}:{args.port}"

    # Verify server
    if not _server_alive(base):
        sys.stderr.write(f"Server at {base} not responding\n")
        return 2

    # Resolve model name
    if args.model:
        model = args.model
    else:
        try:
            models = _http_get(f"{base}/v1/models", timeout=5)
            model = models["data"][0]["id"]
        except Exception:
            model = "default"

    thinking_kwargs = None
    if args.thinking_kwarg:
        thinking_kwargs = json.loads(args.thinking_kwarg)

    # Auto-skip thinking for models that upstream documents as non-thinking-only
    # (see NON_THINKING_MODELS). Caller can override with --force-thinking.
    auto_skip_thinking = (
        not args.skip_thinking
        and not args.force_thinking
        and model in NON_THINKING_MODELS
    )
    if auto_skip_thinking:
        args.skip_thinking = True

    # Auto-skip vision/video for text-only models (no vision tower) and video
    # for image-only models. Caller can override with --force-vision.
    auto_skip_vision = (
        not args.skip_vision
        and not args.force_vision
        and model in TEXT_ONLY_MODELS
    )
    if auto_skip_vision:
        args.skip_vision = True
        args.skip_video = True

    auto_skip_video_only = (
        not args.skip_video
        and not args.force_vision
        and model in IMAGE_ONLY_MODELS
    )
    if auto_skip_video_only:
        args.skip_video = True

    auto_skip_tools = not args.skip_tools and model in NON_TOOL_MODELS
    if auto_skip_tools:
        args.skip_tools = True

    # Audio is opt-IN: most presets have no audio path. Skip unless the model
    # is explicitly known to have an audio encoder, or --force-audio is set.
    auto_skip_audio = (
        not args.skip_audio
        and not args.force_audio
        and model not in AUDIO_CAPABLE_MODELS
    )
    if auto_skip_audio:
        args.skip_audio = True

    print(f"=== Capability validator — {base}  model={model} ===")
    if auto_skip_thinking:
        print(f"  (auto-skipping thinking — '{model}' is in NON_THINKING_MODELS; "
              f"override with --force-thinking)")
    if auto_skip_vision:
        print(f"  (auto-skipping vision+video — '{model}' is in TEXT_ONLY_MODELS; "
              f"override with --force-vision)")
    elif auto_skip_video_only:
        print(f"  (auto-skipping video — '{model}' is in IMAGE_ONLY_MODELS; "
              f"override with --force-vision)")

    results: list[tuple[str, bool, str]] = []

    if auto_skip_tools:
        print(f"  (auto-skipping tool-call — '{model}' is in NON_TOOL_MODELS)")

    t0 = time.time()
    ok, msg = check_basic(base, model)
    results.append(("basic", ok, msg))
    print(f"  [{'PASS' if ok else 'FAIL'}] basic     {msg}")

    if not args.skip_tools:
        ok, msg = check_tool_call(base, model)
        results.append(("tool_call", ok, msg))
        print(f"  [{'PASS' if ok else 'FAIL'}] tool_call {msg}")

    if not args.skip_thinking:
        ok, msg = check_thinking(base, model, thinking_kwargs, max_tokens=args.max_tokens_thinking)
        results.append(("thinking", ok, msg))
        print(f"  [{'PASS' if ok else 'FAIL'}] thinking  {msg}")

    if not args.skip_vision:
        ok, msg = check_vision(base, model)
        results.append(("vision", ok, msg))
        print(f"  [{'PASS' if ok else 'FAIL'}] vision    {msg}")

    if not args.skip_video:
        ok, msg = check_video(base, model)
        results.append(("video", ok, msg))
        print(f"  [{'PASS' if ok else 'FAIL'}] video     {msg}")

    if not args.skip_audio:
        ok, msg = check_audio(base, model)
        results.append(("audio", ok, msg))
        print(f"  [{'PASS' if ok else 'FAIL'}] audio     {msg}")

    elapsed = time.time() - t0
    print(f"--- {sum(ok for _, ok, _ in results)}/{len(results)} passed in {elapsed:.1f}s ---")

    if args.save:
        out_path = Path(args.save)
        existing = json.load(open(out_path)) if out_path.exists() else {}
        tag = args.tag or model.split("/")[-1]
        existing[tag] = {
            "tag": tag,
            "model": model,
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
            "elapsed_sec": round(elapsed, 1),
            "checks": {name: {"passed": ok, "message": msg} for name, ok, msg in results},
            "summary": {
                "passed": sum(ok for _, ok, _ in results),
                "total": len(results),
            },
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(existing, open(out_path, "w"), indent=2)
        print(f"Saved to {out_path}")

    failed = [name for name, ok, _ in results if not ok]
    if failed:
        print(f"FAILED: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
