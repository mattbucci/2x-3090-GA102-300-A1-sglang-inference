"""Calibration dataset builder for AWQ/GPTQ quantization.

Past calibrations used text-only Open-Platypus which silently regressed:
  - Qwen3.5 thinking: infinite <think> loop because no thinking traces in calibration
  - Devstral/Gemma4 vision: vision projector drifts because no image tokens

This module assembles mixed calibration sets that preserve all capabilities
a model ships with. Use via `build_calibration_dataset(...)` below.

Dataset choices (2026-04):
  - Thinking:  a-m-team/AM-Thinking-v1-Distilled   (Qwen3-generated, verified <think> tags)
  - Thinking:  glaiveai/reasoning-v1-20m           (native <think>, 22M rows, fallback)
  - Math+CoT:  AI-MO/NuminaMath-CoT                (+9.81% GPTQ accuracy vs WikiText2)
  - Chat:      HuggingFaceH4/ultrachat_200k        (general multi-turn dialogue)
  - Vision:    liuhaotian/LLaVA-Instruct-150K      (image + conversation pairs)
  - Code:      bigcode/the-stack-smol              (domain data for coder models)

Chat template is applied with `enable_thinking=True` when the model supports it,
so the resulting calibration text contains the exact `<think>...</think>` structure
the model must learn to terminate.
"""
from __future__ import annotations

import ast
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Callable

from datasets import Dataset, load_dataset


@dataclass
class Mix:
    """A weighted slice of a HF dataset with a formatter that turns it into messages."""
    name: str
    hf_name: str
    split: str
    weight: float
    format_fn: Callable[[dict], list[dict]]
    streaming: bool = False
    config: str | None = None
    # Some HF datasets (e.g. liuhaotian/LLaVA-Instruct-150K) ship multiple files
    # with diverging schemas; the default load_dataset() concatenation hits a
    # DatasetGenerationError mid-stream. Setting data_files to a specific file
    # forces a clean single-file load.
    data_files: str | None = None
    # Optional per-row tool-definitions extractor. When set, build_calibration_dataset
    # stores tools=tools_fn(row) on each row, and rows_to_text passes them to
    # apply_chat_template so the Mistral/Devstral `[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]`
    # + `[TOOL_CALLS]name[ARGS]args` token pathways appear in calibration — the
    # under-calibrated rare-token route is the root cause we fix for Devstral.
    tools_fn: Callable[[dict], list[dict] | None] | None = None


def _am_thinking(row: dict) -> list[dict]:
    """AM-Thinking-v1-Distilled: `conversations` list (from/value) + optional `system`."""
    msgs = []
    if row.get("system"):
        msgs.append({"role": "system", "content": row["system"]})
    for turn in row.get("conversations", []):
        role = {"human": "user", "gpt": "assistant"}.get(turn.get("from"), turn.get("from", "user"))
        msgs.append({"role": role, "content": turn.get("value", "")})
    return msgs


def _glaive_reasoning(row: dict) -> list[dict]:
    """glaiveai/reasoning-v1-20m: `prompt` + `response` (response already has <think>)."""
    return [
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["response"]},
    ]


def _numina_math(row: dict) -> list[dict]:
    """NuminaMath-CoT: `problem` + `solution`."""
    return [
        {"role": "user", "content": row["problem"]},
        {"role": "assistant", "content": row["solution"]},
    ]


def _ultrachat(row: dict) -> list[dict]:
    """HF ultrachat_200k: already in messages format."""
    return row["messages"]


def _llava_instruct(row: dict) -> list[dict]:
    """LLaVA-Instruct-150K: `conversations` list of {"from","value"}. Images handled separately."""
    msgs = []
    for turn in row.get("conversations", []):
        role = {"human": "user", "gpt": "assistant"}.get(turn["from"], turn["from"])
        msgs.append({"role": role, "content": turn["value"]})
    return msgs


def _thestack_code(row: dict) -> list[dict]:
    """bigcode/the-stack-smol: raw code as assistant response to 'show me code' prompt."""
    content = row.get("content", "")[:4000]
    return [
        {"role": "user", "content": "Show me a code example."},
        {"role": "assistant", "content": content},
    ]


def _code_instruct(row: dict) -> list[dict]:
    """iamtarun/python_code_instructions_18k_alpaca: instruction (+optional input) -> code output.

    Non-gated replacement for bigcode/the-stack-smol (which now requires access
    approval). Instruction->code pairs give more realistic coder activations than
    raw code dumps, and render cleanly through the chat template.
    """
    instr = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    user = instr if not inp else f"{instr}\n\n{inp}"
    return [
        {"role": "user", "content": user or "Write a Python function."},
        {"role": "assistant", "content": row.get("output", "")},
    ]


def _codefeedback(row: dict) -> list[dict]:
    """m-a-p/CodeFeedback-Filtered-Instruction: `query` -> `answer` (prose + code,
    several languages). Rows render to about 590 tokens at the median, against
    about 220 for `code_instruct`, half of which is the template's preamble."""
    q, a = (row.get("query") or "").strip(), (row.get("answer") or "").strip()
    if not q or not a:
        return []
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def _common_voice_audio(row: dict) -> list[dict]:
    """Mozilla Common Voice: short transcribed speech samples (Gemma 4 audio).

    Renders as a transcribe turn with `<|audio|>` placeholder.  Audio bytes
    dropped at calibration text-render time (audio encoder isn't quantized).
    Used for the `thinking_vision_video_audio` recipe (Gemma 4 only — Qwen
    family has no audio path).
    """
    text = row.get("sentence") or row.get("text") or ""
    return [
        {"role": "user", "content": "<|audio|> Transcribe the speech in this clip."},
        {"role": "assistant", "content": text},
    ]


def _vatex_video(row: dict) -> list[dict]:
    """VATEX: video captioning (legacy fallback).  Each row has `videoID` and
    an English caption.  Kept as a stable fallback when LLaVA-Video-178K is
    unreachable; for production calibration prefer `llava_video_178k`.
    """
    cap = row.get("enCap") or row.get("caption") or ""
    if isinstance(cap, list):
        cap = cap[0] if cap else ""
    return [
        {"role": "user", "content": "<|video|> Describe what happens in this video."},
        {"role": "assistant", "content": cap},
    ]


def _llava_video_178k(row: dict) -> list[dict]:
    """lmms-lab/LLaVA-Video-178K: instruction-tuning video data.

    Schema: `id`, `video` (path), `conversations` list of {"from","value"}
    where the first turn typically embeds `<image>` or `<video>` placeholders.
    Per LLaVA-Video paper: 178K caption entries + 960K open-ended QA + 196K
    multiple-choice — already in chat format, sampled at FPS=1 over dynamic
    untrimmed videos.  This is the gold-standard video calibration set as of
    2026; superior to VATEX caption-only because the assistant turns include
    detailed temporal reasoning and QA structure.
    """
    msgs = []
    for turn in row.get("conversations", []):
        role = {"human": "user", "gpt": "assistant"}.get(turn.get("from"), turn.get("from", "user"))
        content = turn.get("value", "")
        # Normalize the placeholder so it lines up with our chat-template
        # rendering rules (we strip raw bytes; what matters is the LM sees
        # a token slot in the prompt position where vision embeddings would go).
        content = content.replace("<image>", "<|image|>").replace("<video>", "<|video|>")
        msgs.append({"role": role, "content": content})
    return msgs


def _covost2_audio(row: dict) -> list[dict]:
    """Audio transcription instruction (renders with `<|audio|>` placeholder).

    Source: `facebook/voxpopuli` (en) — European-parliament speech with `raw_text` /
    `normalized_text` transcripts. Replaces `google/covost2` which was removed
    from the Hub on 2026-06-06. The encoder-pathway calibration surface (the
    `<|audio|>` token + an assistant transcript reply) is what matters for
    Gemma 4 / Nemotron-Omni audio quality; translation-target labels weren't
    load-bearing because the text-side is already calibrated by glaive + ultrachat.
    Audio bytes are dropped at calibration text-render time.
    """
    text = (
        row.get("raw_text")
        or row.get("normalized_text")
        or row.get("sentence")
        or row.get("text")
        or ""
    )
    return [
        {"role": "user", "content": "<|audio|> Transcribe the speech in this clip."},
        {"role": "assistant", "content": text},
    ]


# `(?:\s|\\n)*`: about 45 % of the rows (the ExpertQAExtractor family) separate
# the tag from the payload with a LITERAL backslash-n, not a newline. With a
# plain `\s*` those rows never matched and kept their call as raw text.
_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>(?:\s|\\n)*(\{.*?\})(?:\s|\\n)*</tool_call>", re.DOTALL)
_HERMES_TOOL_RESP_RE = re.compile(r"<tool_response>(?:\s|\\n)*(.*?)(?:\s|\\n)*</tool_response>", re.DOTALL)


def _hermes_tools(row: dict) -> list[dict]:
    """NousResearch/hermes-function-calling-v1: parse the conversation into messages
    with STRUCTURED `tool_calls` so the chat template renders the model's real
    inference tokens (e.g. Devstral: `[TOOL_CALLS]name[ARGS]args`). Hermes encodes
    the assistant tool-call as `<tool_call>{"name":..., "arguments":...}</tool_call>`
    XML inside the `gpt` turn — we extract it into the OpenAI tool_calls schema.
    Hermes' `system` turn embeds `<tools>` XML; we DROP it because the tool defs
    are passed separately via `tools_fn` (template's `[AVAILABLE_TOOLS]` block),
    otherwise the tools would render twice.
    """
    convs = row.get("conversations")
    if isinstance(convs, str):
        try:
            convs = json.loads(convs)
        except Exception:
            return []
    if not isinstance(convs, list):
        return []
    msgs: list[dict] = []
    for t in convs:
        frm = t.get("from")
        val = t.get("value", "") or ""
        if frm == "system":
            continue
        if frm == "human":
            msgs.append({"role": "user", "content": val})
        elif frm == "gpt":
            tcs = _HERMES_TOOL_CALL_RE.findall(val)
            if tcs:
                tool_calls: list[dict] = []
                for tc in tcs:
                    try:
                        d = json.loads(tc)
                    except Exception:
                        # A share of the dataset writes the call as a Python
                        # literal (single-quoted strings): not JSON, but the
                        # same structure. Without this the row kept its raw
                        # `<tool_call>` text and rendered as plain content.
                        try:
                            d = ast.literal_eval(tc)
                        except Exception:
                            continue
                    if not isinstance(d, dict):
                        continue
                    args = d.get("arguments")
                    if not isinstance(args, (str, dict)):
                        args = {}
                    tool_calls.append({
                        "type": "function",
                        "function": {
                            "name": d.get("name", ""),
                            "arguments": args,
                        },
                    })
                if tool_calls:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                else:
                    msgs.append({"role": "assistant", "content": val})
            else:
                msgs.append({"role": "assistant", "content": val})
        elif frm == "tool":
            # one tool message per response block: a turn that answers two
            # calls holds two blocks
            for content in (_HERMES_TOOL_RESP_RE.findall(val) or [val]):
                msgs.append({"role": "tool", "content": content})
    return msgs


def _hermes_tools_extract(row: dict):
    """Pull the OpenAI-format tool definitions list out of a Hermes row."""
    t = row.get("tools")
    if isinstance(t, str):
        try:
            return json.loads(t)
        except Exception:
            return None
    return t


# --- Registry of available mixes ---

MIXES: dict[str, Mix] = {
    "am_thinking": Mix(
        # Source redirected 2026-06-06: AM-Thinking-v1-Distilled's schema
        # drifted (nested `info` struct that `datasets` cannot cast to
        # `Json(decode=True)`) — eager AND streaming loads both error out.
        # Glaive carries the same `<think>…</think>` traces and is the
        # documented fallback in rules-for-agents.md. Registry key kept so
        # the 7 recipes referencing `am_thinking` keep working.
        "am_thinking", "glaiveai/reasoning-v1-20m",
        split="train", weight=0.0, format_fn=_glaive_reasoning, streaming=True,
    ),
    "glaive_reasoning": Mix(
        "glaive_reasoning", "glaiveai/reasoning-v1-20m",
        split="train", weight=0.0, format_fn=_glaive_reasoning, streaming=True,
    ),
    "numina_math": Mix(
        "numina_math", "AI-MO/NuminaMath-CoT",
        split="train", weight=0.0, format_fn=_numina_math,
    ),
    "ultrachat": Mix(
        "ultrachat", "HuggingFaceH4/ultrachat_200k",
        split="train_sft", weight=0.0, format_fn=_ultrachat,
    ),
    "llava_instruct": Mix(
        "llava_instruct", "liuhaotian/LLaVA-Instruct-150K",
        split="train", weight=0.0, format_fn=_llava_instruct,
        # Pin to the canonical 158K-row file; without data_files load_dataset
        # tries to concat all files (llava_instruct_150k.json,
        # complex_reasoning_77k.json, conversation_58k.json, …) which raises
        # DatasetGenerationError on schema divergence after ~394K rows.
        data_files="llava_instruct_150k.json",
    ),
    "thestack_code": Mix(
        "thestack_code", "bigcode/the-stack-smol",
        split="train", weight=0.0, format_fn=_thestack_code,
        config="data/python",
    ),
    "code_instruct": Mix(
        "code_instruct", "iamtarun/python_code_instructions_18k_alpaca",
        split="train", weight=0.0, format_fn=_code_instruct,
    ),
    # Longer code rows than `code_instruct`. GPTQ statistics are weighted by
    # TOKENS, not rows: at 40 % of the rows `code_instruct` was about 6 % of
    # the tokens of a thinking + tools mix.
    "codefeedback": Mix(
        "codefeedback", "m-a-p/CodeFeedback-Filtered-Instruction",
        split="train", weight=0.0, format_fn=_codefeedback, streaming=True,
    ),
    "vatex_video": Mix(
        "vatex_video", "Multimodal-Fatima/VATEX",
        split="train", weight=0.0, format_fn=_vatex_video, streaming=True,
    ),
    "llava_video_178k": Mix(
        "llava_video_178k", "lmms-lab/LLaVA-Video-178K",
        split="caption", weight=0.0, format_fn=_llava_video_178k, streaming=True,
        config="0_30_s_academic_v0_1",
    ),
    "common_voice_audio": Mix(
        # Source redirected 2026-06-06: mozilla-foundation/common_voice_17_0 is
        # now gated (HF 401) and the @11dc8835 revision is empty. LibriSpeech
        # ASR `clean/train.100` is open, well-known, and has a `text` field
        # the existing `_common_voice_audio` formatter (sentence|text) handles.
        "common_voice_audio", "openslr/librispeech_asr",
        split="train.100", weight=0.0, format_fn=_common_voice_audio, streaming=True,
        config="clean",
    ),
    "covost2_audio": Mix(
        # Source redirected 2026-06-06: google/covost2 was removed from the
        # Hub. VoxPopuli (en) covers the same audio-instruction surface —
        # raw_text/normalized_text transcripts; `_covost2_audio` reads either.
        "covost2_audio", "facebook/voxpopuli",
        split="train", weight=0.0, format_fn=_covost2_audio, streaming=True,
        config="en",
    ),
    "hermes_tools": Mix(
        "hermes_tools", "NousResearch/hermes-function-calling-v1",
        split="train", weight=0.0, format_fn=_hermes_tools, streaming=True,
        config="func_calling_singleturn",
        tools_fn=_hermes_tools_extract,
    ),
    # Same source, the multi-turn config: user -> assistant tool call -> tool
    # result -> assistant answer. The single-turn config above ends at the
    # call, so a set built from it holds no tool RESULT turn at all — the turn
    # an agentic model reads most.
    "hermes_tools_multiturn": Mix(
        "hermes_tools_multiturn", "NousResearch/hermes-function-calling-v1",
        split="train", weight=0.0, format_fn=_hermes_tools, streaming=True,
        config="func_calling",
        tools_fn=_hermes_tools_extract,
    ),
}


# --- Per-model recipes ---

# Fractions must sum to 1.0.  Keys must exist in MIXES.

RECIPE_THINKING_TEXT = {
    # Text-only thinking model (Qwen3.5-27B dense, Qwen3.5-35B MoE).
    "am_thinking": 0.50,
    "numina_math": 0.25,
    "ultrachat": 0.25,
}

RECIPE_THINKING_VISION = {
    # Thinking + vision (Gemma4 26B MoE, Gemma4 31B).
    # Image pairs MUST be present so the MM projector sees real vision activations.
    "am_thinking": 0.40,
    "llava_instruct": 0.30,
    "numina_math": 0.15,
    "ultrachat": 0.15,
}

RECIPE_THINKING_VISION_VIDEO = {
    # Thinking + vision + video (Gemma 4 / Qwen3.5/3.6 native multimodal).
    # llava_video_178k is the gold-standard video instruction set
    # (178K captions + 960K open-ended QA + 196K MC, FPS=1 untrimmed video,
    # already in chat-template format).  Replaces VATEX caption-only.
    "am_thinking": 0.30,
    "llava_instruct": 0.25,        # static images
    "llava_video_178k": 0.20,       # video instruction (chat-format QA + captions)
    "numina_math": 0.15,
    "ultrachat": 0.10,
}

RECIPE_THINKING_VISION_VIDEO_AUDIO = {
    # Full Gemma 4 multimodal: thinking + vision + video + audio.
    # Audio mix combines Common Voice (transcription) + CoVoST2 (instruction-
    # style speech translation) — covers both straight ASR and the prompt
    # patterns Gemma 4's audio encoder needs.  No Qwen variant uses this —
    # Qwen3.5/3.6 have no audio path.
    "am_thinking": 0.20,
    "llava_instruct": 0.18,
    "llava_video_178k": 0.18,
    "common_voice_audio": 0.10,
    "covost2_audio": 0.10,
    "numina_math": 0.12,
    "ultrachat": 0.12,
}

RECIPE_CODE_VISION = {
    # Coder + vision (Devstral).  Code heavy, vision preserved, minimal thinking.
    "thestack_code": 0.45,
    "llava_instruct": 0.25,
    "ultrachat": 0.20,
    "numina_math": 0.10,
}

RECIPE_CODE_VISION_TOOLS = {
    # Devstral-2 multimodal agentic: code-heavy with strong tool-format coverage
    # AND preserved vision. The under-calibrated `[TOOL_CALLS]`/`[AVAILABLE_TOOLS]`
    # pathway is the root cause we proved devstral tool-calling fails on; 30%
    # Hermes function-calling forces those rare-token routes to see real
    # activations. `tools_fn` is wired so apply_chat_template gets `tools=…`
    # and renders the full Mistral tool prompt at calibration time.
    "code_instruct":  0.30,
    "hermes_tools":   0.30,
    "llava_instruct": 0.20,
    "ultrachat":      0.10,
    "numina_math":    0.10,
}

RECIPE_CODE_THINKING = {
    # Coder with optional thinking (Qwen3-Coder-30B, Coder-Next 80B).
    "thestack_code": 0.40,
    "am_thinking": 0.25,
    "numina_math": 0.20,
    "ultrachat": 0.15,
}

RECIPE_BALANCED_THINKING_VISION = {
    # Balanced thinking + non-thinking + vision (Qwen3.5/3.6 family with
    # `enable_thinking` runtime toggle).  Existing `thinking_vision` recipe
    # is 70% thinking-tagged / 30% non-thinking — fine for thinking-default
    # workloads but starves the model of non-thinking traces, contributing to
    # the `</think>\nX\n</think>…` repetition loop M4 + 3090 audited on
    # Qwen3.5-27B / Qwen3-30B-MoE / Qwen3-32B (validator confirms with
    # `enable_thinking=True` on the AWQ uploads).  This recipe rebalances
    # to ~40/60 thinking/non-thinking so both modes see real activations.
    "am_thinking": 0.30,        # explicit thinking traces (terminated </think>)
    "llava_instruct": 0.25,     # vision Q&A (no thinking tags)
    "ultrachat": 0.25,          # plain chat (no thinking tags)
    "numina_math": 0.10,        # math reasoning (mixed thinking)
    "thestack_code": 0.10,      # code (no thinking)
    # Effective: thinking ≈ 40% (am_thinking + numina_math),
    #            non-thinking ≈ 60% (llava_instruct + ultrachat + thestack_code).
}

RECIPE_OMNI_THINKING_TOOLS = {
    # Nemotron-3-Nano-Omni-Reasoning: thinking + vision + video + audio + tool.
    # The Omni model has every live modality plus an XML tool-call pathway
    # (<tool_call><function=...>) that needs explicit coverage. Builds on
    # RECIPE_THINKING_VISION_VIDEO_AUDIO + a hermes_tools slice for the
    # tool-format tokens (same XML shape the model lists in its system prompt;
    # served via --tool-call-parser qwen3_coder per LMSYS).
    "am_thinking":        0.18,   # thinking traces (terminated </think>)
    "llava_instruct":     0.15,   # image
    "llava_video_178k":   0.15,   # video
    "common_voice_audio": 0.10,   # ASR
    "covost2_audio":      0.10,   # instruction-style speech (translation/QA)
    "hermes_tools":       0.12,   # function-calling — exposes <tool_call> tokens
    "numina_math":        0.10,   # math reasoning
    "ultrachat":          0.10,   # plain chat
}

RECIPE_BALANCED_THINKING_TEXT = {
    # Text-only counterpart to balanced_thinking_vision — for models without
    # a vision tower (Qwen3.5-27B dense+DeltaNet, Qwen3.5-35B MoE).  Existing
    # `thinking_text` recipe is 50/25/25 across am_thinking/numina/ultrachat
    # ≈ 75% thinking-tagged, same starvation problem.  This one rebalances
    # to ~40/60 thinking/non-thinking with all-text data.
    "am_thinking": 0.30,        # explicit thinking traces (terminated </think>)
    "ultrachat": 0.35,          # plain chat (no thinking tags) — dominant non-thinking
    "numina_math": 0.15,        # math reasoning (mixed thinking)
    "thestack_code": 0.20,      # code (no thinking)
    # Effective: thinking ≈ 45% (am_thinking + numina_math),
    #            non-thinking ≈ 55% (ultrachat + thestack_code).
}

RECIPES = {
    "thinking_text": RECIPE_THINKING_TEXT,
    "thinking_vision": RECIPE_THINKING_VISION,
    "thinking_vision_video": RECIPE_THINKING_VISION_VIDEO,
    "thinking_vision_video_audio": RECIPE_THINKING_VISION_VIDEO_AUDIO,
    "code_vision": RECIPE_CODE_VISION,
    "code_vision_tools": RECIPE_CODE_VISION_TOOLS,
    "code_thinking": RECIPE_CODE_THINKING,
    "balanced_thinking_vision": RECIPE_BALANCED_THINKING_VISION,
    "balanced_thinking_text": RECIPE_BALANCED_THINKING_TEXT,
    "omni_thinking_tools": RECIPE_OMNI_THINKING_TOOLS,
}


# --- Builder ---


def _load_slice(mix: Mix, n: int, seed: int) -> list[dict]:
    """Load `n` rows from a mix, returning raw HF rows.  Streaming-safe."""
    print(f"  [{mix.name}] loading {n} samples from {mix.hf_name}")
    try:
        load_kwargs = {"name": mix.config}
        if mix.data_files:
            load_kwargs["data_files"] = mix.data_files
        if mix.streaming:
            ds = load_dataset(
                mix.hf_name,
                split=mix.split,
                streaming=True,
                **load_kwargs,
            )
            ds = ds.shuffle(seed=seed, buffer_size=10_000)
            rows = []
            for row in ds:
                rows.append(row)
                if len(rows) >= n:
                    break
            return rows
        else:
            ds = load_dataset(
                mix.hf_name,
                split=f"{mix.split}[:{max(n * 3, n + 100)}]",
                **load_kwargs,
            )
            ds = ds.shuffle(seed=seed)
            return [ds[i] for i in range(min(n, len(ds)))]
    except Exception as e:
        print(f"  [{mix.name}] FAILED to load: {e!r}")
        return []


def build_calibration_dataset(
    recipe: str | dict,
    num_samples: int,
    seed: int = 42,
    fallback_mix: str = "ultrachat",
) -> list[dict]:
    """Build a mixed calibration dataset as a list of rows.

    Each returned row is a dict with:
      - "messages": list[{"role", "content"}]  (always present)
      - "images":   list[PIL.Image or path]     (only for vision mixes, may be empty)
      - "source":   str                         (which mix it came from)

    Args:
      recipe: recipe name (e.g. "thinking_vision") or dict {mix_name: weight}
      num_samples: total rows across all mixes (rounded per-mix)
      seed: shuffle seed
      fallback_mix: if a mix fails to load, pad with this one
    """
    if isinstance(recipe, str):
        if recipe not in RECIPES:
            raise ValueError(f"Unknown recipe {recipe!r}.  Available: {list(RECIPES)}")
        weights = RECIPES[recipe]
    else:
        weights = recipe

    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 1e-3:
        raise ValueError(f"Recipe weights must sum to 1.0, got {total_weight}")

    print(f"Building calibration set ({num_samples} samples, recipe={recipe}):")
    for name, w in weights.items():
        print(f"  {name:<20} {w:.2%} -> {int(round(num_samples * w))} samples")

    rows: list[dict] = []
    for mix_name, weight in weights.items():
        if mix_name not in MIXES:
            print(f"  [{mix_name}] NOT in registry, skipping")
            continue
        n = int(round(num_samples * weight))
        raw = _load_slice(MIXES[mix_name], n, seed)
        mix = MIXES[mix_name]
        for row in raw:
            messages = mix.format_fn(row)
            images = row.get("image") or row.get("images") or []
            if images and not isinstance(images, list):
                images = [images]
            tools = mix.tools_fn(row) if mix.tools_fn is not None else None
            rows.append({
                "messages": messages,
                "images": images,
                "source": mix.name,
                "tools": tools,
            })

    # Pad to num_samples with fallback if any mix under-delivered
    deficit = num_samples - len(rows)
    if deficit > 0 and fallback_mix in MIXES:
        print(f"  Padding {deficit} samples from {fallback_mix}")
        extra = _load_slice(MIXES[fallback_mix], deficit, seed + 1)
        fb_mix = MIXES[fallback_mix]
        for row in extra:
            tools = fb_mix.tools_fn(row) if fb_mix.tools_fn is not None else None
            rows.append({
                "messages": fb_mix.format_fn(row),
                "images": [],
                "source": fallback_mix,
                "tools": tools,
            })

    random.Random(seed).shuffle(rows)
    rows = rows[:num_samples]

    # Report what we actually got
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print("Final mix:")
    for name, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<20} {c:4d}  ({c/len(rows):.1%})")

    return rows


# --- Text rendering for text-only GPTQ (no multimodal) ---


def rows_to_text(
    rows: list[dict],
    tokenizer,
    enable_thinking: bool = True,
    drop_images: bool = True,
    max_samples: int | None = None,
) -> Dataset:
    """Render rows into a text-only HF Dataset for llm-compressor oneshot.

    Applies chat template with thinking enabled so that <think> tags appear in
    the calibration text.  Vision rows have images dropped here — use
    `rows_to_multimodal` for models with image encoders.
    """
    out = []
    for row in rows[:max_samples] if max_samples else rows:
        if row["images"] and drop_images:
            # Strip <image> placeholders from message content if present (content may
            # be a list-of-blocks in some sources — only str needs the replace).
            msgs = []
            for m in row["messages"]:
                c = m.get("content")
                msgs.append({**m, "content": c.replace("<image>", "").strip() if isinstance(c, str) else c})
        else:
            msgs = row["messages"]
        tools_arg = row.get("tools") if isinstance(row, dict) else None
        base_kwargs: dict = dict(tokenize=False, add_generation_prompt=False)
        if tools_arg:
            base_kwargs["tools"] = tools_arg
        try:
            text = tokenizer.apply_chat_template(
                msgs, enable_thinking=enable_thinking, **base_kwargs,
            )
        except TypeError:
            # Older tokenizers don't accept enable_thinking
            text = tokenizer.apply_chat_template(msgs, **base_kwargs)
        except Exception as e:
            # Bad tool-row (e.g. role alternation under a strict template) — skip.
            # We'd rather lose a calibration row than poison the dataset.
            print(f"  [rows_to_text] skipping row (source={row.get('source')}): {type(e).__name__}: {str(e)[:120]}")
            continue
        if text:
            out.append({"text": text})
    return Dataset.from_list(out)


_THINK_SPLIT_RE = re.compile(r"^\s*<think>\s*(.*?)\s*(?:</think>\s*(.*))?$", re.DOTALL)


def rows_with_structured_reasoning(rows: list[dict]) -> list[dict]:
    """Rows for chat templates that take reasoning and tool calls as message
    FIELDS instead of inline text. Returns new rows; the input is not changed.

    The thinking mixes carry their trace as `<think>…</think>` at the start of
    the assistant content. Qwen-family templates read exactly that. A template
    that renders reasoning from `reasoning_content` (Cohere2's
    `<|START_THINKING|>…<|END_THINKING|>`) prints the tags as ordinary response
    text instead, and the calibration set then holds no native thinking tokens
    at all — while `verify_thinking_preserved` still passes, because the
    literal `<think>` is there. This moves the trace into `reasoning_content`
    and leaves the answer in `content`.

    Tool rows: every assistant tool call gets an `id`, every tool message the
    `tool_call_id` of the call it answers (in order), and string arguments
    become objects — what templates that pair results with calls by id need
    (Cohere2 drops a tool message whose id it has already seen).
    """
    out = []
    for row in rows:
        msgs, pending, n = [], [], 0
        for m in row["messages"]:
            m = dict(m)
            if m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, str):
                    mt = _THINK_SPLIT_RE.match(c)
                    if mt:
                        m["reasoning_content"] = mt.group(1)
                        m["content"] = mt.group(2) or ""
                if m.get("tool_calls"):
                    tcs = []
                    for tc in m["tool_calls"]:
                        fn = dict(tc.get("function") or {})
                        if isinstance(fn.get("arguments"), str):
                            try:
                                fn["arguments"] = json.loads(fn["arguments"])
                            except Exception:
                                fn["arguments"] = {"input": fn["arguments"]}
                        tc = {**tc, "function": fn, "id": tc.get("id") or f"call_{n}"}
                        n += 1
                        tcs.append(tc)
                        pending.append(tc["id"])
                    m["tool_calls"] = tcs
            elif m.get("role") == "tool" and not m.get("tool_call_id"):
                m["tool_call_id"] = pending.pop(0) if pending else f"call_{n}"
                n += 1
            msgs.append(m)
        out.append({**row, "messages": msgs})
    return out


def tokenize_text_dataset(
    dataset: Dataset,
    tokenizer,
    max_length: int,
) -> Dataset:
    """Pre-tokenize a text-only dataset for llm-compressor oneshot().

    Matches the pattern used by `quantize_qwen35_thinking_aware.py` and friends:
    returns a dataset with `input_ids` + `attention_mask`, text column dropped.
    """
    def _tok(sample):
        return tokenizer(
            sample["text"],
            padding=False,
            max_length=max_length,
            truncation=True,
            add_special_tokens=False,
        )

    return dataset.map(_tok, remove_columns=dataset.column_names)


def verify_thinking_preserved(dataset: Dataset, min_fraction: float = 0.10) -> None:
    """Sanity check: confirm <think>...</think> appears in the rendered text.

    If the chat template silently dropped thinking tags, this catches it before
    we spend 6h calibrating on the wrong data.
    """
    n = 0
    for row in dataset:
        if "<think>" in row["text"] or "<|channel>" in row["text"]:
            n += 1
    frac = n / max(1, len(dataset))
    print(f"Thinking-tagged rows: {n}/{len(dataset)} ({frac:.1%})")
    if frac < min_fraction:
        raise RuntimeError(
            f"Only {frac:.1%} of calibration rows contain thinking tags "
            f"(expected >={min_fraction:.0%}).  "
            f"The chat template may be stripping them — check tokenizer config "
            f"and enable_thinking flag."
        )


if __name__ == "__main__":
    # Smoke test: load 64 samples of the thinking_text recipe
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", default="thinking_text", choices=list(RECIPES))
    p.add_argument("--n", type=int, default=64)
    args = p.parse_args()

    rows = build_calibration_dataset(args.recipe, args.n)
    print(f"\nGot {len(rows)} rows")
    print("First row sample:")
    print(f"  source: {rows[0]['source']}")
    print(f"  images: {len(rows[0]['images'])}")
    print(f"  messages[0]: {str(rows[0]['messages'][0])[:200]}")
