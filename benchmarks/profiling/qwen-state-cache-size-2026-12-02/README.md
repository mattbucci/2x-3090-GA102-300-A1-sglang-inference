# Recurrent-state cache size on the Qwen GDN presets (issue #42, 2026-12-02)

`--max-mamba-cache-size` was 8 on every Qwen3.6 / 3.8 preset. The prefix tree keeps the KV of many prompts, the
recurrent (GDN) state cache keeps 8 checkpoints, and a long prompt takes several: a repeat of a request re-prefilled
from zero once a few other prompts had been served in between. `cachehit.py`: N distinct prompts, then each again;
a repeat "hits" when over 90 % of its prompt comes from the cache. `chains.log` has every boot.

| preset | size | KV pool | hits, 10 prompts of ~1.6K / ~11K tokens | decode at 260K |
|---|---|---|---|---|
| qwen38 | 8 | 448,977 | 0 / 0 (4 prompts: 4 of 4 / 0 of 4) | 79.6 |
| qwen38 | **32** | 342,858 | 10 / 10 (20 prompts: 20 / 0) | 79.4 |
| qwen38 | 64 | 201,365 | 10 / 10 | under the window |
| qwopus38 | 8 -> **32** | 448,977 -> 342,858 | 0 / 0 -> 10 / 10 | 74.8 |
| qwen36 | 8 -> **32** | 1,263,550 -> 1,012,030 | 0 / 0 -> 10 / 10 | 211.9 |
| qwen36-ream | 8 -> **32** | 1,654,532 -> 1,448,742 | 0 / 0 -> 10 / 10 | 213.4 |
| qwen36-dense | 8 | 448,977 | 0 / 0 | |
| qwen36-dense | 16 | 378,231 | 10 / 0 | 89.0 |
| qwen36-dense | **24** | 325,171 | 10 / 10 | 89.0 |
| qwen36-dense | 32 | 254,425 | 10 / 10 | under the window |
| nemotron3-omni | 8 -> **32** | 4,868,095 -> 4,484,639 | 0 / 0 -> 10 / 10 | 195.1 |
| qwen36-vl-reap | 8 -> **32** | 2,421,823 -> 2,270,911 | 0 / 0 -> 10 / 10 | 184.3 |

Defaults changed to the bold sizes (`MAMBA_CACHE_SIZE` overrides). A slot costs about 4.4K tokens of pool on the
27B Qwen3.8 presets and 7.7K on qwen36-dense; decode is unchanged at every size that keeps the window.
qwen36-dense-ct takes qwen36-dense's 24 unmeasured (same model, another build). Not measured: the turn cost a miss had in a
real agent session; more than 10 interleaved 11K prompts (20 miss at 32 on qwen38).
