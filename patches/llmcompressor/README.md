# Local edits to llmcompressor in the calibration envs

The calibration envs (`quant`, `quant-cohere2`) install llmcompressor from git
(`0.10.1.dev92`, commit `30845208`) and compressed-tensors `0.15.1.dev10`
(`e515fd2`). Two files of that install were edited by hand and are kept here so
the envs can be rebuilt. Everything else in both packages matches the install
record.

| File | Change |
|---|---|
| `modeling/qwen3_moe.py` | Replaces the stock block-level calibration module with `SequentialQwen3MoeExperts`, registered for the fused `Qwen3MoeExperts` class of transformers 5: per-expert `nn.Linear` modules, permanent, so GPTQ can target them and the save writes per-expert keys. Used by the Qwen3-MoE calibrations (`qwen3-ream`, the Coder-30B family). |
| `modeling/__init__.py` | Imports that class in place of the stock one. |

Install into a rebuilt env:

```bash
SP=$(python -c "import llmcompressor, os; print(os.path.dirname(llmcompressor.__file__))")
cp patches/llmcompressor/modeling/qwen3_moe.py patches/llmcompressor/modeling/__init__.py "$SP/modeling/"
```

Check an env for edits that are not recorded here (prints the files whose hash
differs from the install record):

```bash
python scripts/quantize/check_quant_env.py
```

Other fused-experts classes get their calibration module from this repo
instead (`patches/cohere2_moe_unfused_experts.py`,
`scripts/quantize/nemotron_moe_calibration.py`); importing the helper registers
it, no edit of the installed package is needed. New architectures should go
that way.
