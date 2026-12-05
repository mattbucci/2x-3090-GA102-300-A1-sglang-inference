"""Check the [3090 qwen4-ampere] E4M3FN byte decode in the PLE gather kernel against torch's conversion."""
import torch

from sglang.srt.models.qwen4_exp import _gather_ple_embedding_from_pinned_kernel

dim = 2048
codes = torch.arange(256, dtype=torch.uint8)
codes = codes[(codes != 0x7F) & (codes != 0xFF)]  # E4M3FN NaN encodings
rows = 64
table_u8 = codes[torch.randint(0, codes.numel(), (rows, dim))]
table_u8[0, : codes.numel()] = codes  # every finite code at least once
table = table_u8.view(torch.float8_e4m3fn).pin_memory()
ids = torch.tensor([0, 5, 63, 17, 200, -1, 0], device="cuda")  # 200 / -1 are out of the shard
out = torch.empty(ids.numel(), dim, dtype=torch.bfloat16, device="cuda")
_gather_ple_embedding_from_pinned_kernel[(ids.numel(),)](
    table.data_ptr(), ids, out, embedding_dim=dim, tp_vocab_start=0, tp_vocab_end=rows,
    is_fp8=True, BLOCK_D=dim,
)
ref = table.float().to(torch.bfloat16).cuda()
ids_c = ids.clamp(0, rows - 1)
expect = ref[ids_c]
expect[(ids < 0) | (ids >= rows)] = 0
assert torch.equal(out, expect), (out - expect).abs().max()
print("ok: E4M3FN decode bit-exact on", codes.numel(), "codes, out-of-shard rows zeroed")
