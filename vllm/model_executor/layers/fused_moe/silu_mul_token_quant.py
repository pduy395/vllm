# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SiLU-and-mul fused with dynamic per-token FP8 quantization.

Replaces `silu_and_mul` + `scaled_fp8_quant(use_per_token_if_dynamic=True)` when the
next GEMM takes per-token-quantized activations: dense linears through
`maybe_fused_act_quant`, and the Triton MoE experts (for example PTPC-FP8). Under
expert parallelism the first GEMM only writes the rows whose
expert is local. This kernel reads the same `expert_map[topk_ids]` mask and skips the
other rows instead of activating and quantizing them. The second GEMM and the
finalize never read those rows.
"""

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

# The scale floor of `dynamic_per_token_scaled_fp8_quant`, so the scales match the
# unfused path. Defined here so that changes to `QuantFP8` do not move this kernel.
_FP8_MIN_SCALING_FACTOR = 1.0 / (get_fp8_min_max()[1] * 512.0)
# Rows longer than this are processed in blocks (two passes) instead of one block.
_MAX_BLOCK = 4096


@triton.jit
def _silu_mul(x_row, offs, m, H):
    """SiLU-and-mul of one block, rounded and computed like `silu_and_mul`.

    Rounds to the input dtype after the SiLU and after the product, and divides
    with IEEE rounding and accurate `exp` like the CUDA kernels, so the scales
    and FP8 values match `silu_and_mul` + `scaled_fp8_quant` bit for bit in bf16.
    In fp16 a product past the fp16 range saturates instead of becoming inf.
    """
    dt = x_row.dtype.element_ty
    gate = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
    up = tl.load(x_row + H + offs, mask=m, other=0.0).to(tl.float32)
    silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(dt).to(tl.float32)
    return (silu * up).to(dt).to(tl.float32)


@triton.jit
def _silu_mul_token_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    num_experts,
    H,
    stride_x,
    stride_q,
    fp8_max,
    min_scale,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_MASK:
        # Same rule as `moe_align_block_size`: ids outside [0, num_experts) are
        # dropped without reading `expert_map`.
        expert = tl.load(topk_ids_ptr + row)
        if (expert < 0) | (expert >= num_experts):
            return
        if tl.load(expert_map_ptr + expert) < 0:
            return
    x_row = x_ptr + row * stride_x
    q_row = q_ptr + row * stride_q
    if BLOCK >= H:
        # The whole row fits one block: activate once, keep it in registers.
        offs = tl.arange(0, BLOCK)
        m = offs < H
        act = _silu_mul(x_row, offs, m, H)
        amax = tl.max(tl.where(m, tl.abs(act), 0.0), axis=0)
        scale = tl.maximum(tl.div_rn(amax, fp8_max), min_scale)
        q = tl.clamp(tl.div_rn(act, scale), -fp8_max, fp8_max)
        tl.store(q_row + offs, q.to(q_ptr.dtype.element_ty), mask=m)
    else:
        # Long rows: a full-row block spills, so take the amax over blocks and
        # recompute the activation (gate/up are re-read from L2) for the store.
        amax_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, H, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < H
            amax_acc = tl.maximum(amax_acc, tl.abs(_silu_mul(x_row, offs, m, H)))
        scale = tl.maximum(tl.div_rn(tl.max(amax_acc, axis=0), fp8_max), min_scale)
        for start in range(0, H, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < H
            act = _silu_mul(x_row, offs, m, H)
            q = tl.clamp(tl.div_rn(act, scale), -fp8_max, fp8_max)
            tl.store(q_row + offs, q.to(q_ptr.dtype.element_ty), mask=m)
    tl.store(scale_ptr + row, scale)


def silu_mul_token_quant(
    x: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    num_experts: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SiLU-and-mul of `x` (`[rows, 2H]`, gate then up), quantized to FP8 per row.

    Returns the FP8 activation `[rows, H]` and float32 scales `[rows, 1]`. With
    `topk_ids` (`[rows]` once flattened) and `expert_map`, rows routed to a remote
    expert, or to an id outside `[0, num_experts)`, are skipped and their outputs are
    left untouched. `num_experts` defaults to `expert_map.numel()`. `out` optionally
    supplies the two output tensors.
    """
    assert x.dim() == 2 and x.stride(-1) == 1 and x.size(1) % 2 == 0
    rows, H = x.size(0), x.size(1) // 2
    _, fp8_max = get_fp8_min_max()
    if out is None:
        q = torch.empty((rows, H), dtype=current_platform.fp8_dtype(), device=x.device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    else:
        q, scale = out
        assert q.shape == (rows, H) and q.stride(-1) == 1
        assert q.dtype == current_platform.fp8_dtype()
        assert scale.shape == (rows, 1) and scale.dtype == torch.float32
        assert scale.is_contiguous()
    if rows == 0:
        return q, scale
    has_mask = False
    ids = emap = x
    if topk_ids is not None and expert_map is not None:
        has_mask = True
        ids, emap = topk_ids.reshape(-1), expert_map
        if num_experts is None:
            num_experts = expert_map.numel()
        assert num_experts <= expert_map.numel()
    _silu_mul_token_quant_kernel[(rows,)](
        x,
        q,
        scale,
        ids,
        emap,
        num_experts or 0,
        H,
        x.stride(0),
        q.stride(0),
        fp8_max,
        _FP8_MIN_SCALING_FACTOR,
        HAS_MASK=has_mask,
        BLOCK=min(triton.next_power_of_2(H), _MAX_BLOCK),
        num_warps=4 if H <= 1024 else 8,
    )
    return q, scale
