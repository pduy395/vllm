# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SiluAndMul fused with FP8 dynamic per-token quantization.

Replaces ``torch.ops._C.silu_and_mul`` followed by
``dynamic_per_token_scaled_fp8_quant`` for consumers that take a per-token FP8
activation (e.g. online FP8 linears on CUTLASS). The unfused pair writes the
16-bit activation and reads it back; this kernel reads gate/up once for the
row amax and once more (from L2) for the quantized store.

The arithmetic matches the unfused CUDA kernels value for value:
- act_and_mul (csrc/activation_kernels.cu): s = bf16(g / (1 + expf(-g))),
  r = bf16(f32(s) * f32(u)), IEEE division, accurate expf.
- dynamic_per_token_scaled_fp8_quant (csrc/quantization/w8a8/fp8/common.cu):
  amax over the 16-bit r, scale = max(amax / FP8_MAX, 1 / (FP8_MAX * 512)),
  q = cvt_rn_satfinite(clamp(r / scale)), both divisions IEEE.
"""

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8DynamicTokenSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

_FP8_MIN, _FP8_MAX = get_fp8_min_max()


@triton.jit
def _silu_and_mul(x_row_ptr, cols, mask, d, OUT_DTYPE: tl.constexpr):
    """SiluAndMul of one column block, rounded like the 16-bit CUDA kernel."""
    gate = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_row_ptr + d + cols, mask=mask, other=0.0).to(tl.float32)
    act = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(OUT_DTYPE)
    return (act.to(tl.float32) * up).to(OUT_DTYPE).to(tl.float32)


@triton.jit
def _silu_and_mul_per_token_fp8_quant_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    d,
    x_row_stride,
    out_row_stride,
    OUT_DTYPE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row_ptr = x_ptr + row * x_row_stride
    out_row_ptr = out_ptr + row * out_row_stride

    # Pass 1: row amax of the 16-bit activation.
    amax = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, d, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < d
        act = _silu_and_mul(x_row_ptr, cols, mask, d, OUT_DTYPE)
        amax = tl.maximum(amax, tl.abs(act))
    scale = tl.maximum(tl.div_rn(tl.max(amax, axis=0), FP8_MAX), MIN_SCALE)
    tl.store(scale_ptr + row, scale)

    # Pass 2: recompute (the row was just read, so this mostly hits L2) and
    # store the quantized values.
    for start in range(0, d, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < d
        act = _silu_and_mul(x_row_ptr, cols, mask, d, OUT_DTYPE)
        q = tl.clamp(tl.div_rn(act, scale), FP8_MIN, FP8_MAX)
        tl.store(out_row_ptr + cols, q.to(out_ptr.dtype.element_ty), mask=mask)


def silu_and_mul_per_token_fp8_quant(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SiluAndMul of ``x`` (gate | up on the last dim), quantized to FP8 per token.

    Returns ``(q, scale)``: ``q`` has shape ``x.shape[:-1] + (d,)`` and the FP8
    dtype; ``scale`` is float32 with shape ``(num_tokens, 1)``.
    """
    assert x.dtype in (torch.bfloat16, torch.float16)
    assert x.shape[-1] % 2 == 0 and x.stride(-1) == 1
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    x_2d = x.reshape(-1, x.shape[-1])
    num_tokens = x_2d.shape[0]
    out = torch.empty(
        (num_tokens, d), dtype=current_platform.fp8_dtype(), device=x.device
    )
    scale = torch.empty((num_tokens, 1), dtype=torch.float32, device=x.device)
    if num_tokens > 0:
        _silu_and_mul_per_token_fp8_quant_kernel[(num_tokens,)](
            x_2d,
            out,
            scale,
            d,
            x_2d.stride(0),
            out.stride(0),
            OUT_DTYPE=tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16,
            FP8_MIN=_FP8_MIN,
            FP8_MAX=_FP8_MAX,
            MIN_SCALE=1.0 / (_FP8_MAX * 512.0),
            BLOCK_SIZE=2048,
            num_warps=8,
        )
    return out.view(out_shape), scale


def silu_and_mul_fp8_dynamic_token(
    x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    """SiluAndMul + FP8 dynamic per-token quantization (fused producer)."""
    q, scale = silu_and_mul_per_token_fp8_quant(x)
    return QuantizedActivation(
        data=q,
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=q.shape,
        quant_key=kFp8DynamicTokenSym,
    )
