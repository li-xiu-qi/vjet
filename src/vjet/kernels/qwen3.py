"""Triton kernels and patching helpers for Qwen3 (RMSNorm, rotary, SwiGLU MLP)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

__all__ = [
    "rms_norm",
    "add_rms_norm",
    "rms_rotary",
    "rotary",
    "swiglu_mlp",
    "swiglu_packed",
    "pack_qwen_weights",
    "install",
    "install_rotary_helper",
]


@triton.jit
def _rms_kernel(X, W, Y, N: tl.constexpr, R: tl.constexpr, EPS: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, N)
    ix = rows[:, None] * N + cols[None, :]
    a = tl.load(X + ix).to(tl.float32)
    var = tl.sum(a * a, axis=1) / N
    z = (a * tl.rsqrt(var[:, None] + EPS)).to(tl.float16)
    w = tl.load(W + cols)
    tl.store(Y + ix, z * w[None, :])


@triton.jit
def _rotary_kernel(X, C, S, Y, N, H: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = i < N
    j = i // (H * 128) * 128 + i % 128
    a = tl.load(X + i, mask=mask, other=0.0)
    b = tl.load(X + (i ^ 64), mask=mask, other=0.0)
    b = tl.where(i % 128 < 64, -b, b)
    out = a * tl.load(C + j, mask=mask, other=0.0) + b * tl.load(S + j, mask=mask, other=0.0)
    tl.store(Y + i, out, mask=mask)


@triton.jit
def _swiglu_kernel(G, U, Y, N):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = i < N
    a = tl.load(G + i, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(U + i, mask=mask, other=0.0)
    h = libdevice.div_rn(a, 1.0 + libdevice.exp(-a)).to(tl.float16)
    tl.store(Y + i, h * b, mask=mask)


@triton.jit
def _add_rms_kernel(X, R, W, X_OUT, Y_OUT, N: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    ix = row * N + cols
    x = tl.load(X + ix)
    r = tl.load(R + ix)
    s = (x + r).to(tl.float16)
    tl.store(X_OUT + ix, s)
    a = s.to(tl.float32)
    var = tl.sum(a * a, axis=0) / N
    z = (a * tl.rsqrt(var + EPS)).to(tl.float16)
    w = tl.load(W + cols)
    tl.store(Y_OUT + ix, z * w)


@triton.jit
def _rms_rotary_128_kernel(
    X, stride_xr, stride_xh,
    W, C, S, Y,
    H: tl.constexpr, EPS: tl.constexpr,
):
    """Fused RMSNorm(128) + paired-half RoPE(128) in registers per (token, head)."""
    pid = tl.program_id(0)
    tok = pid // H
    head = pid % H
    half = tl.arange(0, 64)
    base = tok * stride_xr + head * stride_xh
    x0 = tl.load(X + base + half).to(tl.float32)
    x1 = tl.load(X + base + 64 + half).to(tl.float32)
    var = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / 128.0
    inv = tl.rsqrt(var + EPS)
    w0 = tl.load(W + half)
    w1 = tl.load(W + 64 + half)
    z0 = (x0 * inv).to(tl.float16) * w0
    z1 = (x1 * inv).to(tl.float16) * w1
    c_base = tok * 128
    c0 = tl.load(C + c_base + half)
    c1 = tl.load(C + c_base + 64 + half)
    s0 = tl.load(S + c_base + half)
    s1 = tl.load(S + c_base + 64 + half)
    y0 = z0 * c0 - z1 * s0
    y1 = z1 * c1 + z0 * s1
    y_base = pid * 128
    tl.store(Y + y_base + half, y0)
    tl.store(Y + y_base + 64 + half, y1)


@triton.jit
def _swiglu_packed_kernel(GU, Y, stride_gu, M, INTER: tl.constexpr, BLOCK: tl.constexpr):
    """Fused SiLU(gate) * up directly from concatenated (M, 2*INTER) tensor without split/copy."""
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    base = row * stride_gu
    g = tl.load(GU + base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + INTER + cols, mask=mask, other=0.0)
    h = libdevice.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.float16)
    tl.store(Y + row * INTER + cols, h * u, mask=mask)


def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``s = x + residual; y = rms_norm(s, weight, eps)`` returning ``(s, y)``."""
    n = x.shape[-1]
    s_out = torch.empty_like(x)
    y_out = torch.empty_like(x)
    rows = x.numel() // n
    if rows > 0:
        _add_rms_kernel[(rows,)](x, residual, weight, s_out, y_out, n, float(eps))
    return s_out, y_out


def rms_rotary(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused QK-RMSNorm + RoPE on ``x`` of shape ``(total, heads, 128)`` (strided OK)."""
    total, heads, _ = x.shape
    y = torch.empty((total, heads, 128), dtype=torch.float16, device=x.device)
    if total > 0:
        _rms_rotary_128_kernel[(total * heads,)](
            x, x.stride(0), x.stride(1),
            weight, cos, sin, y,
            heads, float(eps),
            enable_fp_fusion=False,
        )
    return y


def swiglu_packed(gu: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gu[:, :inter]) * gu[:, inter:]`` directly from a fused GateUp GEMM output."""
    m, two_inter = gu.shape
    inter = two_inter // 2
    y = torch.empty((m, inter), dtype=torch.float16, device=gu.device)
    if m > 0:
        block = 256
        grid = (m, math.ceil(inter / block))
        _swiglu_packed_kernel[grid](gu, y, gu.stride(0), m, inter, block)
    return y


def pack_qwen_weights(model: Any) -> bool:
    """Fuse Q/K/V and Gate/Up projection weights once per model (no extra VRAM after pack)."""
    if getattr(model, "_ee_weights_packed", False):
        return True
    if not hasattr(model, "layers"):
        return False
    for layer in model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        if (
            attn.q_proj.bias is not None
            or attn.k_proj.bias is not None
            or attn.v_proj.bias is not None
            or mlp.gate_proj.bias is not None
            or mlp.up_proj.bias is not None
        ):
            return False
    for layer in model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        q_w, k_w, v_w = attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data
        layer._ee_qkv_w = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
        layer._ee_qkv_splits = (q_w.shape[0], k_w.shape[0], v_w.shape[0])
        g_w, u_w = mlp.gate_proj.weight.data, mlp.up_proj.weight.data
        layer._ee_gu_w = torch.cat([g_w, u_w], dim=0).contiguous()
    model._ee_weights_packed = True
    return True


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply RMSNorm to fp16 contiguous input with last dim 128 or 1024."""
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.float16
        or not x.is_contiguous()
        or x.ndim < 1
        or x.shape[-1] not in (128, 1024)
    ):
        raise ValueError("x must be a contiguous fp16 tensor with last dimension 128 or 1024")
    n = x.shape[-1]
    r = 8 if n == 128 else 1
    if x.numel() % (n * r) != 0:
        raise ValueError(f"x.numel() must be divisible by {n * r}")
    if not isinstance(weight, torch.Tensor) or not weight.is_contiguous() or weight.numel() != n:
        raise ValueError("weight must be a contiguous tensor with n elements")

    y = torch.empty_like(x)
    _rms_kernel[(x.numel() // (n * r),)](x, weight, y, n, r, float(eps))
    return y


def rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply paired-half rotary rotation on x of shape (total, heads, 128)."""
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.float16
        or not x.is_contiguous()
        or x.ndim != 3
        or x.shape[-1] != 128
    ):
        raise ValueError("x must be a contiguous fp16 tensor of shape (total, heads, 128)")
    if x.shape[1] < 1:
        raise ValueError("x must have at least one head")

    total, heads, _ = x.shape
    for name, t in (("cos", cos), ("sin", sin)):
        if (
            not isinstance(t, torch.Tensor)
            or t.ndim < 1
            or t.shape[-1] != 128
            or t.numel() != total * 128
        ):
            raise ValueError(f"{name} must be broadcastable to ({total}, 128)")

    c = cos.reshape(total, 128).contiguous()
    s = sin.reshape(total, 128).contiguous()
    y = torch.empty_like(x)
    if x.numel() > 0:
        _rotary_kernel[(math.ceil(x.numel() / 1024),)](
            x, c, s, y, x.numel(), heads, enable_fp_fusion=False
        )
    return y


def swiglu_mlp(x: torch.Tensor, mlp: Any) -> torch.Tensor:
    """Compute down_proj(silu(gate_proj(x)) * up_proj(x)) with a fused SiLU-mul kernel."""
    g = mlp.gate_proj(x)
    u = mlp.up_proj(x)
    if (
        not g.is_contiguous()
        or not u.is_contiguous()
        or g.dtype != torch.float16
        or u.dtype != torch.float16
        or g.shape != u.shape
    ):
        raise ValueError("gate_proj and up_proj outputs must be contiguous fp16 tensors of equal shape")

    y = torch.empty_like(g)
    if g.numel() > 0:
        _swiglu_kernel[(math.ceil(g.numel() / 1024),)](g, u, y, g.numel())
    return mlp.down_proj(y)


def _layer_norms(model: Any) -> list[Any]:
    norms: list[Any] = []
    for layer in model.layers:
        norms.extend(
            (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.self_attn.q_norm,
                layer.self_attn.k_norm,
            )
        )
    return norms


def _norm_forward(ln: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    eps = getattr(ln, "variance_epsilon", getattr(ln, "eps", 1e-6))
    return lambda x: rms_norm(x, ln.weight, eps)


def install(
    model: Any,
    *,
    norm: bool = True,
    rot: bool = False,
    swiglu: bool = False,
) -> Callable[[], None]:
    """Patch layernorm and/or MLP forwards on a Qwen3Model; return a restore callable."""
    if not hasattr(model, "layers"):
        raise ValueError("model must have a 'layers' attribute")

    norm_layers = _layer_norms(model) if norm else []
    mlp_layers = [layer.mlp for layer in model.layers] if swiglu else []

    saved_norm_forwards = [ln.forward for ln in norm_layers]
    saved_mlp_forwards = [mlp.forward for mlp in mlp_layers]

    for ln in norm_layers:
        ln.forward = _norm_forward(ln)
    for mlp in mlp_layers:
        mlp.forward = lambda x, mlp=mlp: swiglu_mlp(x, mlp)

    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        for ln, orig in zip(norm_layers, saved_norm_forwards):
            ln.forward = orig
        for mlp, orig in zip(mlp_layers, saved_mlp_forwards):
            mlp.forward = orig

    return restore


def install_rotary_helper(
    namespace: dict[str, Any], model: Any | None = None
) -> Callable[[], None]:
    """Override namespace['rot'] with rotary and swap layernorm forwards when discoverable."""
    if not isinstance(namespace, dict):
        raise ValueError("namespace must be a dict")

    had_rot = "rot" in namespace
    orig_rot = namespace.get("rot")
    namespace["rot"] = rotary

    target_model = model
    if target_model is None:
        for candidate in namespace.values():
            layers = getattr(candidate, "layers", None)
            if layers is not None and not isinstance(candidate, type):
                target_model = candidate
                break
    if target_model is None:
        candidate_layers = namespace.get("layers")
        if isinstance(candidate_layers, (list, tuple)) and candidate_layers and hasattr(
            candidate_layers[0], "input_layernorm"
        ):
            target_model = namespace

    restore_norms: Callable[[], None]
    if target_model is not None and hasattr(target_model, "layers"):
        norm_layers = _layer_norms(target_model)
        originals = [ln.forward for ln in norm_layers]
        for ln in norm_layers:
            ln.forward = _norm_forward(ln)

        def restore_norms() -> None:
            for ln, orig in zip(norm_layers, originals):
                ln.forward = orig

    else:

        def restore_norms() -> None:
            return None

    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        restore_norms()
        if had_rot:
            namespace["rot"] = orig_rot
        else:
            namespace.pop("rot", None)

    return restore
