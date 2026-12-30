"""Packed variable-length attention forward passes registered as Layer 2 adapters."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from vjet.backends import (
    PackedAdapter,
    call_adapter_forward,
    get_packed_adapter,
    register_packed_adapter,
)

__all__ = [
    "budget_packs",
    "forward_packed_ids",
]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_1d(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to packed (total, heads, head_dim) tensors."""
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (_rotate_half(q) * sin_u), (k * cos_u) + (_rotate_half(k) * sin_u)


def budget_packs(
    id_lists: Sequence[Sequence[int]], max_tokens: int, max_rows: int
) -> list[list[list[int]]]:
    """Group token id lists into batches bounded by token and row budgets."""
    packs: list[list[list[int]]] = []
    current: list[list[int]] = []
    cur_tokens = 0
    for ids in id_lists:
        n = max(1, len(ids))
        if current and (cur_tokens + n > max_tokens or len(current) >= max_rows):
            packs.append(current)
            current = []
            cur_tokens = 0
        current.append(list(ids))
        cur_tokens += n
    if current:
        packs.append(current)
    return packs


def _sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: list[int],
    causal: bool,
) -> torch.Tensor:
    """Per-sequence SDPA fallback used only if varlen_attn rejects arguments."""
    num_heads, num_kv_heads = q.size(1), k.size(1)
    out = []
    start = 0
    for length in lengths:
        end = start + length
        qs = q[start:end].transpose(0, 1)
        ks = k[start:end].transpose(0, 1)
        vs = v[start:end].transpose(0, 1)
        if num_heads != num_kv_heads:
            repeats = num_heads // num_kv_heads
            ks = ks.repeat_interleave(repeats, dim=0)
            vs = vs.repeat_interleave(repeats, dim=0)
        attn = F.scaled_dot_product_attention(qs, ks, vs, is_causal=causal)
        out.append(attn.transpose(0, 1))
        start = end
    return torch.cat(out, dim=0)


def _forward_one_pack_qwen_causal(
    model: Any,
    tokenizer: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    use_fused_rotary: bool = False,
    has_qk_norm: bool = True,
    pool_only: bool = False,
) -> torch.Tensor:
    """Unified causal packed varlen forward for Qwen3 (with qk_norm) and Qwen2 (without)."""
    device = next(model.parameters()).device
    lengths = [len(ids) for ids in id_lists]
    max_seqlen = max(lengths)
    cu_cpu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    cu_seqlens = cu_cpu.to(device)
    total = int(cu_cpu[-1].item())
    input_ids = torch.tensor([t for ids in id_lists for t in ids], device=device, dtype=torch.long)
    position_ids = torch.arange(total, device=device, dtype=torch.long) - torch.repeat_interleave(
        cu_seqlens[:-1].to(dtype=torch.long),
        torch.tensor(lengths, device=device, dtype=torch.long),
    )

    num_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = getattr(model.config, "head_dim", int(model.config.hidden_size) // num_heads)

    x = model.embed_tokens(input_ids)
    dtype = x.dtype
    cos, sin = model.rotary_emb(x, position_ids=position_ids.unsqueeze(0))
    cos = cos.reshape(total, -1).to(dtype=dtype).contiguous()
    sin = sin.reshape(total, -1).to(dtype=dtype).contiguous()
    if cos.shape[-1] == head_dim // 2:
        cos = torch.cat((cos, cos), dim=-1).contiguous()
        sin = torch.cat((sin, sin), dim=-1).contiguous()

    last_layer_idx = len(model.layers) - 1
    for idx, layer in enumerate(model.layers):
        res = x
        h = layer.input_layernorm(res)
        attn = layer.self_attn
        q = attn.q_proj(h).view(total, num_heads, head_dim)
        k = attn.k_proj(h).view(total, num_kv_heads, head_dim)
        if has_qk_norm and hasattr(attn, "q_norm"):
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        v = attn.v_proj(h).view(total, num_kv_heads, head_dim)
        if use_fused_rotary and dtype == torch.float16 and head_dim == 128:
            from vjet.kernels.qwen3 import rotary as fused_rotary

            q_rot = fused_rotary(q.contiguous(), cos, sin)
            k_rot = fused_rotary(k.contiguous(), cos, sin)
        else:
            q_rot, k_rot = _apply_rotary_1d(q, k, cos, sin)
        attn_out = varlen_attn(
            q_rot,
            k_rot,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            window_size=(-1, 0),
            enable_gqa=(num_heads != num_kv_heads),
        )
        x = res + attn.o_proj(attn_out.reshape(total, num_heads * head_dim))
        if pool_only and idx == last_layer_idx:
            # 最后一层只需对每条样本的末 token 计算 MLP 与最终归一化，数学完全等价
            x = x[cu_seqlens[1:].to(dtype=torch.long) - 1]
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    if pool_only and last_layer_idx < 0:
        x = x[cu_seqlens[1:].to(dtype=torch.long) - 1]
    out = model.norm(x)
    return out.to(dtype=dtype) if out.dtype != dtype else out


def _forward_one_pack_qwen3(
    model: Any,
    tokenizer: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    use_fused_rotary: bool = True,
    max_tokens: int | None = None,
    pool_only: bool = False,
) -> torch.Tensor:
    return _forward_one_pack_qwen_causal(
        model,
        tokenizer,
        id_lists,
        use_fused_rotary=use_fused_rotary,
        has_qk_norm=True,
        pool_only=pool_only,
    )


def _forward_one_pack_qwen2(
    model: Any,
    tokenizer: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    use_fused_rotary: bool = False,
    max_tokens: int | None = None,
    pool_only: bool = False,
) -> torch.Tensor:
    return _forward_one_pack_qwen_causal(
        model,
        tokenizer,
        id_lists,
        use_fused_rotary=use_fused_rotary,
        has_qk_norm=False,
        pool_only=pool_only,
    )


def _install_qwen3_kernels(
    model: Any, *, use_fused_norm: bool = True, use_fused_swiglu: bool = True
) -> Any:
    if not (use_fused_norm or use_fused_swiglu):
        return None
    from vjet.kernels.qwen3 import install

    return install(model, norm=use_fused_norm, swiglu=use_fused_swiglu)


def _forward_one_pack_xlmr(
    model: Any,
    tokenizer: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    use_fused_rotary: bool = False,
    max_tokens: int | None = None,
    pool_only: bool = False,
) -> torch.Tensor:
    device = next(model.parameters()).device
    lengths = [len(ids) for ids in id_lists]
    max_seqlen = max(lengths)
    cu_cpu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    cu_seqlens = cu_cpu.to(device)
    total = int(cu_cpu[-1].item())
    starts = torch.tensor(cu_cpu[:-1].tolist(), dtype=torch.long).repeat_interleave(
        torch.tensor(lengths, dtype=torch.long)
    )
    pos_offset = int((tokenizer.pad_token_id if tokenizer is not None else 0) or 0) + 1
    position_ids = torch.arange(total, dtype=torch.long) - starts + pos_offset

    input_ids = torch.tensor([t for ids in id_lists for t in ids], device=device, dtype=torch.long)
    position_ids = position_ids.to(device).view(1, -1)
    token_type_ids = torch.zeros_like(input_ids).view(1, -1)

    num_heads = int(model.config.num_attention_heads)
    hidden_size = int(model.config.hidden_size)
    head_dim = hidden_size // num_heads

    x = model.embeddings(
        input_ids=input_ids.view(1, -1),
        position_ids=position_ids,
        token_type_ids=token_type_ids,
    )[0].view(total, hidden_size)
    last_layer_idx = len(model.encoder.layer) - 1
    for idx, layer in enumerate(model.encoder.layer):
        a = layer.attention.self
        q, k, v = [proj(x).view(total, num_heads, head_dim) for proj in (a.query, a.key, a.value)]
        z = varlen_attn(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
        x = layer.attention.output(z.reshape(total, hidden_size), x)
        if pool_only and idx == last_layer_idx:
            # XLM-R CLS 池化最后一层只需对每条样本的首 token 计算 FFN
            x = x[cu_seqlens[:-1].to(dtype=torch.long)]
        x = layer.output(layer.intermediate(x), x)
    if pool_only and last_layer_idx < 0:
        x = x[cu_seqlens[:-1].to(dtype=torch.long)]
    return x


# Register built-in Layer 2 packed adapters
register_packed_adapter(
    "qwen3",
    PackedAdapter(
        name="qwen3",
        pooling_position="last",
        forward_pack=_forward_one_pack_qwen3,
        model_types=("qwen3",),
        install_kernels=_install_qwen3_kernels,
        supports_fused_rotary=True,
    ),
)
register_packed_adapter(
    "qwen2",
    PackedAdapter(
        name="qwen2",
        pooling_position="last",
        forward_pack=_forward_one_pack_qwen2,
        model_types=("qwen2",),
        install_kernels=None,
        supports_fused_rotary=False,
    ),
)
register_packed_adapter(
    "xlmr",
    PackedAdapter(
        name="xlmr",
        pooling_position="first",
        forward_pack=_forward_one_pack_xlmr,
        model_types=("xlm-roberta",),
        pooling="cls",
        supports_remote_code=False,
        install_kernels=None,
        supports_fused_rotary=False,
    ),
)


def forward_packed_ids(
    model: Any,
    tokenizer: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    model_kind: str,
    max_tokens: int = 8192,
    use_fused_norm: bool = True,
    use_fused_rotary: bool = True,
    use_fused_swiglu: bool = True,
    install_kernels: bool = True,
) -> torch.Tensor:
    """Run packed forward over pre-tokenized sequences via the Layer 2 adapter registry."""
    if not id_lists:
        return torch.zeros((0, int(model.config.hidden_size)), device=next(model.parameters()).device)
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    for ids in id_lists:
        if len(ids) == 0 or len(ids) > max_tokens:
            raise ValueError("each sequence length must satisfy 1 <= len(ids) <= max_tokens")

    adapter = get_packed_adapter(model_kind)
    restore_norms = None
    if install_kernels and adapter.install_kernels is not None:
        restore_norms = adapter.install_kernels(
            model, use_fused_norm=use_fused_norm, use_fused_swiglu=use_fused_swiglu
        )

    outputs: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            for pack in budget_packs(id_lists, max_tokens, 10**9):
                outputs.append(
                    call_adapter_forward(
                        adapter,
                        model,
                        tokenizer,
                        pack,
                        max_tokens=max(max_tokens, max(len(x) for x in pack)),
                    )
                )
    finally:
        if restore_norms is not None:
            restore_norms()
    return torch.cat(outputs, dim=0)
