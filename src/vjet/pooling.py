"""Pooling and normalization utilities for embedding models."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_padded_inputs(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    allow_none_mask: bool,
) -> None:
    """Validate batch-first hidden states and an optional 2D attention mask."""
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3:
        raise ValueError("hidden must be a 3D tensor of shape (batch, seq_len, hidden_size)")
    if attention_mask is None:
        if not allow_none_mask:
            raise ValueError("attention_mask must be provided and not None")
        return
    if not isinstance(attention_mask, torch.Tensor):
        raise ValueError("attention_mask must be a torch.Tensor")
    if attention_mask.shape != hidden.shape[:2]:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} must match "
            f"hidden.shape[:2] {tuple(hidden.shape[:2])}"
        )


def cls_pool(hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Pool the first non-pad token per sequence (index 0 when mask is absent or zero)."""
    _validate_padded_inputs(hidden, attention_mask, allow_none_mask=True)
    batch_size = hidden.size(0)
    batch_indices = torch.arange(batch_size, device=hidden.device)
    if attention_mask is None:
        seq_indices = torch.zeros(batch_size, dtype=torch.long, device=hidden.device)
    else:
        mask = attention_mask.to(dtype=torch.int64) if attention_mask.dtype == torch.bool else attention_mask
        seq_indices = mask.argmax(dim=1).to(device=hidden.device, dtype=torch.long)
    return hidden[batch_indices, seq_indices]


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool the last non-pad token per sequence given by mask token counts."""
    _validate_padded_inputs(hidden, attention_mask, allow_none_mask=False)
    mask_bool = (attention_mask.to(device=hidden.device) != 0)
    lengths = mask_bool.to(dtype=torch.long).sum(dim=1)
    if bool((lengths < 1).any()):
        raise ValueError("last_token_pool requires at least one non-pad token per sequence")
    positions = torch.arange(hidden.size(1), device=hidden.device, dtype=torch.long).unsqueeze(0)
    last_indices = (positions * mask_bool.to(dtype=torch.long)).max(dim=1).values
    batch_indices = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[batch_indices, last_indices]


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute masked mean in float32 and cast the result back to hidden.dtype."""
    _validate_padded_inputs(hidden, attention_mask, allow_none_mask=False)
    mask = attention_mask.to(device=hidden.device, dtype=torch.float32).unsqueeze(-1)
    mask_sum = mask.sum(dim=1)
    if bool((mask_sum < 1).any()):
        raise ValueError("mean_pool requires at least one non-pad token per sequence")
    summed = (hidden.to(dtype=torch.float32) * mask).sum(dim=1)
    return (summed / mask_sum).to(dtype=hidden.dtype)


def packed_cls_pool(hidden_2d: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Pool packed sequences by indexing their start offsets ``cu_seqlens[:-1]``."""
    if not isinstance(hidden_2d, torch.Tensor) or hidden_2d.dim() != 2:
        raise ValueError("hidden_2d must be a 2D tensor of shape (total_tokens, hidden_size)")
    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.dim() != 1:
        raise ValueError("cu_seqlens must be a 1D tensor of cumulative sequence lengths")
    indices = cu_seqlens[:-1].to(device=hidden_2d.device, dtype=torch.long)
    return hidden_2d[indices]


def packed_last_token_pool(hidden_2d: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Pool packed sequences by indexing ``cu_seqlens[1:] - 1``."""
    if not isinstance(hidden_2d, torch.Tensor) or hidden_2d.dim() != 2:
        raise ValueError("hidden_2d must be a 2D tensor of shape (total_tokens, hidden_size)")
    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.dim() != 1:
        raise ValueError("cu_seqlens must be a 1D tensor of cumulative sequence lengths")
    indices = cu_seqlens[1:].to(device=hidden_2d.device, dtype=torch.long) - 1
    return hidden_2d[indices]


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Return float32 L2-normalized tensor along the last dimension."""
    return F.normalize(x.float(), p=2, dim=-1)
