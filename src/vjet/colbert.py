"""ColBERT late-interaction multi-vector encoding and MaxSim scoring utilities."""

from __future__ import annotations

import torch


def load_colbert_head(
    weights_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> torch.nn.Linear:
    """Load a bias-free linear ColBERT projection head from a checkpoint."""
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "weight" not in checkpoint:
        raise ValueError("checkpoint must be a dict containing key 'weight'")
    weight = checkpoint["weight"]
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        raise ValueError("checkpoint['weight'] must be a 2D tensor")

    out_dim, in_dim = weight.shape
    proj = torch.nn.Linear(in_dim, out_dim, bias=False)
    with torch.no_grad():
        proj.weight.copy_(weight.to(device=proj.weight.device, dtype=proj.weight.dtype))
    return proj.to(device=device, dtype=dtype).eval()


def encode_colbert_tokens(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    proj: torch.nn.Module,
    *,
    normalize: bool = True,
    output_dimension: int | None = None,
) -> list[torch.Tensor]:
    """Project non-padding tokens per row and optionally truncate and L2-normalize."""
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.dim() != 3:
        raise ValueError("hidden_states must be a 3D tensor of shape (B, L, H)")
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.dim() != 2
        or attention_mask.shape != hidden_states.shape[:2]
    ):
        raise ValueError("attention_mask must be a 2D tensor with shape (B, L)")

    proj_dtype = proj.weight.dtype
    proj_input = (
        hidden_states if hidden_states.dtype == proj_dtype else hidden_states.to(dtype=proj_dtype)
    )
    with torch.no_grad():
        projected = proj(proj_input).to(dtype=torch.float32)

    out_dim = projected.size(-1)
    if output_dimension is not None and (
        not isinstance(output_dimension, int)
        or isinstance(output_dimension, bool)
        or not 1 <= output_dimension <= out_dim
    ):
        raise ValueError(f"output_dimension must satisfy 1 <= output_dimension <= {out_dim}")

    mask_bool = attention_mask.to(device=projected.device) != 0
    result: list[torch.Tensor] = []
    for row in range(hidden_states.size(0)):
        tokens = projected[row][mask_bool[row]]
        if output_dimension is not None:
            tokens = tokens[:, :output_dimension]
        if normalize:
            tokens = torch.nn.functional.normalize(tokens, p=2, dim=-1)
        result.append(tokens)
    return result


def maxsim_score(query_vecs: torch.Tensor, doc_vecs: torch.Tensor) -> float:
    """Compute ColBERT MaxSim between one query and one document multi-vector."""
    if not isinstance(query_vecs, torch.Tensor) or query_vecs.dim() != 2:
        raise ValueError("query_vecs must be a 2D tensor")
    if not isinstance(doc_vecs, torch.Tensor) or doc_vecs.dim() != 2:
        raise ValueError("doc_vecs must be a 2D tensor")
    if query_vecs.size(0) == 0 or doc_vecs.size(0) == 0:
        raise ValueError("query_vecs and doc_vecs must both have at least one token")
    if query_vecs.size(1) != doc_vecs.size(1):
        raise ValueError("query_vecs and doc_vecs must have the same inner dimension")

    sim = query_vecs.to(dtype=torch.float32) @ doc_vecs.to(dtype=torch.float32).T
    return float(sim.max(dim=1).values.sum(dim=0).item())


def maxsim_scores(
    query_vecs_list: list[torch.Tensor],
    doc_vecs_list: list[torch.Tensor],
) -> list[list[float]]:
    """Compute the rectangular MaxSim score matrix for query and document lists."""
    return [
        [maxsim_score(query_vecs, doc_vecs) for doc_vecs in doc_vecs_list]
        for query_vecs in query_vecs_list
    ]
