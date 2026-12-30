"""Cross-encoder reranking for Hugging Face sequence classification models."""

import json
import math
import os
import threading
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from vjet.interfaces import Capabilities


class CrossEncoderReranker:
    """Score and rank documents against a query with a cross-encoder."""

    def __init__(
        self,
        model: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
        max_length: int = 512,
        local_files_only: bool = True,
        trust_remote_code: bool | None = None,
    ) -> None:
        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty string")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False")
        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length < 8
        ):
            raise ValueError("max_length must be an integer >= 8")

        if dtype is None:
            resolved_dtype = torch.float16 if device.startswith("cuda") else torch.float32
        elif isinstance(dtype, str):
            allowed = ("float16", "bfloat16", "float32")
            if dtype not in allowed:
                raise ValueError(
                    f"dtype must be one of {allowed} when given as a string, got {dtype!r}"
                )
            resolved_dtype = getattr(torch, dtype)
        elif isinstance(dtype, torch.dtype):
            resolved_dtype = dtype
        else:
            raise ValueError(f"Unsupported dtype: {dtype!r}")
        if trust_remote_code is None:
            cfg_path = os.path.join(model, "config.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path, encoding="utf-8") as f:
                    trust_remote_code = bool(json.load(f).get("auto_map"))
            else:
                trust_remote_code = False

        self.device = device
        self.max_length = max_length
        self._lock = threading.RLock()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model, local_files_only=local_files_only, trust_remote_code=trust_remote_code
            )
        except OSError as exc:
            if local_files_only and not os.path.isdir(model):
                raise OSError(
                    f"{exc} (vjet defaults to local_files_only=True; pass local_files_only=False "
                    f"to download {model!r} from Hugging Face Hub, or pass a local model directory)"
                ) from exc
            raise
        archs: list[str] = []
        cfg_path = os.path.join(model, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg_data = json.load(f)
            archs = [str(a) for a in (cfg_data.get("architectures") or [])]
        elif not local_files_only:
            try:
                cfg = AutoConfig.from_pretrained(
                    model, local_files_only=False, trust_remote_code=trust_remote_code
                )
            except OSError:
                archs = []
            else:
                archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        is_causal_reranker = any("ForCausalLM" in a for a in archs) and not any(
            "ForSequenceClassification" in a for a in archs
        )
        self.rerank_head = "causal_yes_no" if is_causal_reranker else "sequence_classification"
        if is_causal_reranker:
            self.model = AutoModelForCausalLM.from_pretrained(
                model,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
                dtype=resolved_dtype,
            ).to(device).eval()
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
            self.tokenizer.truncation_side = "left"
            self._yes_id = self.tokenizer.convert_tokens_to_ids("yes")
            self._no_id = self.tokenizer.convert_tokens_to_ids("no")
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
                dtype=resolved_dtype,
            ).to(device).eval()
            self.tokenizer.padding_side = "right"
            self._yes_id = None
            self._no_id = None

    def _build_causal_prompts(self, query: str, batch_docs: list[str], instruction: str) -> list[str]:
        # Qwen3-Reranker 专用 chat_template 从 system 取 instruction，并单独读取 query / document 角色
        messages_prompts: list[str] = []
        for doc in batch_docs:
            messages = [
                {"role": "system", "content": instruction},
                {"role": "query", "content": query},
                {"role": "document", "content": doc},
            ]
            messages_prompts.append(
                self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        return messages_prompts

    @torch.inference_mode()
    def score(
        self,
        query: str,
        documents: Sequence[str],
        *,
        batch_size: int = 16,
        sort_by_length: bool = True,
        instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
    ) -> list[float]:
        """Return scores per document in input order.

        Sequence-classification rerankers return raw logits; causal Yes/No rerankers
        return P(yes) probabilities in ``[0, 1]`` computed with the model chat template.
        """
        self._validate_inputs(query, documents, batch_size)
        if not documents:
            return []

        n = len(documents)
        if sort_by_length and n > batch_size:
            order = sorted(range(n), key=lambda i: len(documents[i]))
        else:
            order = list(range(n))
        scores: list[float] = [0.0] * n
        with self._lock:
            for start in range(0, n, batch_size):
                batch_idx = order[start : start + batch_size]
                batch_docs = [documents[i] for i in batch_idx]
                if self.rerank_head == "causal_yes_no":
                    prompts = self._build_causal_prompts(query, batch_docs, instruction)
                    inputs: dict[str, Any] = self.tokenizer(
                        prompts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        add_special_tokens=False,
                        return_tensors="pt",
                    )
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    last_logits = self.model(**inputs).logits[:, -1, :].float()
                    pair = torch.stack(
                        [last_logits[:, self._no_id], last_logits[:, self._yes_id]], dim=-1
                    )
                    batch_scores = F.softmax(pair, dim=-1)[:, 1].cpu().tolist()
                else:
                    inputs = self.tokenizer(
                        [query] * len(batch_docs),
                        batch_docs,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    logits = self.model(**inputs).logits.detach().to(dtype=torch.float32)
                    if logits.ndim >= 2 and logits.size(-1) != 1:
                        raise ValueError(
                            "CrossEncoderReranker requires a scalar regression head "
                            f"(num_labels=1), got logits shape {tuple(logits.shape)}"
                        )
                    batch_scores = logits.reshape(-1).cpu().tolist()
                if len(batch_scores) != len(batch_docs):
                    raise RuntimeError(
                        f"Expected {len(batch_docs)} scores, got {len(batch_scores)}"
                    )
                for orig_idx, value in zip(batch_idx, batch_scores):
                    if not math.isfinite(value):
                        raise RuntimeError(f"Non-finite reranker logit: {value}")
                    scores[orig_idx] = float(value)
        return scores

    @torch.inference_mode()
    def rank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        batch_size: int = 16,
        instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
    ) -> list[dict]:
        """Return documents sorted by descending score, breaking ties by index."""
        if top_k is not None and (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 0
        ):
            raise ValueError("top_k must be None or a non-negative integer")

        scores = self.score(query, documents, batch_size=batch_size, instruction=instruction)
        ranked = [
            {"index": index, "score": score_value}
            for index, score_value in enumerate(scores)
        ]
        ranked.sort(key=lambda item: (-item["score"], item["index"]))
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked

    @staticmethod
    def _validate_inputs(
        query: str, documents: Sequence[str], batch_size: int
    ) -> None:
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")
        if not isinstance(documents, (list, tuple)):
            raise ValueError("documents must be a list or tuple of strings")
        if not all(isinstance(doc, str) for doc in documents):
            raise ValueError("documents must contain only strings")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

    @property
    def capabilities(self) -> Capabilities:
        """Return declared runtime capabilities for this reranker."""
        return Capabilities(
            rerank=True,
            instruction=(self.rerank_head == "causal_yes_no"),
        )

    def __enter__(self) -> "CrossEncoderReranker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release model reference and clear cached accelerator memory."""
        self.model = None
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
