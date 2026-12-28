---
name: onnx-export-and-quant-verify
description: Export models to ONNX with VJet export_onnx_model, handle large external data files and INT8 quantization, and verify layout, permissions and numerical parity in a pure ONNX environment. Use when exporting models to ONNX, debugging missing external data or tokenizer files, or validating quantized ONNX accuracy and speed.
---

# ONNX Export and Quantization Verification

## What export_onnx_model produces

Signature (`src/vjet/onnx_backend.py`):

```python
export_onnx_model(model_dir, output_dir, *, task="feature-extraction", opset=17, quantize_int8=False, local_files_only=True)
```

- `model_dir` can be a local model directory or a Hub repo id (non-directory ids resolve via `huggingface_hub.snapshot_download`). Prefer an existing local directory on offline machines.
- Weights >= 2 GB are consolidated into a single `model.onnx.data` external data file next to a small `model.onnx`; smaller models write a self-contained `model.onnx`. Export consolidates data into a clean subdirectory first so scattered per-tensor fragment files are not left behind.
- `quantize_int8=True` additionally writes a self-contained `model_int8.onnx`.
- Supporting files (`config.json`, `tokenizer.json` and related tokenizer files, `1_Pooling` if present) are copied from the resolved source directory.

## Clean environment separation

Never mix export and pure inference into one environment or one copy-paste block:

1. Export environment: install `pip install -e ".[export]"` (includes torch, transformers, onnx, onnxruntime). Run `export_onnx_model` there.
2. Inference environment: install `pip install -e ".[onnx,http]"` (no torch needed). Run `OnnxEmbeddingEngine`, `OnnxReranker`, `vjet serve` and `vjet encode` here.
3. Verify `python -c "import importlib.util; assert importlib.util.find_spec('torch') is None"` in the pure ONNX environment so you prove there is no hidden PyTorch dependency.

## Verification checklist

After every export or export-code change:

1. **Directory layout:**
   - List files in `output_dir`. Confirm there are no leftover per-tensor weight fragment files from intermediate export steps.
   - If external data was used (small `model.onnx` + large `model.onnx.data`), confirm `model.onnx.data` exists and is readable by non-owner users (permissions should not be `0600` when exported as root).
   - Confirm `tokenizer.json` and `config.json` exist (missing tokenizer files are the most common silent Hub-id export failure).
2. **Model loading:**
   - `OnnxEmbeddingEngine` and `OnnxReranker` take a **local directory** containing `model.onnx` (or `model_int8.onnx`) and `tokenizer.json`, never a bare Hub repo id.
   - Default candidate order prefers `model_int8.onnx` when present. If you want FP32 after exporting INT8 into the same folder, pass `onnx_path="/path/to/export/model.onnx"` explicitly.
3. **Numerical parity vs PyTorch (run inside `.[export]` env):**
   - Dense embedding: compare `EmbeddingEngine(...)` vs `OnnxEmbeddingEngine(out_dir, device="cpu")` on a fixed batch of short, medium and long texts. Check per-sample cosine with `numerical-parity-check` (expect >= 0.999 for FP32, >= 0.99 for INT8, and report the measured minimum).
   - Reranker: compare `CrossEncoderReranker.rank` vs `OnnxReranker.rank` top-k overlap and score Pearson correlation (logits are unbounded real numbers, do not assert raw absolute score equality for INT8).
4. **Pure ONNX CLI and server smoke test (inside `.[onnx]` env, CPU):**
   ```bash
   vjet encode --model /path/to/bge-m3-onnx --text "hello" --device cpu --local-files-only --backend onnx
   ```
   Confirm stdout JSON has `"backend": "onnx"` and `data` vector dimension matches the model hidden size. Remember `vjet encode` sparse or ColBERT flags are PyTorch backend features; do not expect them from `--backend onnx`.

## Common failure modes and causes

- `FileNotFoundError` for external data on another machine: you copied only `model.onnx` without `model.onnx.data`. Always ship the whole export directory.
- Garbage embeddings or constant vectors after export: wrong pooling wrapped or mismatched `config.json` metadata; compare against PyTorch `encode` on a non-trivial sentence pair, never just assert output shape.
- Slow INT8 speedup on CPU: benchmark with realistic batch and sequence lengths and check `intra_op_num_threads`; quantization kernel overhead can dominate very short inputs.

Deep reference: [docs/quickstart.md](../../../docs/quickstart.md) and [docs/http-api.md](../../../docs/http-api.md).
