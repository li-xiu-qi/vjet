# 快速上手

需要 Python **3.10+**。基础包采用懒加载，不强制依赖任何第三方库，按实际使用的后端安装对应 extra 即可。

## 1. 安装

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# PyTorch 文本引擎（向量 + 重排）
pip install -e ".[torch]"

# 推荐：融合 Qwen3 Triton 算子 + HTTP orjson + ONNX CPU/DirectML 支持
pip install -e ".[torch,kernels,http,onnx]"
```

`pyproject.toml` 中的可选 extras：

| Extra | 包含的依赖 | 用途 |
|---|---|---|
| `torch` | `torch`, `transformers`, `huggingface-hub`, `numpy` | `EmbeddingEngine`, `CrossEncoderReranker` |
| `kernels` | `triton` | CUDA 融合 RMSNorm / rotary / SwiGLU 算子 |
| `multimodal` | `pillow`, `peft` | `MultiModalEncoder`（`jina-embeddings-v4` 任务 LoRA 切换） |
| `http` | `orjson` | 直接序列化 NumPy 数组，加快 HTTP 响应速度 |
| `onnx` | `onnxruntime`, `tokenizers`, `numpy` | 不依赖 PyTorch 的 ONNX 向量与重排引擎（目录里有 `tokenizer.json` 时走 Rust `tokenizers`，无需 `transformers`） |
| `export` | `torch`, `transformers`, `onnx`, `onnxruntime` | 用 `export_onnx_model` 把 Hugging Face 模型导出为 ONNX |

> 如果使用 ROCm 或特定版本的 CUDA，请先从 pytorch.org 装好对应版本的 `torch`，再运行 `pip install -e ".[torch]"`。CUDA 12/13 的 `torch` 一般已经内置 `triton`，通常不用单独装 `kernels`。

## 2. 选择入口类

所有主力类都可以直接从顶层 `vjet` 导入（`from vjet import ...`），各自负责不同任务，不能混用：

| 使用场景 | 入口类 | 所需 extra | 默认 `device` |
|---|---|---|---|
| 文本向量（稠密、稀疏、ColBERT） | `EmbeddingEngine` | `[torch]` | `cuda`（纯 CPU 请传 `device="cpu"`） |
| 无 PyTorch 文本向量（CPU / DirectML / ONNX GPU） | `OnnxEmbeddingEngine` | `[onnx]` | `auto` |
| 文档重排（常规分类 logit 或 Qwen3 Yes/No） | `CrossEncoderReranker` | `[torch]` | `cuda`（纯 CPU 请传 `device="cpu"`） |
| ONNX Runtime 重排（无 PyTorch） | `OnnxReranker` | `[onnx]` | `auto` |
| 从 Sentence-Transformers 迁移（`encode` + `similarity`） | `SentenceEncoder` | `[torch]` | `cuda`（纯 CPU 请传 `device="cpu"`） |
| 图文多模态向量（`jina-embeddings-v4`） | `MultiModalEncoder` | `[torch,multimodal]` | `cuda` |
| 通过 HTTP 调用运行中的 `vjet serve` | `EmbeddingClient` | 无（纯标准库） | HTTP（无需本地设备） |

## 3. Python 用法

所有引擎和重排器都支持 `with` 上下文管理，退出时自动调用 `close()`，还原 Triton 算子并释放显存缓存。

### 纯 CPU 首次运行（不需要 CUDA）

使用本地模型目录并指定 `device="cpu"`：

```python
from vjet import EmbeddingEngine

with EmbeddingEngine("./bge-m3", device="cpu", local_files_only=True) as eng:
    vecs = eng.encode(["你好"])  # list[list[float]]，形状 (1, hidden_dim)
```

如果不想安装 PyTorch，可以用 ONNX Runtime（`pip install -e ".[onnx]"`）加载包含 `model.onnx` 和 `tokenizer.json` 的本地目录（导出方法见 [ONNX 导出](#onnx-导出)；直接传 Hub 仓库 ID 会抛 `ValueError` 并提示导出方式）：

```python
from vjet import OnnxEmbeddingEngine

with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["你好"], return_tensors="np")  # numpy float32 数组，形状 (1, dim)
```

### GPU PyTorch 引擎与重排器

当 `model` 是本地尚未缓存的 Hugging Face 仓库 ID 时，需要传入 `local_files_only=False`：

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    dense = eng.encode(["你好世界"], query=True)              # list[list[float]]
    t = eng.encode(["你好"], return_tensors="pt")             # CPU torch.Tensor float32
    sparse = eng.encode_sparse(["你好世界"], query=True)      # list[dict[int, float]]：{token_id: weight}
    multi = eng.encode_colbert(["你好世界"], return_tensors="np")  # 二维 ndarray 列表 (tokens x dim)
    hybrid = eng.encode_hybrid(["你好"], dense=True, sparse=True, colbert=True, return_tensors="np")
    # 返回字典，键为 "dense" (ndarray | None)、"sparse" (list[dict] | None)、"colbert" (list | None)

with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    scores = rr.score("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], batch_size=16)  # list[float]
    ranked = rr.rank("什么是 vjet", ["文档 A", "文档 B"], top_k=1)
    # 返回 [{"index": int, "score": float}]，按分数降序（平分按 index 升序），不重复回传原文
```

对于 `Qwen/Qwen3-Reranker-0.6B` 这类 `ForCausalLM` Yes/No 重排器，`CrossEncoderReranker` 会自动采用左 padding 和左截断，套用模型官方 `chat_template`（指令放 `system`，输入放 `query` / `document`），并在 `score` 中返回 `[0, 1]` 区间内的 `P(yes)` 概率；常规序列分类重排器的 `score` 返回原始回归 logit。

### Sentence-Transformers 兼容封装

`SentenceEncoder` 沿用了 Sentence-Transformers 的常用参数名（`normalize_embeddings`、`truncate_dim`、`convert_to_numpy`），默认 `local_files_only=True`：

```python
from vjet import SentenceEncoder

with SentenceEncoder("./bge-m3", device="cpu", local_files_only=True) as st:
    emb = st.encode(["你好", "世界"], convert_to_numpy=True)  # np.ndarray float32 (2, dim)
    sim = st.similarity(emb[:1], emb[1:])                      # np.ndarray 余弦相似度矩阵
```

### ONNX 导出

导出需要安装 `[export]`（`pip install -e ".[export]"`）。`export_onnx_model` 支持本地模型目录或 Hugging Face 仓库 ID，导出后的目录可直接独立部署，后续推理只需要 `[onnx]`：

```python
from vjet import OnnxEmbeddingEngine, export_onnx_model

export_onnx_model("./bge-m3", "./bge-m3-onnx", quantize_int8=True)
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["你好"], return_tensors="np")
```

导出目录说明：
- 目录里始终包含 `config.json`、`tokenizer.json`（及相关分词器文件）和 `model.onnx`。超过 2 GB 的模型会把权重合并到一个外部权重文件 `model.onnx.data` 里，拷贝或部署时要连同整个目录一起保留。
- 开启 `quantize_int8=True` 时还会生成 `model_int8.onnx`。引擎默认优先加载量化模型（顺序：`model_quantized.onnx` → `model_int8.onnx` → `model.onnx`）；如果想明确使用 FP32，请在 `OnnxEmbeddingEngine` 中传入 `onnx_path="./bge-m3-onnx/model.onnx"`。

## 4. 命令行 CLI

```bash
# 编码并向标准输出打印 JSON（本地目录加 --local-files-only）
vjet encode --model ./bge-m3 --text "你好" --text "世界" --device cpu --local-files-only

# 命令行重排文档
vjet rerank --model ./bge-reranker-v2-m3 --query "什么是 vjet" \
  --doc "vjet 是向量引擎" --doc "红烧肉做法" --top-k 1 --device cpu --local-files-only

# 启动 HTTP 服务
vjet serve --model ./bge-m3 --host 0.0.0.0 --port 8000 \
  --rerank-model ./bge-reranker-v2-m3 --api-key "sk-my-secret"
```

CLI 使用说明：
- `vjet encode` 支持 `--query`、`--sparse`、`--colbert`、`--batch-size`、`--device`、`--backend auto|torch|onnx`、`-o/--output` 和 `--local-files-only`，输出 JSON 为 `{"model", "backend", "query", "sparse", "colbert", "data"}`。选 `--backend onnx` 或指向纯 ONNX 目录时走 `OnnxEmbeddingEngine`，不依赖 PyTorch；`--sparse` 和 `--colbert` 仅 PyTorch 后端支持。
- `vjet rerank` 支持重复传入 `--doc` 或用 `--file` 按行读取文档，支持 `--top-k`、`--device`、`--backend auto|torch|onnx`、`--batch-size` 和 `-o/--output`，输出 JSON 为 `{"model", "query", "backend", "data"}`，其中 `data` 是 `{"index", "score"}` 列表。
- 和 Python 类相反，CLI 的三个子命令默认 `local_files_only=False`，需要离线时加上 `--local-files-only`。
- 三个子命令默认 `--backend auto`：如果 `--model` 是包含 `.onnx` 且不含 PyTorch 权重的本地目录，会自动走 ONNX，否则走 PyTorch。`--device` 默认为 `cuda`，纯 CPU 机器请加 `--device cpu`。
- `vjet rerank` 只运行重排模型；如果要通过 HTTP 同时提供向量和重排接口，请在 `vjet serve` 里加上 `--rerank-model`。

## 5. 验证运行中的 HTTP 服务

`vjet serve` 启动后，可以用 `curl` 或客户端确认服务正常。配置了 API Key 时，在 `Authorization` 请求头里带上相同密钥（或设置环境变量 `VJET_API_KEY`）：

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Authorization: Bearer sk-my-secret" \
  -H "Content-Type: application/json" \
  -d '{"input": "你好", "model": "default"}'
```

使用内置纯标准库客户端 `EmbeddingClient`：

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    health = client.health()                               # {"status": "ok", ...}
    vectors = client.encode(["你好"], openai=True)         # list[list[float]]，走 OpenAI /v1/embeddings
    ranked = client.rerank("什么是 vjet", ["文档 A", "文档 B"], top_k=1, return_text=True)
    # return_text=True 时返回 [{"index": int, "score": float, "text": str}]
    # client.rerank 的参数名与 CrossEncoderReranker.rank() 一致：(query, documents, top_k=...)
```

- `EmbeddingClient` 还提供 `encode_sparse`、`encode_colbert`、`models`，以及默认 TEI 格式的 `client.encode(texts)`（默认 `openai=False`）。不传 `api_key` 时自动读取环境变量 `VJET_API_KEY`。
- 用 OpenAI 官方 Python SDK 调用的写法见 [HTTP API 指南](./http-api.md#openai-python-sdk-客户端)。

## 6. `local_files_only` 默认值与常见报错

- `EmbeddingEngine`、`CrossEncoderReranker` 和 `SentenceEncoder` 默认 `local_files_only=True`，不会主动连网。如果本地缓存里没有对应的 Hub 模型，`OSError` 会提示传入 `local_files_only=False` 或改用本地目录。CLI 则相反，默认允许联网，除非加上 `--local-files-only`。
- `OnnxEmbeddingEngine` 和 `OnnxReranker` 只接受**本地目录**，不会从 Hugging Face 下载模型。传入不存在的路径或 Hub 仓库 ID 会抛 `ValueError`，提示先运行 `export_onnx_model`；这两个类的 `local_files_only` 只在缺少 `tokenizer.json`、需要回退到 `transformers` 分词器时生效。
- `MultiModalEncoder` 默认 `local_files_only=False`（方便直接拉取 `jinaai/jina-embeddings-v4`）且 `trust_remote_code=True`。
- 从顶层 `vjet` 导入某个后端但缺少对应依赖时，会抛出 `ModuleNotFoundError`，并直接写明需要安装的 extra（例如 `.[torch]`）。
