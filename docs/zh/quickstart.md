# 快速上手

几分钟内跑通本地向量计算、文档重排以及兼容 OpenAI 的 HTTP 服务。要求 Python **3.10+**。

## 1. 安装

```bash
git clone https://github.com/li-xiu-qi/vjet.git
cd vjet

# PyTorch 引擎（向量 + 重排）
pip install -e ".[torch]"

# 推荐完整组合：融合 Triton 算子 + HTTP orjson + 零 PyTorch ONNX
pip install -e ".[torch,kernels,http,onnx]"
```

| Extra | 依赖包 | 解锁能力 |
|---|---|---|
| `torch` | `torch`, `transformers`, `huggingface-hub`, `numpy` | `EmbeddingEngine`, `CrossEncoderReranker`, `SentenceEncoder` |
| `kernels` | `triton` | CUDA 融合 RMSNorm / rotary / SwiGLU 算子 |
| `multimodal` | `pillow`, `peft` | `MultiModalEncoder`（`jina-embeddings-v4`） |
| `http` | `orjson` | NumPy 数组直出 JSON，加速 HTTP 吞吐 |
| `onnx` | `onnxruntime`, `tokenizers`, `numpy` | 零 PyTorch 的 `OnnxEmbeddingEngine` 与 `OnnxReranker` |
| `export` | `torch`, `transformers`, `onnx`, `onnxruntime` | 用 `export_onnx_model` 导出 ONNX 模型 |

> 使用 ROCm 或指定 CUDA 版本时，请先从 pytorch.org 安装对应版本的 `torch`，再运行 `pip install -e ".[torch]"`。

## 2. 选择入口类

所有主力类均从顶层 `vjet` 导入（`from vjet import ...`）：

| 使用场景 | 入口类 | 所需 extra | 默认 `device` |
|---|---|---|---|
| 稠密、稀疏与 ColBERT 向量 | `EmbeddingEngine` | `[torch]` | `cuda`（纯 CPU 传 `"cpu"`） |
| 无 PyTorch 的 CPU / DirectML 向量 | `OnnxEmbeddingEngine` | `[onnx]` | `auto` |
| 交叉编码器与 CausalLM 重排 | `CrossEncoderReranker` | `[torch]` | `cuda`（纯 CPU 传 `"cpu"`） |
| 无 PyTorch 的 ONNX 重排 | `OnnxReranker` | `[onnx]` | `auto` |
| 从 Sentence-Transformers 平滑迁移 | `SentenceEncoder` | `[torch]` | `cuda`（纯 CPU 传 `"cpu"`） |
| 图文跨模态向量 | `MultiModalEncoder` | `[torch,multimodal]` | `cuda` |
| 通过 HTTP 调用 `vjet serve` | `EmbeddingClient` | 无（纯标准库） | HTTP |

## 3. 用 Python 跑通向量与重排

所有引擎支持 `with` 上下文管理（退出自动释放显存并恢复算子）。从 Hugging Face 下载模型时传 `local_files_only=False`，或直接传本地模型目录：

```python
from vjet import CrossEncoderReranker, EmbeddingEngine

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    dense = eng.encode(["你好世界"], query=True)              # list[list[float]]
    hybrid = eng.encode_hybrid(
        ["你好世界"],
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="np",
    )

with CrossEncoderReranker(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank("什么是 vjet", ["vjet 是向量引擎", "红烧肉做法"], top_k=1)
    # [{"index": 0, "score": ...}] 按分数降序
```

### 纯 CPU 运行（PyTorch 或零 PyTorch ONNX）

使用 PyTorch CPU 时传 `device="cpu"`：

```python
from vjet import EmbeddingEngine

with EmbeddingEngine("./bge-m3", device="cpu", local_files_only=True) as eng:
    vecs = eng.encode(["你好"])
```

如果希望部署环境**完全不装 PyTorch 和 `transformers`**，在 `.[export]` 环境导出一次，即可在只装 `.[onnx]` 的环境运行：

```python
# 在 .[export] 环境执行一次
from vjet import export_onnx_model
export_onnx_model("./bge-m3", "./bge-m3-onnx", quantize_int8=True)
```

```python
# 在只装 .[onnx] 的环境运行（无 PyTorch）
from vjet import OnnxEmbeddingEngine
with OnnxEmbeddingEngine("./bge-m3-onnx", device="cpu") as eng:
    vecs = eng.encode(["你好"], return_tensors="np")  # np.ndarray (1, dim)
```

> 目录下同时存在量化模型时，`OnnxEmbeddingEngine` 默认优先加载 `model_int8.onnx`；需要 FP32 时传 `onnx_path="./bge-m3-onnx/model.onnx"`。

### Sentence-Transformers 兼容迁移

```python
from vjet import SentenceEncoder

with SentenceEncoder("./bge-m3", device="cpu", local_files_only=True) as st:
    emb = st.encode(["你好", "世界"], convert_to_numpy=True)
    sim = st.similarity(emb[:1], emb[1:])
```

## 4. 启动兼容 OpenAI 的 HTTP 服务与 CLI

```bash
# 命令行直接编码或重排
vjet encode --model ./bge-m3 --text "你好" --device cpu --local-files-only
vjet rerank --model ./bge-reranker-v2-m3 --query "什么是 vjet" \
  --doc "vjet 是向量引擎" --doc "红烧肉做法" --top-k 1 --device cpu --local-files-only

# 启动兼容 OpenAI / TEI / Cohere 的 HTTP 服务
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 \
  --host 0.0.0.0 --port 8000 --api-key "sk-my-secret"
```

用 `curl`、OpenAI 官方 SDK 或内置零依赖客户端 `EmbeddingClient` 调用：

```bash
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Authorization: Bearer sk-my-secret" \
  -H "Content-Type: application/json" \
  -d '{"input": "你好", "model": "default"}'
```

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-my-secret") as client:
    vectors = client.encode(["你好"], openai=True)
    top = client.rerank("什么是 vjet", ["文档 A", "文档 B"], top_k=1, return_text=True)
```

## 下一步

- **混合检索、Qwen3-Reranker 与多模态**：[进阶用法](./guides.md)
- **全部 HTTP 接口与 OpenAI SDK 示例**：[HTTP API 指南](./http-api.md)
- **吞吐调优、国内镜像与排障**：[部署、调优与排障](./deployment.md)
- **完整 Python 与 CLI 参数表**：[API 与 CLI 参数速查](./reference.md)
