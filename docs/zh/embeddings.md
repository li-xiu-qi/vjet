# 稠密与稀疏向量推理

VJet 通过 `EmbeddingEngine`（PyTorch）和 `OnnxEmbeddingEngine`（零 PyTorch ONNX Runtime）提供稠密语义向量与稀疏词权重推理。

## 1. 稠密向量推理（Dense）

推荐使用 `with` 上下文管理，退出时自动释放显存并还原算子：

```python
from vjet import EmbeddingEngine

docs = [
    "VJet 在 CUDA 上使用打包 varlen_attn 与融合 Triton 算子加速向量推理。",
    "ONNX Runtime 支持在纯 CPU 环境下不安装 PyTorch 运行向量模型。",
]

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    # 文档向量（不加查询前缀）
    doc_vecs = eng.encode(docs, return_tensors="np")  # np.ndarray float32 (2, dim)

    # 查询向量（自动拼接模型默认查询前缀）
    q_vec = eng.encode(
        ["VJet 在 CUDA 上是怎么加速的？"],
        query=True,
        return_tensors="np",
    )

scores = doc_vecs @ q_vec[0]
print("形状:", doc_vecs.shape, "dtype:", doc_vecs.dtype)
print("余弦相似度:", [round(float(s), 4) for s in scores])
```

**输入与输出**：
- **输入**：`texts`（`str | Sequence[str]`）；`query=True` 自动拼接模型默认查询前缀；`return_tensors="np" | "pt" | None`（默认 `None` 返回 `list[list[float]]`）。
- **输出**：L2 归一化后的 float32 向量矩阵，形状 `(N, dim)`。

示例输出：

```text
形状: (2, 1024) dtype: float32
余弦相似度: [0.8412, 0.3195]
```

### Matryoshka 维度截断（`output_dimension`）

对于支持 Matryoshka 套娃表示的模型（如 `Qwen3-Embedding`、`jina-embeddings-v4`），推理时可直接截断输出维度以大幅压缩存储：

```python
vecs_512 = eng.encode(docs, output_dimension=512, return_tensors="np")  # (2, 512)
```

### 自定义检索指令前缀（`prompt`）

针对代码搜索、客服问答等专用场景，可直接覆盖模型默认前缀：

```python
q_vec = eng.encode(
    ["Rust 实现二分查找"],
    prompt="Instruct: Retrieve matching code snippets\nQuery: ",
    return_tensors="np",
)
```

## 2. 稀疏词权重推理（精确词项、错误码与编号）

纯稠密向量擅长语义理解，但容易漏掉错误码、商品 SKU 和专有 API 名。在自带稀疏头的模型（如 `BAAI/bge-m3`）上，`encode_sparse` 会输出 `{token_id: weight}` 词权重字典，可直接用 `vjet.sparse.sparse_dot` 算分：

```python
from vjet import EmbeddingEngine
from vjet.sparse import sparse_dot

docs = [
    "错误码 E-4012：连接上游网关时发生 TLS 握手超时。",
    "Python 中如何配置 HTTP/1.1 keep-alive 长连接。",
]

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    q_sp = eng.encode_sparse(["排查错误码 E-4012"], query=True)[0]
    d_sp = eng.encode_sparse(docs)

for i, sp in enumerate(d_sp):
    print(f"doc {i} 稀疏词分:", round(sparse_dot(q_sp, sp), 4))
```

**输入与输出**：
- **输入**：`texts`（`str | Sequence[str]`），`query`（`bool`）。
- **输出**：`list[dict[int, float]]`，每条文本对应一个 `{token_id: 正权重}` 字典。

示例输出：

```text
doc 0 稀疏词分: 0.4218
doc 1 稀疏词分: 0.0135
```

## 3. 一次前向同时出稠密 + 稀疏（`encode_hybrid`）

不必把 Transformer 跑两遍，调用 `encode_hybrid` 在同一次前向中同时拿到两路结果：

```python
out = eng.encode_hybrid(
    docs,
    dense=True,
    sparse=True,
    return_tensors="np",
)
print("返回键:", list(out.keys()))
print("稠密形状:", out["dense"].shape, "稀疏词项数:", [len(d) for d in out["sparse"]])
```

**输出（`HybridOutput` 字典）**：
- `out["dense"]`：形状 `(N, dim)` 的 `np.ndarray`（未开 `dense` 时为 `None`）
- `out["sparse"]`：长度 `N` 的 `list[dict[int, float]]`（未开 `sparse` 时为 `None`）
- `out["colbert"]`：长度 `N` 的 `list[np.ndarray]`（未开 `colbert` 时为 `None`）

示例输出：

```text
返回键: ['dense', 'sparse', 'colbert']
稠密形状: (2, 1024) 稀疏词项数: [11, 9]
```

## 4. 从 Sentence-Transformers 平滑迁移（`SentenceEncoder`）

已有基于 `sentence-transformers` 的代码可直接切换为 `SentenceEncoder`，沿用熟悉的参数名：

```python
from vjet import SentenceEncoder

with SentenceEncoder("./bge-m3", device="cpu", local_files_only=True) as model:
    emb = model.encode(["你好", "世界"], normalize_embeddings=True, convert_to_numpy=True)
    sim = model.similarity(emb[:1], emb[1:])
```

## 5. 无 PyTorch 的纯 CPU 推理（`OnnxEmbeddingEngine`）

导出一次 ONNX 后，即可在只装 `.[onnx]` 的轻量 CPU 环境中直接推理：

```python
from vjet import OnnxEmbeddingEngine

with OnnxEmbeddingEngine("./bge-small-onnx", device="cpu") as eng:
    vecs = eng.encode(["纯 CPU 极速向量推理"], return_tensors="np")
```

下一步：结合 [ColBERT 多向量推理](./colbert.md)、[文档重排推理](./reranking.md)，或直接看端到端 [基于 VJet 组合构建 RAG](./rag.md)。
