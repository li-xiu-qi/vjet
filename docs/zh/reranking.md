# 文档重排推理

双塔向量模型分别编码查询与文档，适合在百万级库里毫秒级召回；**重排模型（Reranker）** 把查询与候选文档拼在一起做全交叉注意力，对召回的前 20～100 条候选精排，能大幅拉高最终 Top-K 准确率。

VJet 通过统一接口同时支持两类主流重排架构（PyTorch 走 `CrossEncoderReranker`，零 PyTorch CPU 走 `OnnxReranker`）。

## 1. 序列分类重排器（`bge-reranker-v2-m3`）

常规交叉编码器输出原始回归 logit（分数越高越相关，数值无界，可正可负）。VJet 默认开启按长度排序（`sort_by_length=True`，吞吐提升 **+54.5%** 且 logit 误差为 `0.0`）：

```python
from vjet import CrossEncoderReranker

docs = [
    "VJet 支持 OpenAI /v1/embeddings、TEI /embed 和 Cohere /v1/rerank。",
    "意大利面加盐水煮 8 到 10 分钟至筋道即可捞出。",
    "无填充打包 varlen_attn 能消除变长批次上的填充计算浪费。",
]

with CrossEncoderReranker(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    local_files_only=False,
) as rr:
    # 按原始输入顺序返回分数列表
    scores = rr.score("VJet 暴露了哪些 HTTP 接口？", docs, batch_size=16)

    # 按分数降序返回 Top-K（保留原始下标 index）
    ranked = rr.rank("VJet 暴露了哪些 HTTP 接口？", docs, top_k=2)
    print("原始分数:", [round(s, 4) for s in scores])
    print("排序结果:", ranked)
```

**输入与输出**：
- **输入**：`query`（`str`）、`documents`（`Sequence[str]`）、`top_k`（`int | None`）、`batch_size`（`int`）。
- **输出**：`score()` 返回与输入顺序对齐的 `list[float]`；`rank()` 返回按 `score` 降序排列的 `list[{"index": int, "score": float}]`（平分按 `index` 升序）。序列分类模型的 `score` 为无界原始 logit。

示例输出：

```text
原始分数: [5.3122, -8.4210, 0.4185]
排序结果: [{'index': 0, 'score': 5.3122}, {'index': 2, 'score': 0.4185}]
```

## 2. 指令可控的 CausalLM 重排器（`Qwen3-Reranker`）

`CrossEncoderReranker` 会自动识别 `ForCausalLM` Yes/No 重排模型（如 `Qwen/Qwen3-Reranker-0.6B`），自动套用官方 `chat_template`、左填充和左截断，并返回 `[0, 1]` 区间内的 `P(yes)` 概率。

你可以按业务场景传入自定义 `instruction` 引导排序标准：

```python
from vjet import CrossEncoderReranker

with CrossEncoderReranker(
    "Qwen/Qwen3-Reranker-0.6B",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank(
        "VJet 暴露了哪些 HTTP 接口？",
        docs,
        top_k=2,
        instruction="Retrieve technical documentation that directly lists supported endpoints",
    )
    print("排序结果 (P(yes)):", ranked)
```

**输出**：`score` 为 `[0.0, 1.0]` 区间内的 `P(yes)` 概率。

示例输出：

```text
排序结果 (P(yes)): [{'index': 0, 'score': 0.9941}, {'index': 2, 'score': 0.1428}]
```

## 3. 零 PyTorch CPU 重排（`OnnxReranker`）

用 `export_onnx_model(..., task="text-classification")` 导出一次后，在仅装 `.[onnx]` 的环境即可跑重排：

```python
from vjet import OnnxReranker

with OnnxReranker("./bge-reranker-onnx", device="cpu") as rr:
    ranked = rr.rank("什么是 vjet", docs, top_k=2)
```

## 4. CLI 与 HTTP 重排（`/rerank` 与 `/v1/rerank`）

命令行直接重排：

```bash
vjet rerank --model ./bge-reranker-v2-m3 --query "什么是 vjet" \
  --doc "VJet 是高性能向量推理引擎" --doc "红烧肉做法" \
  --top-k 1 --device cpu --local-files-only
```

命令行 JSON 示例输出：

```json
{
  "model": "./bge-reranker-v2-m3",
  "query": "什么是 vjet",
  "backend": "torch",
  "data": [{"index": 0, "score": 5.3122}]
}
```

在 `vjet serve` 中与向量模型一起挂载上线：

```bash
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 --port 8000
```

服务端同时提供 **TEI `POST /rerank`** 和 **Cohere / Jina `POST /v1/rerank`**，也可用 `EmbeddingClient.rerank(query, documents, top_k=..., return_text=True)` 直接调用。完整字段说明见 [HTTP API 指南](./http-api.md#重排接口rerank-与-v1rerank)。
