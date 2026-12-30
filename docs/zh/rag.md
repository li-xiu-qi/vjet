# 基于 VJet 组合构建 RAG

VJet 的核心优势在于**组合自由**：把稠密向量、稀疏词权重、ColBERT 多向量、重排器与多模态编码收在同一个包或 HTTP 服务里，按需拼装，再直接对接任意向量数据库（Milvus、Qdrant、pgvector）或 RAG 框架（LangChain、LlamaIndex、OpenAI SDK）。

## 五种常见 RAG 推理组合选型

| 组合方案 | 用到的 VJet 能力 | 适用场景 |
|---|---|---|
| **1. 高速稠密 + 精排** | `Qwen3-Embedding`（或 `bge-m3`）+ `bge-reranker-v2-m3` | 通用知识库问答，零改动替换 OpenAI Embedding |
| **2. 一次前向混合召回 + 精排（推荐）** | `bge-m3` `encode_hybrid(dense, sparse)` + `CrossEncoderReranker` | 含错误码、商品编号、专有名词和中英混查的企业文档 |
| **3. 单模型粗排 + ColBERT MaxSim** | `bge-m3` `encode_hybrid(dense, colbert)` + `maxsim_score` | 显存只够放 1 个模型，又想要接近重排器的高精度 |
| **4. 指令可控 RAG** | `EmbeddingEngine` + `Qwen3-Reranker-0.6B` | 需要按业务规则定制相关性判据（法务、代码、工单分流） |
| **5. 图文多模态 RAG** | `MultiModalEncoder`（`jina-embeddings-v4`） | PDF 扫描页、架构图、报表截图与商品图文检索 |

---

## 组合 1：一次前向混合召回 + 交叉编码器精排（推荐默认）

用 `encode_hybrid` **一次前向**拿到稠密语义向量和稀疏词权重，先用 RRF（倒数排名融合）合并召回候选，再把前 20 条交给重排器精选出 Top-5 送进大模型：

![基于 VJet 的两阶段混合 RAG 检索流程](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/rag-pipeline-zh.png)

```python
from vjet import CrossEncoderReranker, EmbeddingEngine
from vjet.sparse import sparse_dot

# 入库与查询编码（线上可将 doc_h 写入 Milvus / Qdrant）
with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    doc_h = eng.encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")
    q_h = eng.encode_hybrid([query], query=True, dense=True, sparse=True, return_tensors="np")

# 第一阶段：RRF 融合稠密与稀疏召回
dense_order = (doc_h["dense"] @ q_h["dense"][0]).argsort()[::-1]
sparse_scores = [sparse_dot(q_h["sparse"][0], sp) for sp in doc_h["sparse"]]
sparse_order = sorted(range(len(docs)), key=lambda i: sparse_scores[i], reverse=True)

rrf: dict[int, float] = {}
for rank, idx in enumerate(dense_order[:50]):
    rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank)
for rank, idx in enumerate(sparse_order[:50]):
    rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank)

top_ids = [idx for idx, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:20]]
candidates = [docs[i] for i in top_ids]

# 第二阶段：交叉编码器精排输出最终 Top-5 上下文
with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank(query, candidates, top_k=5)

final_context = [docs[top_ids[item["index"]]] for item in ranked]
for pos, item in enumerate(ranked, 1):
    print(f"#{pos} (doc={top_ids[item['index']]}, score={item['score']:.3f}): {docs[top_ids[item['index']]]}")
```

**输入与输出**：
- **输入**：文档列表 `docs`（`list[str]`）与查询 `query`（`str`）。
- **第一阶段输出**：`top_ids`（`list[int]`，RRF 融合稠密与稀疏后的前 20 个原始文档下标）。
- **第二阶段输出**：`ranked`（`list[{"index": int, "score": float}]`），通过 `top_ids[item["index"]]` 映射回原始文档得到最终上下文 `final_context`（`list[str]`）。

示例输出：

```text
#1 (doc=0, score=5.842): 错误码 E-4012：连接上游网关时发生 TLS 握手超时。
#2 (doc=3, score=-1.104): 使用 vjet serve --api-key 可开启恒定时间比对的 Bearer 鉴权。
```

## 组合 2：单模型稠密粗排 + ColBERT MaxSim（零额外重排显存）

如果显存只够装一个 `bge-m3`（约 `1.5 GB` PyTorch 显存），不需要额外加载重排模型：直接用同一次 `encode_hybrid` 产出的稠密向量做快速粗排，再用 ColBERT token 多向量对前 30 条做 MaxSim 精排：

```python
import torch
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    doc_h = eng.encode_hybrid(docs, dense=True, colbert=True, return_tensors="pt")
    q_h = eng.encode_hybrid([query], query=True, dense=True, colbert=True, return_tensors="pt")

# 第一阶段：稠密向量快速捞前 30
dense_scores = doc_h["dense"] @ q_h["dense"][0]
top_ids = torch.topk(dense_scores, k=min(30, len(docs))).indices.tolist()

# 第二阶段：ColBERT MaxSim 细粒度重排
rescored = sorted(
    [(maxsim_score(q_h["colbert"][0], doc_h["colbert"][i]), i) for i in top_ids],
    reverse=True,
)
final_context = [docs[i] for _, i in rescored[:5]]
```

## 组合 3：通过 HTTP 服务接入 Milvus、Qdrant 与 OpenAI SDK

生产环境里，启动一个 `vjet serve` 即可作为全团队共享的向量与重排微服务：

```bash
vjet serve --model ./bge-m3 --rerank-model ./bge-reranker-v2-m3 \
  --host 0.0.0.0 --port 8000 --api-key "sk-prod-key"
```

- **OpenAI SDK / LangChain / LlamaIndex**：把 `base_url` 改为 `"http://127.0.0.1:8000/v1"`，零改动接管 `/v1/embeddings`。
- **Cohere / Jina 重排插件**：直接把框架的重排地址指向 `http://127.0.0.1:8000/v1/rerank`。
- **Milvus / Qdrant 混合检索入库**：请求 `POST /embed`（带 `{"sparse_output": true}`）或用 `EmbeddingClient` 拿到稠密 + 稀疏向量写入混合集合；查询召回后再调用 `POST /v1/rerank` 精排，把最准的上下文喂给大模型。

## 下一步

- 分范式深入：[稠密与稀疏](./embeddings.md) · [ColBERT 多向量](./colbert.md) · [文档重排](./reranking.md) · [图文多模态](./multimodal.md)
- 生产性能调优与排障：[部署、调优与排障](./deployment.md)
