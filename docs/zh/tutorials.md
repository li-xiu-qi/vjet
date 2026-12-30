# 实战教程

六篇端到端动手教程，带你从空白终端一步步搭出可运行系统；每一步都写清输入输出与可观察的成功标志，照做就能验证。

## 向量搜索体系课地图

如果想从零系统掌握向量检索与 RAG 推理链路，按下面 4 个模块顺读；也可以直接跳到下方 6 篇动手实战：

| 模块 | 课程章节 |
|---|---|
| **1. 检索基础** | [向量搜索与语义检索基础](./vector-search-basics.md) · [文本分块与入库前处理](./chunking.md) |
| **2. 四大核心范式** | [稠密与稀疏](./embeddings.md) · [ColBERT 多向量](./colbert.md) · [文档重排](./reranking.md) · [跨模态与视觉检索](./multimodal.md) |
| **3. 压缩与评测** | [Matryoshka 与量化漏斗](./compression.md) · [Recall@K / MRR / NDCG 离线评测](./evaluation.md) |
| **4. 生产落地** | [基于 VJet 组合构建 RAG](./rag.md) · [HTTP API](./http-api.md) · [部署、调优与排障](./deployment.md) |

## 教程 1：10 分钟搭一套「三路混合召回 + 精排」本地搜索

**目标产物**：一个独立 Python 脚本，用 `BAAI/bge-m3` 一次前向建好稠密 + 稀疏索引，融合两路得分召回候选，再用 `BAAI/bge-reranker-v2-m3` 精排输出最终 Top-2。

**前置条件**：Python 3.10+，已执行 `pip install -e ".[torch]"`；有 CUDA 显卡用 `device="cuda"`，纯 CPU 机器改成 `device="cpu"` 与 `dtype="float32"`。

### 第 1 步：确认安装成功

```bash
python -c "import vjet; print(vjet.__version__)"
```

**成功标志**：不到 0.1 秒立刻打印 `0.1.0`（顶层采用懒加载）。

### 第 2 步：运行混合召回 + 精排完整脚本

将下面代码保存为 `hybrid_search_demo.py`：

```python
import numpy as np
from vjet import CrossEncoderReranker, EmbeddingEngine
from vjet.sparse import sparse_dot

corpus = [
    "错误码 E-4012：连接上游网关时发生 TLS 握手超时。",
    "VJet 在 CUDA 上使用打包 varlen_attn 与融合 Triton 算子加速向量推理。",
    "PostgreSQL 分析型查询如何调整 shared_buffers 与 work_mem。",
    "使用 vjet serve --api-key 可开启恒定时间比对的 Bearer 鉴权。",
]
query = "报错 E-4012 TLS 超时怎么排查？"

# 1. 一次前向同时算出稠密向量与稀疏词权重
with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    doc_h = eng.encode_hybrid(
        corpus, dense=True, sparse=True, return_tensors="np"
    )
    q_h = eng.encode_hybrid(
        [query], query=True, dense=True, sparse=True, return_tensors="np"
    )

# 2. 融合稠密余弦与稀疏词权重得分做粗排召回
dense_scores = doc_h["dense"] @ q_h["dense"][0]
fused = []
for i in range(len(corpus)):
    lex = sparse_dot(q_h["sparse"][0], doc_h["sparse"][i])
    fused.append((0.6 * float(dense_scores[i]) + 0.4 * lex, i))
fused.sort(reverse=True)
top_indices = [idx for _, idx in fused[:3]]
candidates = [corpus[i] for i in top_indices]
print("粗排候选下标:", top_indices)

# 3. 用交叉编码器对粗排候选做精排
with CrossEncoderReranker(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank(query, candidates, top_k=2)

for rank_pos, item in enumerate(ranked, 1):
    orig_idx = top_indices[item["index"]]
    print(f"#{rank_pos} (score={item['score']:.3f}): {corpus[orig_idx]}")
```

运行脚本：

```bash
python hybrid_search_demo.py
```

**成功标志**：
- `粗排候选下标` 第一位是 `0`（`错误码 E-4012...`），稀疏分支精准锁住错误码 `E-4012`，稠密分支匹配「TLS 超时」语义；
- 精排后 `#1` 仍为 `E-4012` 条目且得分显著为正，和无关条目拉开明显差距。

---

## 教程 2：在自己机器上实测基准，并零改动接入 OpenAI SDK

**目标产物**：在你的显卡或 CPU 上跑出实测 JSON 报告，随后拉起兼容 OpenAI / TEI / Cohere 协议的服务，用官方 OpenAI Python SDK 完成调用。

### 第 1 步：用内置 `vjet bench` 一键实测本机速度

```bash
vjet bench --model BAAI/bge-m3 --num-texts 128 --batch-size 32 --compare-padded
```

（纯 CPU 机器加 `--device cpu`；已有本地权重目录可直接传路径并加 `--local-files-only`。）

**成功标志**：标准输出打印 JSON，包含 `load_ms`（冷启动毫秒）、`texts_per_sec`（吞吐）、`peak_vram_mb`（CUDA 峰值显存）、`packed_vs_padded_speedup`（打包相对填充加速比）以及 `min_cos_vs_padded`（CUDA fp16 下通常 `> 0.9999`）：

```json
{
  "model": "BAAI/bge-m3",
  "backend": "torch",
  "device": "cuda",
  "num_texts": 128,
  "batch_size": 32,
  "max_length": 512,
  "dim": 1024,
  "load_ms": 7640.2,
  "median_ms": 121.4,
  "texts_per_sec": 1054.37,
  "peak_vram_mb": 1342.0,
  "padded_median_ms": 182.6,
  "packed_vs_padded_speedup": 1.504,
  "min_cos_vs_padded": 0.9999612
}
```

### 第 2 步：在终端 1 启动 HTTP 服务

```bash
pip install -e ".[torch,http]"
vjet serve --model BAAI/bge-m3 --rerank-model BAAI/bge-reranker-v2-m3 \
  --host 127.0.0.1 --port 8000 --api-key "sk-local-demo" --access-log
```

### 第 3 步：在终端 2 探活并用 OpenAI SDK 调用

```bash
curl -s http://127.0.0.1:8000/health
```

**成功标志**：返回 `{"status": "ok"}`。

紧接着用官方 `openai` SDK 调 `/v1/embeddings`，并用零依赖 `EmbeddingClient` 调 `/rerank`：

```python
from openai import OpenAI
from vjet import EmbeddingClient

oai = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-local-demo")
resp = oai.embeddings.create(model="bge-m3", input=["你好 vjet", "向量检索"])
print("OpenAI SDK 维度:", len(resp.data[0].embedding), "tokens:", resp.usage.total_tokens)

with EmbeddingClient("http://127.0.0.1:8000", api_key="sk-local-demo") as cli:
    top = cli.rerank(
        "向量推理引擎",
        ["VJet 能高速计算向量与重排", "红烧肉做法"],
        top_k=1,
        return_text=True,
    )
    print("重排第一名:", top[0])
```

**成功标志**：维度打印 `1024`，`tokens` 为正整数，重排第一名命中下标 `0`（`"VJet 能高速计算向量与重排"`）。

---

## 教程 3：无 GPU 环境部署零 PyTorch 的 ONNX 服务

**目标产物**：导出一次可独立分发的 ONNX 目录，然后在**完全不装 `torch` 和 `transformers`** 的纯 CPU 机器上测速并上线服务。

### 第 1 步：在带 `.[export]` 的环境导出一次

```bash
pip install -e ".[export]"
python -c "from vjet import export_onnx_model; print(export_onnx_model('BAAI/bge-small-zh-v1.5', './bge-small-onnx', local_files_only=False))"
```

**成功标志**：`./bge-small-onnx/` 目录下出现 `config.json`、`tokenizer.json` 和 `model.onnx`（超过 2 GB 的模型会同时生成单个外部权重文件 `model.onnx.data`）。如需进一步压缩体积与提速，导出时加 `quantize_int8=True` 生成 `model_int8.onnx`。

### 第 2 步：在纯 `.[onnx]` CPU 环境测速并启动服务

把 `./bge-small-onnx` 拷到目标 CPU 机器，只装轻量运行时并实测：

```bash
pip install -e ".[onnx,http]"
vjet bench --model ./bge-small-onnx --backend onnx --device cpu --num-texts 128 --local-files-only
```

**成功标志**：JSON 输出中 `"backend": "onnx"`、`"dim": 512` 且正常给出 `texts_per_sec`，全程不依赖 PyTorch。

拉起服务：

```bash
vjet serve --model ./bge-small-onnx --backend onnx --device cpu --port 8000 --local-files-only
```

请求 `GET http://127.0.0.1:8000/info`，看到 `"backend": "onnx"` 即上线成功。

---

## 教程 4：用 Matryoshka 维度截断做大规模文本语义去重

**目标产物**：一个批量去重脚本，用 `Qwen3-Embedding-0.6B` 将客服工单或爬虫语料编码为 `512` 维向量（`output_dimension=512`，向量内存减半），快速筛出余弦相似度高于阈值的近重复文本对。

```python
import numpy as np
from vjet import EmbeddingEngine

tickets = [
    "结账时信用卡扣款失败，页面提示 502 错误。",
    "付款结算报错 HTTP 502，刷卡无法完成。",
    "请问怎么把每月的账单发票导出成 PDF？",
    "月度账单 PDF 在哪里可以下载？",
]

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    vecs = eng.encode(
        tickets,
        batch_size=64,
        output_dimension=512,
        return_tensors="np",
    )

sim = vecs @ vecs.T
threshold = 0.82
dups = [
    (i, j, round(float(sim[i, j]), 4))
    for i in range(len(tickets))
    for j in range(i + 1, len(tickets))
    if sim[i, j] >= threshold
]
print("向量形状:", vecs.shape)
print("疑似重复文本对:", dups)
```

**成功标志**：输出形状 `(4, 512)`，并准确把 `(0, 1)`（支付 502）与 `(2, 3)`（PDF 账单）归为近重复对：

```text
向量形状: (4, 512)
疑似重复文本对: [(0, 1, 0.9142), (2, 3, 0.8765)]
```

---

## 教程 5：对接 Qdrant 搭建生产级混合检索与精排

**目标产物**：用 VJet 的 `encode_hybrid` 一次前向生成 `BAAI/bge-m3` 稠密 + 稀疏向量并写入 Qdrant 混合集合，在库内完成 RRF 融合召回，再交给 `CrossEncoderReranker` 精排。

先安装客户端（`pip install qdrant-client`），再运行：

```python
from qdrant_client import QdrantClient, models
from vjet import CrossEncoderReranker, EmbeddingEngine

docs = [
    "错误码 E-4012：连接上游网关时发生 TLS 握手超时。",
    "VJet 在 CUDA 上使用无填充打包 varlen_attn 消除计算浪费。",
    "开启 output_dimension=512 可将向量库内存占用减半。",
]
query = "E-4012 TLS 握手超时"

# 1. 一次前向拿到稠密 + 稀疏向量
with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    doc_h = eng.encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")
    q_h = eng.encode_hybrid([query], query=True, dense=True, sparse=True, return_tensors="np")

# 2. 写入本地内存版 Qdrant（生产环境将 ":memory:" 换成 url="http://localhost:6333"）
client = QdrantClient(":memory:")
client.create_collection(
    collection_name="vjet_docs",
    vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
    sparse_vectors_config={"sparse": models.SparseVectorParams()},
)
client.upsert(
    collection_name="vjet_docs",
    points=[
        models.PointStruct(
            id=i,
            vector={
                "dense": doc_h["dense"][i].tolist(),
                "sparse": models.SparseVector(
                    indices=list(doc_h["sparse"][i].keys()),
                    values=list(doc_h["sparse"][i].values()),
                ),
            },
            payload={"text": docs[i]},
        )
        for i in range(len(docs))
    ],
)

# 3. Qdrant 内置 RRF 混合召回 + CrossEncoderReranker 精排 Top-1
hits = client.query_points(
    collection_name="vjet_docs",
    prefetch=[
        models.Prefetch(query=q_h["dense"][0].tolist(), using="dense", limit=10),
        models.Prefetch(
            query=models.SparseVector(
                indices=list(q_h["sparse"][0].keys()),
                values=list(q_h["sparse"][0].values()),
            ),
            using="sparse",
            limit=10,
        ),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=3,
).points

candidates = [p.payload["text"] for p in hits]
with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    top = rr.rank(query, candidates, top_k=1)
print("最终上下文:", candidates[top[0]["index"]], "得分:", round(top[0]["score"], 3))
```

**成功标志**：最终命中的上下文为 `错误码 E-4012：连接上游网关时发生 TLS 握手超时。`，且重排得分为显著正值。

---

## 教程 6：搭一套本地图库「文搜图 + 以图搜图」跨模态检索脚本

**目标产物**：用 `MultiModalEncoder`（`jina-embeddings-v4`）把本地风景照或 PDF 扫描页编码到统一空间，一次支持**文搜图**、**图搜文**与**以图搜图**。

```python
import numpy as np
from PIL import Image
from vjet import MultiModalEncoder

gallery_paths = ["scene-alpine-lake.jpg", "scene-ocean-sunset.jpg"]
gallery = [Image.open(p).convert("RGB") for p in gallery_paths]
query_photo = Image.open("scene-alpine-query.jpg").convert("RGB")

with MultiModalEncoder(
    "jinaai/jina-embeddings-v4",
    device="cuda",
    dtype="bfloat16",
    task="retrieval",
) as mm:
    gallery_vecs = np.asarray(mm.encode_images(gallery, truncate_dim=512))
    text_q = np.asarray(mm.encode_text(["热带棕榈树剪影背后的金色日落"], truncate_dim=512))[0]
    img_q = np.asarray(mm.encode_images([query_photo], truncate_dim=512))[0]

t2i = gallery_vecs @ text_q
i2i = gallery_vecs @ img_q
print("文搜图第一名:", gallery_paths[int(np.argmax(t2i))], np.round(t2i, 4).tolist())
print("以图搜图第一名:", gallery_paths[int(np.argmax(i2i))], np.round(i2i, 4).tolist())
```

**成功标志**：文本查询命中 `scene-ocean-sunset.jpg`，雪山查询图命中 `scene-alpine-lake.jpg`：

```text
文搜图第一名: scene-ocean-sunset.jpg [0.1185, 0.7241]
以图搜图第一名: scene-alpine-lake.jpg [0.8436, 0.1672]
```

查看样例图可视化预览与 PDF 视觉文档检索详见 [图文多模态推理](./multimodal.md)。
