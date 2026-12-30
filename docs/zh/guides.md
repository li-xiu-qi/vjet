# 进阶用法

本页提供高召回混合检索、指令可控重排、图文跨模态检索、自定义模型接入以及对接向量数据库的实战方案。

## 1. 一次前向搞定三路混合检索（Dense + Sparse + ColBERT）

纯稠密向量擅长语义匹配，但面对商品编号、错误码、专有名词时容易漏召回。用 `BAAI/bge-m3` 配合 `encode_hybrid`，**一次前向计算就能同时产出稠密向量、稀疏词权重和 ColBERT 多向量**，不用跑三遍模型：

```python
import torch
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score
from vjet.sparse import sparse_dot

docs = [
    "VJet 在 CUDA 上用打包 varlen_attn 和融合 Triton 算子加速推理。",
    "酸面团面包需要面粉、水、盐和足够长的发酵时间。",
]

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    q = eng.encode_hybrid(
        ["VJet 在 CUDA 上是怎么加速的"],
        query=True,
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="pt",
    )
    d = eng.encode_hybrid(
        docs,
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="pt",
    )

for i, _ in enumerate(docs):
    dense_sim = float(torch.dot(q["dense"][0], d["dense"][i]))
    lex_sim = sparse_dot(q["sparse"][0], d["sparse"][i])
    colbert_sim = maxsim_score(q["colbert"][0], d["colbert"][i])
    print(f"doc {i}: dense={dense_sim:.4f} sparse={lex_sim:.4f} colbert={colbert_sim:.4f}")
```

需要直接调用 `maxsim_score` 时传 `return_tensors="pt"`；如果是批量算完写入向量库，传 `return_tensors="np"`（比返回 Python 列表快 `2.22x`）。

## 2. 指令可控重排（`Qwen3-Reranker`）

当排序标准依赖业务规则（例如技术文档问答、法务条款匹配、客服工单检索）时，`Qwen/Qwen3-Reranker-0.6B` 支持通过自然语言 `instruction` 引导相关性判断，并直接输出 `[0, 1]` 区间内的 `P(yes)` 概率：

```python
from vjet import CrossEncoderReranker

docs = [
    "VJet 支持 OpenAI /v1/embeddings、TEI /embed 和 Cohere /v1/rerank。",
    "Python 3.10 引入了结构化模式匹配语法。",
]

with CrossEncoderReranker(
    "Qwen/Qwen3-Reranker-0.6B",
    device="cuda",
    local_files_only=False,
) as rr:
    ranked = rr.rank(
        "VJet 支持哪些 HTTP 协议？",
        docs,
        top_k=2,
        instruction="Retrieve passages that directly answer the technical question",
    )
    # [{"index": 0, "score": 0.99...}, {"index": 1, "score": 0.00...}]
```

`CrossEncoderReranker` 会自动识别 `ForCausalLM` 重排模型，套用官方 `chat_template` 与左填充/左截断配置。

## 3. 图文跨模态检索（`jina-embeddings-v4`）

安装多模态依赖（`pip install -e ".[torch,multimodal]"`）后，可把架构图、产品图和文本映射到同一向量空间，并在推理时按任务动态切换 LoRA（`"retrieval"`、`"text-matching"`、`"code"`），无需重新加载权重：

```python
from PIL import Image
from vjet import MultiModalEncoder

img = Image.open("diagram.png").convert("RGB")

with MultiModalEncoder(
    "jinaai/jina-embeddings-v4",
    device="cuda",
    dtype="bfloat16",
    task="retrieval",
) as mm:
    # 2048 维单向量，支持按 Matryoshka 维度截断
    text_vecs = mm.encode_text(["向量推理引擎架构图"], truncate_dim=512)
    img_vecs = mm.encode_images([img], truncate_dim=512)

    # 原生 128 维 token 多向量，用于细粒度图文匹配
    img_multi = mm.encode_images([img], multi_vector=True)

    # 推理期无缝切换任务 LoRA
    code_vecs = mm.encode_text(["def encode_hybrid(): ..."], task="code")
```

## 4. 扩展自定义模型与 Packed 适配器

无需修改或 fork VJet 核心代码，即可接入内部自研或最新发布的 Hugging Face 模型：

```python
from vjet import ModelProfile, register_profile_builder

def build_my_model(
    config, name, st_config, pooling_config, max_length, dtype, trust_remote_code
):
    return ModelProfile(
        name=name,
        family="my_model",
        model_type="my_model",
        pooling="mean",
        normalize=True,
        dtype=dtype or "float16",
        max_length=max_length,
        trust_remote_code=trust_remote_code,
    )

register_profile_builder("my_model", build_my_model)
```

如需为新架构开启 CUDA 打包 `varlen_attn` 加速，再通过 `register_packed_adapter(name, adapter)` 注册对应的 `PackedAdapter` 即可。

### 抽象基类协议、`.capabilities` 自省与多模态适配器

业务层可以直接面向零依赖的三大范式协议（`BaseEmbedder`、`BaseReranker`、`BaseMultimodalEncoder`）编程，并在运行时通过 `.capabilities` 判断当前模型是否支持稀疏头、ColBERT、指令重排或任务 LoRA：

```python
from vjet import BaseEmbedder, MultimodalAdapter, register_multimodal_adapter

def index_texts(embedder: BaseEmbedder, texts: list[str]):
    caps = embedder.capabilities
    if caps.sparse:
        return embedder.encode_hybrid(texts, dense=True, sparse=True, return_tensors="np")
    return {"dense": embedder.encode(texts, output_dimension=512, return_tensors="np")}

# 接入新多模态模型家族，无需修改 MultiModalEncoder 核心逻辑
register_multimodal_adapter(
    "my-vl-embed",
    MultimodalAdapter(
        name="my-vl-embed",
        model_patterns=("my-vl-embed",),
        supports_task_lora=False,
        supports_multi_vector=True,
        supports_matryoshka=True,
    ),
)
```

## 5. 接入 OpenAI SDK 与向量数据库（RAG 搭配）

VJet 可以直接作为 **Milvus**、**Qdrant** 等向量数据库上游的高吞吐向量与重排算力层。

### 零改动接入 OpenAI SDK（兼容 LangChain / LlamaIndex）

启动 `vjet serve` 后，把任意兼容 OpenAI 的客户端指向 `http://127.0.0.1:8000/v1`：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-my-secret")
resp = client.embeddings.create(
    model="bge-m3",
    input=["VJet 可直接作为 Milvus 和 Qdrant 的算力层"],
)
vec = resp.data[0].embedding  # 可直接写入向量库
```

### 典型两阶段混合检索流程

1. **入库编码**：调用 `encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")`（或 `POST /embed`）一次前向算出稠密与稀疏向量，写入 Milvus / Qdrant。
2. **粗排召回**：从向量库召回 Top-50 候选文档。
3. **精排重排**：交给 `CrossEncoderReranker.rank(query, candidates, top_k=5)`（或 `POST /v1/rerank`）输出最终高精准 Top-5。

## 6. 配合 AI 编码助手使用

把 [`skills/vjet/SKILL.md`](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md) 复制到你的项目 `.claude/skills/vjet/SKILL.md`，编码助手就能自动用对安装 extra、入口类和接口参数。在 VJet 仓内开发的贡献者还可以用 `.claude/skills/` 下的 5 个工程与性能优化 Skill，索引见 [`AGENTS.md`](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md)。
