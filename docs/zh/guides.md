# 进阶用法

本页提供多路混合检索、因果重排、图文多模态、扩展自定义模型以及配合 AI 编码助手使用的完整示例。

## 1. 稠密 + 稀疏 + ColBERT 混合检索

对于自带稀疏和 ColBERT 权重的模型（如 `BAAI/bge-m3`），`encode_hybrid` 可以在一次前向计算里同时输出三种向量。之后可以直接用 `vjet.sparse.sparse_dot` 算稀疏词匹配分数，用 `vjet.colbert.maxsim_score` 算 ColBERT MaxSim 分数：

```python
import torch
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score
from vjet.sparse import sparse_dot

docs = [
    "VJet 在 CUDA 上使用打包 varlen_attn 和融合 Triton 算子加速向量推理。",
    "酸面团面包需要面粉、水、盐和足够长的发酵时间。",
]

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    q = eng.encode_hybrid(["VJet 在 CUDA 上是怎么加速的"], query=True, dense=True, sparse=True, colbert=True, return_tensors="pt")
    d = eng.encode_hybrid(docs, dense=True, sparse=True, colbert=True, return_tensors="pt")

for i, text in enumerate(docs):
    dense_sim = float(torch.dot(q["dense"][0], d["dense"][i]))
    lex_sim = sparse_dot(q["sparse"][0], d["sparse"][i])
    colbert_sim = maxsim_score(q["colbert"][0], d["colbert"][i])
    print(f"doc {i}: dense={dense_sim:.4f}  sparse={lex_sim:.4f}  colbert={colbert_sim:.4f}")
```

说明：
- 需要调用 `maxsim_score` 或 `maxsim_scores` 时，请传入 `return_tensors="pt"`，因为这两个函数接收 PyTorch 张量。
- 如果 `sparse_linear.pt` 或 `colbert_linear.pt` 不在模型目录内，可以在初始化 `EmbeddingEngine` 时显式传入 `sparse_weight_path` 或 `colbert_weight_path`。

## 2. CausalLM Yes/No 重排（`Qwen3-Reranker`）

`CrossEncoderReranker` 会自动识别 `Qwen/Qwen3-Reranker-0.6B` 这类 `ForCausalLM` 重排模型，自动启用左填充、左截断和模型官方的 `chat_template`，最终返回 `[0, 1]` 区间内的 `P(yes)` 概率。

每次调用都可以传入自定义检索指令 `instruction`：

```python
from vjet import CrossEncoderReranker

docs = [
    "VJet 支持 OpenAI /v1/embeddings、TEI /embed 和 Cohere /v1/rerank 接口。",
    "Python 3.10 引入了结构化模式匹配语法。",
]

with CrossEncoderReranker("Qwen/Qwen3-Reranker-0.6B", device="cuda", local_files_only=False) as rr:
    ranked = rr.rank(
        "VJet 支持哪些 HTTP 协议？",
        docs,
        top_k=2,
        instruction="Given a technical question, retrieve passages that answer it accurately",
    )
    # ranked: [{"index": 0, "score": 0.99...}, {"index": 1, "score": 0.00...}]
```

与常规序列分类重排器（如 `BAAI/bge-reranker-v2-m3`）的区别：后者会忽略 `instruction`，返回无界的原始回归 logit（可以是负数，也可以大于 1）。

## 3. 图文多模态向量（`jina-embeddings-v4`）

先安装多模态依赖（`pip install -e ".[torch,multimodal]"`）。`MultiModalEncoder` 支持直接传入 PIL 图像，并能在不重新加载模型的前提下按任务切换 LoRA（`"retrieval"`、`"text-matching"`、`"code"`）：

```python
from PIL import Image
from vjet import MultiModalEncoder

img = Image.open("diagram.png").convert("RGB")

with MultiModalEncoder("jinaai/jina-embeddings-v4", device="cuda", dtype="bfloat16", task="retrieval") as mm:
    # 单向量（2048 维，可用 truncate_dim 按 Matryoshka 维度截断）
    text_vecs = mm.encode_text(["向量推理引擎架构图"], truncate_dim=512)
    img_vecs = mm.encode_images([img], truncate_dim=512)

    # 原生 128 维 token 多向量
    img_multi = mm.encode_images([img], multi_vector=True)

    # 推理时动态切换任务 LoRA
    code_vecs = mm.encode_text(["def encode_hybrid(): ..."], task="code")
```

说明：`MultiModalEncoder` 默认 `local_files_only=False` 且 `trust_remote_code=True`，目前不支持音频和视频输入。

## 4. 扩展自定义模型与 Packed 适配器

接入新的 Hugging Face `model_type` 不需要改动 VJet 核心代码。在创建 `EmbeddingEngine` 之前，调用 `register_profile_builder` 注册配置构建函数即可：

```python
from vjet import ModelProfile, PackedAdapter, register_packed_adapter, register_profile_builder

def build_my_model(config, name, st_config, pooling_config, max_length, dtype, trust_remote_code):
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

如果模型目录里已经有标准的 `1_Pooling/config.json`，即使不调用 `register_profile_builder`，`EmbeddingEngine` 也会自动走通用 padded 配置。

如果需要给新架构增加 CUDA 打包 `varlen_attn` 支持，再额外调用 `register_packed_adapter(name, PackedAdapter(...))`，提供一个返回 `(total_tokens, hidden_dim)` 张量的 `forward_pack(model, tokenizer, id_lists, *, use_fused_rotary=..., max_tokens=...)` 函数即可。

## 5. 接入 OpenAI SDK 与向量数据库（RAG 搭配）

VJet 不替代 Milvus、Qdrant 等向量数据库，而是作为它们上游的轻量向量计算与重排算力层。

### 零改动接入 OpenAI SDK（兼容 LangChain / LlamaIndex）

启动 `vjet serve` 后，直接把任意兼容 OpenAI 的客户端指向 `http://127.0.0.1:8000/v1`：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-my-secret")
resp = client.embeddings.create(model="bge-m3", input=["VJet 可直接作为 Milvus 和 Qdrant 的算力层"])
vec = resp.data[0].embedding  # list[float]，可直接写入向量库
```

### 典型两阶段混合检索流程

1. **入库编码**：用 `EmbeddingEngine.encode_hybrid(docs, dense=True, sparse=True, return_tensors="np")`（或 `POST /embed`）一次前向算出稠密和稀疏向量，写入 Milvus / Qdrant。
2. **粗排召回**：从向量数据库检索 Top-50 候选文档。
3. **精排重排**：把候选文档交给 `CrossEncoderReranker.rank(query, candidates, top_k=5)`（或 `POST /v1/rerank`）输出最终 Top-5。

## 6. 配合 AI 编码助手使用

VJet 自带给编码助手用的 Skill 文件：[`skills/vjet/SKILL.md`](https://github.com/li-xiu-qi/vjet/blob/main/skills/vjet/SKILL.md)。把它复制到你自己项目的 `.claude/skills/vjet/SKILL.md`（或直接把路径交给助手），助手就会自动选对安装 extra、入口类、返回结构，以及 Python 和 HTTP 接口里不同的 `rerank` 参数名（Python 用 `documents`/`top_k`，HTTP 用 `texts`/`top_n`）。

在 VJet 仓库内部开发的贡献者，还可以使用 `.claude/skills/` 下的 5 个工程与性能优化 Skill，完整索引见 [`AGENTS.md`](https://github.com/li-xiu-qi/vjet/blob/main/AGENTS.md)。
