# 什么是向量搜索与语义检索

传统关键词搜索（BM25 或 SQL `LIKE`）只能匹配**字面重合的词**。当用户搜「TLS 握手超时」，而运维手册里写的是「网关建立 SSL 连接时响应超时」，纯关键词检索就会直接漏召回。

**向量搜索**把文本（或图像）映射成高维数值向量，让语义相近的内容在空间里彼此靠近，不再受限于字面用词是否一致。

![关键词搜索 vs 向量语义检索](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/vector-space-basics-zh.png)

## 1. 向量嵌入、余弦相似度与 L2 归一化

向量模型会把任意一段话编码成固定长度的浮点数向量（例如 `1024` 维 float32）。查询向量 $q$ 与文档向量 $d$ 的语义接近程度用**余弦相似度**衡量：

$$\cos(q, d) = \frac{q \cdot d}{\|q\| \|d\|}$$

VJet 默认输出已经做过 **L2 归一化**的向量（$\|q\| = \|d\| = 1$），因此余弦相似度退化为一次极快的矩阵点积（`doc_vecs @ q_vec`）。

## 2. 20 行 VJet 代码跑通第一个语义搜索

下面的脚本在 GPU（`device="cuda"`）或纯 CPU（改为 `device="cpu"`、`dtype="float32"`）上都能直接运行：

```python
import numpy as np
from vjet import EmbeddingEngine

docs = [
    "网关建立 SSL 连接时发生响应超时，请检查上游防火墙与证书链。",
    "内部负载均衡器 TLS 证书续期操作指南。",
    "写多读少场景下的 PostgreSQL vacuum 参数调优。",
]
query = "TLS 握手超时"

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    doc_vecs = eng.encode(docs, return_tensors="np")
    q_vec = eng.encode([query], query=True, return_tensors="np")[0]

scores = doc_vecs @ q_vec
for idx in np.argsort(scores)[::-1]:
    print(f"doc={idx} cos={scores[idx]:.4f} | {docs[idx]}")
```

**输入与输出**：
- **输入**：`docs`（`list[str]`）按文档入库编码（默认 `query=False`）；`query` 传入 `query=True`，VJet 会自动拼接模型对应的非对称查询前缀。
- **输出**：L2 归一化后的 `np.ndarray`（`float32`），形状分别为 `(3, 1024)` 和 `(1024,)`；`doc_vecs @ q_vec` 得到 `[-1, 1]` 区间的余弦相似度。

示例输出：

```text
doc=0 cos=0.8416 | 网关建立 SSL 连接时发生响应超时，请检查上游防火墙与证书链。
doc=1 cos=0.4128 | 内部负载均衡器 TLS 证书续期操作指南。
doc=2 cos=0.1492 | 写多读少场景下的 PostgreSQL vacuum 参数调优。
```

尽管文档 1 字面包含 `"TLS"` 而文档 0 没有，语义向量依然把真正讲连接超时的文档 0 稳稳排在第一。

## 3. 为什么查询时要传 `query=True`（非对称检索）

用户查询通常是短问句（如「TLS 握手超时」），而文档库里是较长的解释段落。现代检索模型（`Qwen3-Embedding`、`bge-*`、`e5-*`）在训练时都用指令前缀区分了「查询」和「文档」。

- 编码用户提问时传 `query=True`，让 VJet 自动拼上模型默认查询前缀。
- 编码入库文档时保持默认 `query=False`。
- 做代码搜索、法务条款等垂类场景时，可以用 `prompt="..."` 自定义检索指令。

## 4. 什么时候纯稠密向量不够用？

稠密向量擅长同义改写、语义泛化和跨语言检索，但在面对精确错误码（如 `E-4012`）、商品编号、专有参数名或复杂条件判断时容易出现漏检。生产检索系统通常按需叠加以下能力：

| 业务痛点 | 在 VJet 中叠加的能力 |
|---|---|
| 精确错误码、SKU、缩写词 | [稠密 + 稀疏混合检索（`encode_hybrid`）](./embeddings.md) |
| 不多占显存做词级细粒度匹配 | [ColBERT 延迟交互（`encode_colbert`）](./colbert.md) |
| 拉高 RAG 最终 Top-K 准确率 | [交叉编码器与 Qwen3 重排](./reranking.md) |
| PDF 页面、截图与照片检索 | [跨模态与视觉文档检索（`MultiModalEncoder`）](./multimodal.md) |

下一讲：[文本分块（Chunking）与入库前处理](./chunking.md)。
