# 文本分块（Chunking）与入库前处理

绝大多数检索效果不好，问题并不是出在向量库，而是出在**入库前的分块环节**。把一篇十页的长文档整篇塞进向量模型，会同时触发两个问题：

1. **硬截断丢信息**：超过模型 `max_length`（常见 `512`～`8192` token）的后半段会被直接裁掉。
2. **语义稀释**：把二十个不相关段落压缩进一条向量，每个主题都被平均稀释，具体问题反而匹配不上。

好的分块策略会把文档切成语义聚焦、上下文自洽的片段，同时保住标题和结构信息。

## 1. 常见分块策略选型

| 策略 | 建议块长 | 重叠窗口 | 适用场景 |
|---|---|---|---|
| **按结构切分（Markdown / HTML 标题）** | 250～600 tokens | 0～50 tokens | 技术文档、知识库、API 手册（推荐默认） |
| **递归按段落/句子切分** | 300～512 tokens | 50～80 tokens | 纯文本文章、工单记录、访谈逐字稿 |
| **父子块（小块索引、大块召回）** | 索引块 150～250 tokens，返回 800-token 父块 | 30 tokens | 对召回精度和 LLM 完整上下文同时要求高的 RAG |

## 2. 按标题结构分块并注入上下文（VJet 实战）

最常见的踩坑是切完段落后把小标题丢了，导致块里出现「这个参数」「它」却不知道指代谁。给每个分块头部拼上文档标题和小节标题（`标题\n\n正文`），能显著提升检索命中率：

```python
import re
from dataclasses import dataclass
from vjet import EmbeddingEngine

@dataclass
class Chunk:
    doc_id: str
    heading: str
    text: str

def chunk_markdown(doc_id: str, markdown: str, max_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    sections = re.split(r"(?m)^(?=#{1,3}\s)", markdown.strip())
    chunks: list[Chunk] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].lstrip("#").strip() if lines[0].startswith("#") else doc_id
        body = "\n".join(lines[1:]).strip() if lines[0].startswith("#") else sec
        start = 0
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunks.append(Chunk(doc_id=doc_id, heading=heading, text=f"{heading}\n\n{piece}"))
            if start + max_chars >= len(body):
                break
            start += max_chars - overlap
    return chunks

sample_md = """
# VJet 服务部署指南

## 鉴权配置
启动 vjet serve 时传入 --api-key，即可为 /v1/embeddings 和 /v1/rerank 开启 Bearer 鉴权。

## 批处理与显存控制
使用 --max-batch-tokens 限制单批总 token 数，在长文本请求下稳定控制激活显存峰值。
"""

chunks = chunk_markdown("serving-guide", sample_md, max_chars=240, overlap=40)
with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    vecs = eng.encode([c.text for c in chunks], batch_size=32, max_length=512, return_tensors="np")

print("分块数量:", len(chunks), "向量形状:", vecs.shape)
for i, c in enumerate(chunks):
    print(f"[{i}] 标题={c.heading!r} 字符数={len(c.text)}")
```

**输入与输出**：
- **输入**：原始 Markdown 文本、`max_chars`（目标块长）与 `overlap`（超长段落的滑动重叠字符数）。
- **输出**：带标题元数据的 `list[Chunk]`，以及形状为 `(len(chunks), dim)` 的 L2 归一化 `np.ndarray`。

示例输出：

```text
分块数量: 2 向量形状: (2, 1024)
[0] 标题='鉴权配置' 字符数=56
[1] 标题='批处理与显存控制' 字符数=58
```

## 3. 为什么长短不一的分块在 VJet 上依然跑得快？

真实文档切出来的块长度差异极大（短小节可能 40 token，长段落 480 token）。普通填充推理会把整批都补齐到 480 token，把大量 GPU 算力浪费在无效 padding 上。

VJet 的无填充打包 `varlen_attn` 会把真实 token 紧凑拼接（回退路径也默认按长度排序分批），因此长短块混编不会拖垮入库吞吐。

## 4. 入库前的四条实用检查

- **尽量别把表格和代码块拦腰切断**：表格一旦被切开，表头和数值失去对应关系，检索和生成都会失真。
- **按语言估算 token 与 `max_length`**：中文约 1 字 ≈ 0.6～1.0 token，英文约 1 词 ≈ 1.3 token，留出余量避免被静默截断。
- **保留 `doc_id`、小节标题与原文位置**：写入向量库 payload，后续更新文档才能精准删旧插新，RAG 也能引用准确出处。

下一讲：[稠密与稀疏向量推理](./embeddings.md)，或直接进入 [向量压缩：Matryoshka 与量化漏斗](./compression.md)。
