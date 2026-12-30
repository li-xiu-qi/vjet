# 向量压缩：Matryoshka 维度截断与量化漏斗

1 万条 `1024 维 float32` 向量只占 `40 MB` 内存；但一旦扩到 **1000 万条**，光原始向量就要吃掉 **40 GB 内存**（还没算 HNSW 图索引开销）。

工程上压缩向量成本主要靠两条正交手段：**砍维度**（Matryoshka 套娃表示）和**降位宽**（FP16 / INT8 / 1-bit 二值量化），再配合**由粗到精的检索漏斗**把精度捞回来。

![Matryoshka 维度截断与由粗到精检索漏斗](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/matryoshka-funnel-zh.png)

## 1. 1000 万条向量的内存账

| 存储表示 | 单条字节 | 1000 万条内存 | 压缩比 |
|---|---:|---:|---:|
| `1024 维 float32`（基准） | 4,096 B | 40.0 GB | 1x |
| `512 维 float32`（Matryoshka） | 2,048 B | 20.0 GB | 2x |
| `512 维 float16` | 1,024 B | 10.0 GB | 4x |
| `256 维 int8`（标量量化） | 256 B | 2.5 GB | 16x |
| `1024 维 1-bit 二值` | 128 B | 1.25 GB | 32x |

## 2. 在 VJet 中直接做 Matryoshka 截断（`output_dimension`）

经过 Matryoshka 套娃表示训练的模型（如 `Qwen/Qwen3-Embedding-0.6B`、`jinaai/jina-embeddings-v4`）会把最核心的语义信息集中在前几百维。

在 VJet 中传入 `output_dimension`（`MultiModalEncoder` 传 `truncate_dim`），引擎会自动切片并**重新做 L2 归一化**：

```python
import numpy as np
from vjet import EmbeddingEngine

docs = [
    "VJet 支持通过 output_dimension 做 Matryoshka 维度截断。",
    "把向量截断到 512 维或 256 维可以大幅降低向量库内存占用。",
    "手冲咖啡使用 92 度水温焖蒸 30 秒的冲煮技巧。",
]
query = "怎么降低向量库的内存占用？"

with EmbeddingEngine(
    "Qwen/Qwen3-Embedding-0.6B",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    for dim in (1024, 512, 256):
        d_vecs = eng.encode(docs, output_dimension=dim, return_tensors="np")
        q_vec = eng.encode([query], query=True, output_dimension=dim, return_tensors="np")[0]
        scores = np.round(d_vecs @ q_vec, 4).tolist()
        kb = d_vecs.nbytes / 1024
        print(f"dim={dim:4d} | 体积={kb:.2f} KB | 得分={scores}")
```

**输入与输出**：
- **输入**：`EmbeddingEngine.encode()` 传 `output_dimension`（`int | None`）；`MultiModalEncoder` 传 `truncate_dim`。
- **输出**：形状 `(N, output_dimension)`、已重新 L2 归一化的 `float32` `np.ndarray`。

示例输出：

```text
dim=1024 | 体积=12.00 KB | 得分=[0.6842, 0.8519, 0.1124]
dim= 512 | 体积= 6.00 KB | 得分=[0.6791, 0.8463, 0.1180]
dim= 256 | 体积= 3.00 KB | 得分=[0.6685, 0.8340, 0.1294]
```

## 3. 由粗到精检索漏斗：低精度粗排 + 全精度重算

千万级规模下，不必为了省内存硬扛压缩后的精度损失，标准做法是两阶段漏斗：

1. **第一阶段（常驻内存极速粗排）**：内存中只放 `256 维` 或 `INT8` / `1-bit` 紧凑向量，毫秒级捞出 **Top-100** 候选。
2. **第二阶段（磁盘读全精度或重排器精排）**：只对这 100 条候选从磁盘（mmap）读出 `1024 维 fp16` 重算精确相似度，或直接把 Top-20 送入 `CrossEncoderReranker`。

下面演示在 VJet 输出之上用 NumPy 做逐向量 INT8 量化粗排 + 全精度精排：

```python
import numpy as np

# 假设 doc_vecs_fp32 (N, 512) 与 q_vec (512,) 来自 VJet
# 1. 逐向量对称 INT8 量化（体积缩小为 fp32 的 1/4）
scales = np.max(np.abs(doc_vecs_fp32), axis=1, keepdims=True) / 127.0
doc_vecs_int8 = np.clip(np.round(doc_vecs_fp32 / np.maximum(scales, 1e-8)), -127, 127).astype(np.int8)

# 2. 第一阶段 INT8 快速捞出 Top-50
approx_scores = (doc_vecs_int8.astype(np.float32) * scales) @ q_vec
top_50 = np.argsort(approx_scores)[::-1][:50]

# 3. 第二阶段仅对 Top-50 用全精度向量重算
exact_scores = doc_vecs_fp32[top_50] @ q_vec
top_5 = top_50[np.argsort(exact_scores)[::-1][:5]]
```

## 4. 压缩前的两条经验判断

- **先确认模型是否支持 Matryoshka**：`Qwen3-Embedding`、`jina-embeddings-v4`、`nomic-embed` 原生支持截断；未经过 Matryoshka 训练的老模型直接截断会导致精度陡降。
- **用离线评测说话**：压缩前后务必在自己的业务查询集上测一遍 **Recall@10**，不要只看单条样例分（见下一讲）。

下一讲：[检索系统离线评测（Recall@K / MRR / NDCG）](./evaluation.md)。
