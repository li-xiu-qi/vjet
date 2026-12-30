# 检索系统离线评测（Recall@K / MRR / NDCG）

改分块大小、把 `bge-m3` 换成 `Qwen3-Embedding`、把维度截到 512 维，或者决定要不要加一层重排器，绝不应该靠肉眼试两条提问拍脑袋。

只要从真实业务里攒 **30～100 条 `(查询, 正确答案文档下标)`** 标注样本，几秒钟就能用三项标准指标量化对比每种检索方案的真实提升。

## 1. 最核心的三项指标

| 指标 | 衡量什么 | 优先用在哪一步 |
|---|---|---|
| **Recall@K** | 正确答案出现在前 K 条结果里的比例 | **第一阶段粗排召回**（如果前 20 条都没捞进来，后面的重排器与大模型根本看不到） |
| **MRR@K**（平均倒数排名） | **第一条**正确答案排在第几名（`1/1`、`1/2`、`1/3`...） | 单答案 FAQ、错误码排查、精准文档查找 |
| **NDCG@K** | 综合考量**多条**相关文档的排序位置与折损 | 需要把多段证据一起喂给大模型的复杂 RAG |

## 2. 完整 VJet 离线评测脚本（纯稠密 vs 混合召回 vs 加重排）

下面这段独立脚本会在同一份评测集上横向对比 **纯稠密**、**稠密+稀疏 RRF** 与 **混合召回+交叉编码器精排** 的 `Recall@3`、`MRR@3` 与 `NDCG@3`：

```python
import math
import numpy as np
from vjet import CrossEncoderReranker, EmbeddingEngine
from vjet.sparse import sparse_dot

corpus = [
    "错误码 E-4012：连接上游网关时发生 TLS 握手超时。",
    "VJet 在 CUDA 上用无填充打包 varlen_attn 消除计算浪费。",
    "对 Qwen3-Embedding 开启 output_dimension=512 可将向量库内存减半。",
    "启动 vjet serve --api-key 可开启恒定时间比对的 Bearer 鉴权。",
    "导出 ONNX 时开启 quantize_int8=True 可在无 PyTorch 的纯 CPU 上部署。",
]

# 标准评测集：(查询文本, 相关文档下标集合)
eval_set = [
    ("报错 E-4012 TLS 超时怎么排查？", {0}),
    ("怎么把向量数据库的内存占用减半？", {2}),
    ("不装 PyTorch 在纯 CPU 机器上怎么跑 VJet？", {4}),
    ("怎么给 /v1/embeddings 接口加 API Key 保护？", {3}),
]

def evaluate_rankings(rankings: list[list[int]], gold: list[set[int]], k: int = 3) -> dict[str, float]:
    recalls, mrrs, ndcgs = [], [], []
    for pred, rel in zip(rankings, gold):
        top = pred[:k]
        hits = [1 if idx in rel else 0 for idx in top]
        recalls.append(sum(hits) / len(rel))
        mrrs.append(next((1.0 / (r + 1) for r, h in enumerate(hits) if h), 0.0))
        dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(rel), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"MRR@{k}": round(float(np.mean(mrrs)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
    }

queries = [q for q, _ in eval_set]
gold = [rel for _, rel in eval_set]

with EmbeddingEngine("BAAI/bge-m3", device="cuda", dtype="float16", local_files_only=False) as eng:
    d_h = eng.encode_hybrid(corpus, dense=True, sparse=True, return_tensors="np")
    q_h = eng.encode_hybrid(queries, query=True, dense=True, sparse=True, return_tensors="np")

# 方案 A：纯稠密检索
dense_rankings = [
    (d_h["dense"] @ q_h["dense"][qi]).argsort()[::-1].tolist()
    for qi in range(len(queries))
]

# 方案 B：稠密 + 稀疏 RRF 混合召回
hybrid_rankings = []
for qi in range(len(queries)):
    d_ord = dense_rankings[qi]
    sp_scores = [sparse_dot(q_h["sparse"][qi], sp) for sp in d_h["sparse"]]
    s_ord = sorted(range(len(corpus)), key=lambda i: sp_scores[i], reverse=True)
    rrf: dict[int, float] = {}
    for r, idx in enumerate(d_ord):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + r)
    for r, idx in enumerate(s_ord):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + r)
    hybrid_rankings.append([idx for idx, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)])

# 方案 C：混合召回 Top-5 + 交叉编码器精排
rerank_rankings = []
with CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="cuda", local_files_only=False) as rr:
    for qi, q in enumerate(queries):
        cand_ids = hybrid_rankings[qi][:5]
        ranked = rr.rank(q, [corpus[i] for i in cand_ids])
        rerank_rankings.append([cand_ids[item["index"]] for item in ranked])

for name, rk in [
    ("纯稠密 Dense", dense_rankings),
    ("稠密+稀疏 RRF", hybrid_rankings),
    ("混合召回+重排", rerank_rankings),
]:
    print(f"{name:14s} ->", evaluate_rankings(rk, gold, k=3))
```

**输入与输出**：
- **输入**：`corpus`（`list[str]`）与标注评测集 `eval_set`（`list[(query, set[int])]`）。
- **输出**：每种检索管线的 `Recall@3`、`MRR@3` 与 `NDCG@3` 字典（取值区间 `[0.0, 1.0]`，越高越好）。

示例输出：

```text
纯稠密 Dense     -> {'Recall@3': 0.75, 'MRR@3': 0.625, 'NDCG@3': 0.6577}
稠密+稀疏 RRF    -> {'Recall@3': 1.0, 'MRR@3': 0.875, 'NDCG@3': 0.9077}
混合召回+重排     -> {'Recall@3': 1.0, 'MRR@3': 1.0, 'NDCG@3': 1.0}
```

## 3. 30 分钟搭出贴合业务的评测集

- **直接从真实日志抽题**：从搜索日志或客服工单里挑 50～100 条高频或曾答错的真实提问，不要自己编语法工整的教科书问句。
- **刻意放进难例**：错误码、缩写、带否定词的提问（「不装 PyTorch」）、中英混查最容易立刻拉出纯稠密与混合+重排的真实差距。
- **每次调优必重跑**：只要动了分块规则、模型权重、`output_dimension` 或重排器参数，就把这份评测脚本跑一遍留档。

下一步：结合 [基于 VJet 组合构建 RAG](./rag.md) 与 [实战教程](./tutorials.md) 将评测闭环落到完整应用。
