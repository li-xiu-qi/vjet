# ColBERT 多向量推理

单向量嵌入会把整段话压缩成一条向量；**ColBERT 延迟交互（Late Interaction）** 为每个 token 保留一条向量，打分时通过 **MaxSim**（对每个查询 token 找出文档里最匹配的那个 token 取最大相似度，再求和）完成细粒度匹配，在接近交叉编码器精度的同时大幅降低在线推理开销。

![ColBERT 延迟交互与 MaxSim 细粒度打分](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/colbert-maxsim-zh.png)

## 1. 编码 Token 级多向量与 MaxSim 打分（`encode_colbert`）

在带 ColBERT 投影头的模型（如含 `colbert_linear.pt` 的 `BAAI/bge-m3`）上，用 `encode_colbert` 编码，并用 `vjet.colbert.maxsim_score` / `maxsim_scores` 打分：

```python
from vjet import EmbeddingEngine
from vjet.colbert import maxsim_score, maxsim_scores

docs = [
    "VJet 在 CUDA 上用无填充打包 varlen_attn 和融合 Triton 算子加速推理。",
    "酸面团发酵取决于温度、含水率与面粉蛋白质含量。",
]
queries = ["VJet 在 CUDA 上是怎么加速注意力的？"]

with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    q_vecs = eng.encode_colbert(queries, query=True, return_tensors="pt")
    d_vecs = eng.encode_colbert(docs, return_tensors="pt")

# 单对打分
print("查询 token 形状:", tuple(q_vecs[0].shape), "文档 0 形状:", tuple(d_vecs[0].shape))
print("Pair 0 MaxSim:", round(maxsim_score(q_vecs[0], d_vecs[0]), 4))

# 批量查询 x 文档得分矩阵
matrix = maxsim_scores(q_vecs, d_vecs)
print("得分矩阵:", [[round(x, 4) for x in row] for row in matrix])
```

**输入与输出**：
- **输入**：`texts`（`str | Sequence[str]`），`query`（`bool`），`return_tensors="pt" | "np" | None`。
- **输出**：`encode_colbert` 返回 `list[Tensor]`（或 `list[np.ndarray]`），每条文本对应一个 `(num_tokens_i, dim)` 二维矩阵；`maxsim_score` 返回单个 `float`，`maxsim_scores` 返回 `len(qs) x len(ds)` 的二维列表。

示例输出：

```text
查询 token 形状: (11, 1024) 文档 0 形状: (18, 1024)
Pair 0 MaxSim: 0.7842
得分矩阵: [[0.7842, 0.2914]]
```

直接送入 `maxsim_score` 时传 `return_tensors="pt"`；如果要把多向量写入向量库（如 Qdrant 或 Milvus），传 `return_tensors="np"`。

## 2. 一次前向同时出三路（`dense + sparse + colbert`）

需要同时做快速单向量召回和 ColBERT 精排时，`encode_hybrid` 让三路输出共享同一次骨干前向：

```python
with EmbeddingEngine(
    "BAAI/bge-m3",
    device="cuda",
    dtype="float16",
    local_files_only=False,
) as eng:
    h = eng.encode_hybrid(
        docs,
        dense=True,
        sparse=True,
        colbert=True,
        return_tensors="np",
    )
# h["dense"]:   np.ndarray (N, 1024)
# h["sparse"]:  list[dict[int, float]]
# h["colbert"]: list[np.ndarray]，每项形状 (tokens_i, 1024)
```

在 NVIDIA GB10 上，`encode_hybrid(..., return_tensors="np")` 吞吐达 **365.5 texts/s**（比返回 Python 列表快 `2.22x`），一次前向拿齐全部三路特征。

## 3. 通过 HTTP 与 CLI 提供 ColBERT 推理

启动 `vjet serve` 时加上 `--colbert` 加载投影头：

```bash
vjet serve --model ./bge-m3 --colbert --port 8000 --local-files-only
```

用内置客户端 `EmbeddingClient.encode_colbert` 或直接请求 `POST /embed`（带 `{"colbert": true}`）：

```python
from vjet import EmbeddingClient

with EmbeddingClient("http://127.0.0.1:8000") as client:
    multi_vecs = client.encode_colbert(["你好世界"], query=True)
```

也可以直接在命令行调用：

```bash
vjet encode --model ./bge-m3 --colbert --text "你好世界" --device cpu --local-files-only
```

命令行 JSON 示例输出（向量已截断展示）：

```json
{
  "model": "./bge-m3",
  "backend": "torch",
  "query": false,
  "sparse": false,
  "colbert": true,
  "data": [[[0.012, -0.041, "..."], [0.031, 0.019, "..."]]]
}
```

下一步：在 [基于 VJet 组合构建 RAG](./rag.md) 中查看「稠密粗排 + ColBERT MaxSim 重排」单模型无额外显存方案。
