# 图文多模态推理

`MultiModalEncoder` 基于 `jinaai/jina-embeddings-v4` 将文本与图像映射到同一向量空间，支持 2048 维单向量、原生 128 维多向量，以及推理期按任务动态切换 LoRA。

## 1. 安装依赖

```bash
pip install -e ".[torch,multimodal]"
```

## 2. 跨模态搜索与以图搜图（文搜图 / 图搜文 / 图搜图）

`MultiModalEncoder` 将文本与图像映射到同一个 L2 归一化向量空间，因此**文搜图**、**图搜文**与**以图搜图**全部只需要一次点积计算即可完成。

下面三张示例风景照均采用 `CC BY 2.0` 许可（经 Openverse 获取）：
- `scene-alpine-lake.jpg`：*"Lake Helen"*，作者 [LassenNPS](https://www.flickr.com/photos/61860846@N05/11442975965)
- `scene-ocean-sunset.jpg`：*"Molokai Sunset"*，作者 [James Brennan Molokai Hawaii](https://www.flickr.com/photos/79289037@N02/8675492223)
- `scene-alpine-query.jpg`：*"Lassen in the Spring"*，作者 [LassenNPS](https://www.flickr.com/photos/61860846@N05/8387219107)

| 图库 0：`scene-alpine-lake.jpg` | 图库 1：`scene-ocean-sunset.jpg` | 查询图：`scene-alpine-query.jpg` |
|---|---|---|
| ![蓝天下的雪山与冰封高山湖](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/scene-alpine-lake.jpg) | ![棕榈树剪影背后的金色日落](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/scene-ocean-sunset.jpg) | ![雪山公路与冰封湖泊查询照片](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/scene-alpine-query.jpg) |

### 2.1 文搜图（跨模态检索）

```python
import numpy as np
from PIL import Image
from vjet import MultiModalEncoder

gallery = [
    Image.open("scene-alpine-lake.jpg").convert("RGB"),
    Image.open("scene-ocean-sunset.jpg").convert("RGB"),
]

with MultiModalEncoder(
    "jinaai/jina-embeddings-v4",
    device="cuda",
    dtype="bfloat16",
    task="retrieval",
) as mm:
    # 可选 truncate_dim 按 Matryoshka 维度截断（如 512 或 1024）
    q_vecs = np.asarray(
        mm.encode_text(
            [
                "蓝天下的雪山、松林与冰封高山湖",
                "热带棕榈树剪影背后的金色日落",
            ],
            truncate_dim=512,
        )
    )
    gallery_vecs = np.asarray(mm.encode_images(gallery, truncate_dim=512))

    # 文搜图相似度矩阵（查询 x 图库）
    t2i = q_vecs @ gallery_vecs.T
    print("查询形状:", q_vecs.shape, "图库形状:", gallery_vecs.shape)
    print("文搜图矩阵:", np.round(t2i, 4).tolist())
```

**输入与输出**：
- **输入**：`encode_text(texts, *, task=None, normalize=True, output_dimension=None, batch_size=8, multi_vector=False)`（同时兼容旧别名 `truncate_dim`）；`encode_images(images, ...)` 接收 `PIL.Image.Image` 列表。
- **输出**：单向量模式返回形状 `(N, output_dimension 或 2048)` 的 `list[list[float]]`；`multi_vector=True` 返回形状 `(N, num_tokens_i, 128)` 的三维列表。
- **能力自省**：运行时可通过 `mm.capabilities`（如 `mm.capabilities.task_lora`、`mm.capabilities.supported_tasks`）查询当前模型是否支持任务 LoRA 等特化扩展。

示例输出：

```text
查询形状: (2, 512) 图库形状: (2, 512)
文搜图矩阵: [[0.6914, 0.1428], [0.1185, 0.7241]]
```

### 2.2 图搜文（跨模态打标签与描述匹配）

反过来拿一张图片去匹配候选文本标签、标题或文档段落：

```python
    captions = [
        "雪山、松林与冰封高山湖",
        "热带棕榈树剪影与金色海滨日落",
        "机房服务器机柜与光纤跳线",
    ]
    cap_vecs = np.asarray(mm.encode_text(captions, truncate_dim=512))

    # 用图库 1（scene-ocean-sunset.jpg）匹配候选描述
    i2t_scores = gallery_vecs[1] @ cap_vecs.T
    best_idx = int(np.argmax(i2t_scores))
    print("图搜文得分:", np.round(i2t_scores, 4).tolist())
    print("最匹配描述:", captions[best_idx])
```

示例输出：

```text
图搜文得分: [0.1428, 0.7241, 0.0892]
最匹配描述: 热带棕榈树剪影与金色海滨日落
```

### 2.3 以图搜图（视觉相似图召回）

直接传入一张查询照片（`scene-alpine-query.jpg`），从图库中找出画面与场景最接近的照片：

```python
    query_photo = Image.open("scene-alpine-query.jpg").convert("RGB")
    q_img_vec = np.asarray(mm.encode_images([query_photo], truncate_dim=512))[0]

    i2i_scores = gallery_vecs @ q_img_vec
    print("以图搜图得分:", [round(float(s), 4) for s in i2i_scores])
```

示例输出：

```text
以图搜图得分: [0.8436, 0.1672]
```

## 3. 视觉文档检索（PDF 页面与公式）

在真实文档检索场景里，PDF 页面往往混排正文、版式与公式，直接做视觉文档编码可以绕开复杂的 OCR 清洗。下面两张示例页面来自公开的 [ViDoRe 多模态检索基准](https://huggingface.co/datasets/vidore/syntheticDocQA_artificial_intelligence_test)（`vidore-doc-1.jpg` 是产品手册页，`vidore-doc-2.jpg` 是 AI 教材中关于决策论与期望效用的章节页）：

| `vidore-doc-1.jpg`（产品手册页） | `vidore-doc-2.jpg`（AI 教材：Making Simple Decisions） |
|---|---|
| ![Vicon Nexus 产品手册示例页](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/vidore-doc-1.jpg) | ![Chapter 16 Making Simple Decisions 示例页](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/vidore-doc-2.jpg) |

把文本查询与页面图像编码到同一归一化空间，直接点积即可排序：

```python
images = [
    Image.open("vidore-doc-1.jpg").convert("RGB"),
    Image.open("vidore-doc-2.jpg").convert("RGB"),
]

with MultiModalEncoder(
    "jinaai/jina-embeddings-v4",
    device="cuda",
    dtype="bfloat16",
    task="retrieval",
) as mm:
    q_vec = np.asarray(
        mm.encode_text(["expected utility and making simple decisions"], truncate_dim=512)
    )
    img_vecs = np.asarray(mm.encode_images(images, truncate_dim=512))

scores = img_vecs @ q_vec[0]
print("文档页检索得分:", [round(float(s), 4) for s in scores])
```

示例输出：

```text
文档页检索得分: [0.2148, 0.7036]
```

## 4. 原生 128 维多向量（`multi_vector=True`）

面对 PDF 页面、统计图表、界面截图等高信息密度图片，开启 `multi_vector=True` 生成原生 128 维 patch/token 多向量，配合 MaxSim 做细粒度对齐：

```python
text_multi = mm.encode_text(["吞吐量对比表"], multi_vector=True)
img_multi = mm.encode_images(images, multi_vector=True)
```

## 5. 推理期动态切换任务 LoRA（模型特化能力）

针对内置多任务 LoRA 适配器的模型（如 `jina-embeddings-v4`，可通过 `mm.capabilities.task_lora` 与 `mm.capabilities.supported_tasks` 查询支持范围），无需重新加载主干权重，每次调用可按任务切换 `"retrieval"`、`"text-matching"` 或 `"code"`：

```python
retrieval_vecs = mm.encode_text(["查找系统设计文档"], task="retrieval")
code_vecs = mm.encode_text(["def encode_hybrid(): ..."], task="code")
pair_vecs = mm.encode_text(["语义相似度匹配"], task="text-matching")
```

## 6. 通过 HTTP 提供多模态服务

给 `vjet serve` 传入 `--multimodal-model`，即可通过 `/embed` 接收图像输入：

```bash
vjet serve --model ./bge-m3 --multimodal-model jinaai/jina-embeddings-v4 --port 8000
```
