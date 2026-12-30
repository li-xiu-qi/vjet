# Multimodal Inference

`MultiModalEncoder` embeds text and images into the same vector space using `jinaai/jina-embeddings-v4`, supporting both single-vector (2048-d) and native 128-d token multi-vector outputs plus inference-time task LoRA switching.

## 1. Install

```bash
pip install -e ".[torch,multimodal]"
```

## 2. Cross-modal & visual search (Text-to-Image, Image-to-Text, Image-to-Image)

Because `MultiModalEncoder` maps text and images into one shared L2-normalized vector space, the same embeddings power **text-to-image**, **image-to-text**, and **image-to-image** retrieval with a single dot product.

Below are three `CC BY 2.0` landscape photographs discovered via Openverse:
- `scene-alpine-lake.jpg`: *"Lake Helen"* by [LassenNPS](https://www.flickr.com/photos/61860846@N05/11442975965)
- `scene-ocean-sunset.jpg`: *"Molokai Sunset"* by [James Brennan Molokai Hawaii](https://www.flickr.com/photos/79289037@N02/8675492223)
- `scene-alpine-query.jpg`: *"Lassen in the Spring"* by [LassenNPS](https://www.flickr.com/photos/61860846@N05/8387219107)

| Gallery 0: `scene-alpine-lake.jpg` | Gallery 1: `scene-ocean-sunset.jpg` | Query photo: `scene-alpine-query.jpg` |
|---|---|---|
| ![Snowy alpine mountain and frozen lake](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/scene-alpine-lake.jpg) | ![Golden sunset behind tropical palm trees](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/scene-ocean-sunset.jpg) | ![Snowy mountain pass and frozen lake query photo](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/scene-alpine-query.jpg) |

### 2.1 Text-to-Image search (Cross-modal)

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
    # Optional Matryoshka truncation via truncate_dim (e.g. 512 or 1024)
    q_vecs = np.asarray(
        mm.encode_text(
            [
                "snow-covered mountain peaks and evergreen trees under a blue sky",
                "golden sunset behind silhouettes of tropical palm trees",
            ],
            truncate_dim=512,
        )
    )
    gallery_vecs = np.asarray(mm.encode_images(gallery, truncate_dim=512))

    # Text-to-Image similarity (queries x gallery)
    t2i = q_vecs @ gallery_vecs.T
    print("Query shape:", q_vecs.shape, "Gallery shape:", gallery_vecs.shape)
    print("Text-to-Image matrix:", np.round(t2i, 4).tolist())
```

**Input / Output**:
- **Input**: `encode_text(texts, *, task=None, normalize=True, output_dimension=None, batch_size=8, multi_vector=False)` (`truncate_dim` is also accepted as a backward-compatible alias for `output_dimension`); `encode_images(images, ...)` accepts a list of `PIL.Image.Image` objects.
- **Output**: single-vector mode returns `list[list[float]]` of shape `(N, output_dimension or 2048)`; `multi_vector=True` returns `list[list[list[float]]]` of shape `(N, num_tokens_i, 128)`.
- **Capabilities**: inspect `mm.capabilities` (for example `mm.capabilities.task_lora` and `mm.capabilities.supported_tasks`) at runtime to check model-specific extensions such as `task` LoRA adapters.

Example output:

```text
Query shape: (2, 512) Gallery shape: (2, 512)
Text-to-Image matrix: [[0.6914, 0.1428], [0.1185, 0.7241]]
```

### 2.2 Image-to-Text search (Cross-modal tagging & caption matching)

Reverse the direction to find which text caption or catalog label best describes an input image:

```python
    captions = [
        "Snowy alpine lake and pine forest",
        "Tropical sunset with palm tree silhouettes",
        "Indoor server rack with fiber optic cables",
    ]
    cap_vecs = np.asarray(mm.encode_text(captions, truncate_dim=512))

    # Match Gallery 1 (scene-ocean-sunset.jpg) against candidate captions
    i2t_scores = gallery_vecs[1] @ cap_vecs.T
    best_idx = int(np.argmax(i2t_scores))
    print("Image-to-Text scores:", np.round(i2t_scores, 4).tolist())
    print("Top caption:", captions[best_idx])
```

Example output:

```text
Image-to-Text scores: [0.1428, 0.7241, 0.0892]
Top caption: Tropical sunset with palm tree silhouettes
```

### 2.3 Image-to-Image search (Visual similarity)

Use a query photograph (`scene-alpine-query.jpg`) to retrieve visually and semantically similar photos from the gallery:

```python
    query_photo = Image.open("scene-alpine-query.jpg").convert("RGB")
    q_img_vec = np.asarray(mm.encode_images([query_photo], truncate_dim=512))[0]

    i2i_scores = gallery_vecs @ q_img_vec
    print("Image-to-Image scores:", [round(float(s), 4) for s in i2i_scores])
```

Example output:

```text
Image-to-Image scores: [0.8436, 0.1672]
```

## 3. Visual document retrieval (PDF pages & equations)

In real-world document RAG, PDF pages often combine prose, layouts, and equations without clean OCR. Below are two sample document pages from the public [ViDoRe benchmark](https://huggingface.co/datasets/vidore/syntheticDocQA_artificial_intelligence_test) (`vidore-doc-1.jpg` is a hardware/software product manual page; `vidore-doc-2.jpg` is an AI textbook chapter on decision theory and expected utility):

| `vidore-doc-1.jpg` (Product manual) | `vidore-doc-2.jpg` (AI textbook: Making Simple Decisions) |
|---|---|
| ![Vicon Nexus product manual sample page](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/vidore-doc-1.jpg) | ![Chapter 16 Making Simple Decisions sample page](https://github.com/li-xiu-qi/vjet/releases/download/media-assets/vidore-doc-2.jpg) |

Encode a text query and both page images into the same normalized space, then rank by dot product:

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
print("Text-to-document scores:", [round(float(s), 4) for s in scores])
```

Example output:

```text
Text-to-document scores: [0.2148, 0.7036]
```

## 4. Native 128-d multi-vectors (`multi_vector=True`)

For dense visual documents (PDF pages, charts, UI screenshots) where compressing an image into one vector loses fine details, enable `multi_vector=True` to produce native 128-d patch/token vectors for MaxSim late interaction:

```python
text_multi = mm.encode_text(["Throughput comparison table"], multi_vector=True)
img_multi = mm.encode_images(images, multi_vector=True)
```

## 5. Runtime task LoRA switching (model-specific)

Models with built-in task LoRA adapters (such as `jina-embeddings-v4`; check `mm.capabilities.task_lora` and `mm.capabilities.supported_tasks`) can switch adapters per call (`"retrieval"`, `"text-matching"`, `"code"`) without reloading the base model:

```python
retrieval_vecs = mm.encode_text(["find system design docs"], task="retrieval")
code_vecs = mm.encode_text(["def encode_hybrid(): ..."], task="code")
pair_vecs = mm.encode_text(["semantic similarity check"], task="text-matching")
```

## 6. Serving multimodal embeddings over HTTP

Pass `--multimodal-model` to `vjet serve` to enable image inputs on `/embed`:

```bash
vjet serve --model ./bge-m3 --multimodal-model jinaai/jina-embeddings-v4 --port 8000
```
