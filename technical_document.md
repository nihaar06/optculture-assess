# Shop-the-Look: Visual Product Discovery
## Technical Document

---

### 1. Overall Approach

The system implements a **"Shop-the-Look"** visual product discovery pipeline that identifies fashion products in scene (inspiration) images and maps them to products in a catalog. The approach is built on three core principles:

1. **Visual Similarity via CLIP Embeddings** — We leverage OpenAI's CLIP (Contrastive Language-Image Pretraining) model to generate rich visual embeddings for both scene images and catalog products, encoding them into a shared 512-dimensional feature space.

2. **Efficient Retrieval via FAISS** — Pre-computed catalog embeddings are indexed using Facebook's FAISS (Facebook AI Similarity Search) library for sub-millisecond nearest-neighbour retrieval at scale.

3. **Category-Aware Reranking** — A zero-shot classification layer using CLIP's text encoder identifies fashion categories (shoes, tops, dresses, etc.) and boosts matches where the product category aligns with the dominant category in the scene.

**Pipeline Flow:**
```
Scene Image → CLIP Encode → FAISS Search → Category Rerank → Explanation Generation → Results
```

---

### 2. Model Architecture and Methodology

**Base Model: CLIP ViT-B/32**

| Parameter         | Value                    |
|-------------------|--------------------------|
| Architecture      | Vision Transformer (ViT) |
| Patch Size        | 32×32 pixels             |
| Input Resolution  | 224×224 pixels           |
| Embedding Dim     | 512                      |
| Parameters        | ~150M                    |
| Pre-training Data | 400M image-text pairs    |

**Why CLIP ViT-B/32:**
- Best accuracy-to-compute ratio for CPU-only inference
- Zero-shot transfer — no fine-tuning required for fashion domain
- Dual encoder architecture enables both visual search and text-based attribute classification
- Robust to domain shift between product (studio) and scene (real-world) images

**Embedding Process:**
1. Images are resized and normalized using CLIP's standard preprocessing (center crop to 224×224, ImageNet normalization)
2. The Vision Transformer encodes each image into a 512-dimensional vector
3. All vectors are L2-normalized to unit length, enabling cosine similarity via inner product

---

### 3. Product Representation Strategy

**Catalog Indexing:**
- Each catalog product image is embedded independently using CLIP ViT-B/32
- Embeddings are L2-normalized and stored as float32 vectors
- The complete representation for 1,000 products occupies ~2MB (1000 × 512 × 4 bytes)

**Index Structure: FAISS IndexFlatIP**
- Uses flat (brute-force) inner product search
- On L2-normalized vectors, inner product equals cosine similarity
- Exact search guarantees — no approximation error
- Suitable for catalog sizes up to ~100K products; for larger catalogs, IVF or HNSW indices would be appropriate

**Persistence:**
- `product_embeddings.npy` — Raw embedding matrix (N × 512)
- `product_ids.json` — Ordered list of product hashes
- `faiss.index` — Serialized FAISS index for direct loading

---

### 4. Retrieval and Ranking Methodology

**Stage 1: Visual Similarity Search**
- Scene image is embedded using CLIP → query vector q ∈ ℝ⁵¹²
- FAISS returns top-2K candidates by cosine similarity: `score = q · pᵢ`

**Stage 2: Category-Aware Reranking**
- CLIP zero-shot classification predicts the dominant fashion category in the scene
- Text prompts: `["shoes or footwear", "top or shirt or blouse", "pants or jeans", "dress or gown", "skirt", "jacket or coat", "bag or handbag", "jewelry"]`
- Each candidate product's category is also predicted
- Score adjustment: `boosted_score = score × 1.2` (category match) or `score × 0.8` (mismatch)
- Candidates are re-sorted by boosted score and top-K are returned

**Stage 3: Explanation Generation**
- For each result, CLIP probes both scene and product against attribute text descriptions across 4 dimensions:
  - **Color** (10 labels: red, blue, black, white, etc.)
  - **Style** (8 labels: casual, formal, streetwear, etc.)
  - **Category** (8 labels: top, dress, pants, etc.)
  - **Pattern** (7 labels: solid, striped, floral, etc.)
- Shared attributes (where scene and product agree) form the explanation
- Example: *"This product shares similar color (black), style (casual everyday), and category (top or blouse) with the scene item (similarity: 0.782)."*

---

### 5. Evaluation Methodology

**Dataset Split:**
- Catalog: 50,000 entries (deduplicated to unique products)
- Indexed: 1,000 products (subset for compute efficiency)
- Validation: 330 scene-product pairs across unique scenes

**Metrics:**

| Metric     | Definition                                                    |
|------------|---------------------------------------------------------------|
| Recall@1   | Fraction of GT pairs where the correct product is ranked #1   |
| Recall@5   | Fraction of GT pairs where the correct product is in top-5    |
| Recall@10  | Fraction of GT pairs where the correct product is in top-10   |
| MRR        | Mean Reciprocal Rank — average of 1/rank for GT hits          |

**Exact Match Detection:**
- A prediction is an "exact match" if the ground-truth product appears in the top-K retrieved list
- When no exact match is possible (product not indexed), the system returns the most visually similar alternatives

---

### 6. Limitations and Future Improvements

**Current Limitations:**
1. **Catalog Coverage** — Only 1,000 of ~6,500 unique products are indexed due to CPU compute constraints. Many validation products may not be in the indexed subset.
2. **Single-Product Scenes** — The system treats the entire scene as one query. Multi-product scenes (e.g., a full outfit) retrieve products similar to the overall composition rather than individual items.
3. **No Fine-Tuning** — CLIP is used with its pre-trained weights. Fashion-specific fine-tuning could improve domain performance.
4. **Network Dependency** — Images are fetched from Pinterest CDN at inference time, adding latency and failure risk.
5. **Category Reranking Cost** — Fetching and classifying each candidate product image is expensive; a pre-computed category cache would help.

**Future Improvements:**
1. **Object Detection + Segmentation** — Use YOLO or Segment Anything (SAM) to detect individual fashion items in the scene, then retrieve per-item.
2. **Full Catalog Indexing** — Index all unique products using GPU acceleration or batch processing.
3. **Approximate Nearest Neighbour** — Switch to FAISS IVF+PQ or HNSW for sub-linear search on larger catalogs.
4. **Fine-Tuned Embeddings** — Train a fashion-specific adapter on the validation pairs to learn scene→product mapping.
5. **Image Caching** — Cache fetched images locally to eliminate redundant network calls.
6. **Multi-Modal Search** — Allow text queries ("red evening dress") combined with image search for hybrid retrieval.
7. **Re-ranking with Cross-Attention** — Use a cross-encoder to re-score top candidates with finer-grained attention between scene and product features.
