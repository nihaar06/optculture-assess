# Shop-the-Look: Visual Product Discovery

An AI-powered visual search engine designed to identify fashion products in a scene image and map them to the closest matching products available in a provided catalog. 

This repository implements a production-ready end-to-end pipeline covering offline product indexing, robust evaluation, and an interactive industry-standard Streamlit frontend.

---

## Screenshots
<img width="1920" height="923" alt="image" src="https://github.com/user-attachments/assets/7fac6ba1-9162-4084-850d-34b845fbd41f" />
<img width="1920" height="919" alt="image" src="https://github.com/user-attachments/assets/86074441-d5f4-4afc-97ef-04571f20e494" />
<img width="1920" height="924" alt="image" src="https://github.com/user-attachments/assets/68c2100e-a9cc-4161-8790-1983cea352d9" />
<img width="1900" height="893" alt="image" src="https://github.com/user-attachments/assets/7e0df2fd-c54a-468e-9114-14110e38f9c9" />
<img width="1920" height="918" alt="image" src="https://github.com/user-attachments/assets/d6803fa8-20ec-41aa-954e-deb472a76ba1" />

---

## Architecture & Methodology

The system operates on three core pillars to achieve real-time, highly accurate fashion product discovery without requiring expensive domain-specific model fine-tuning.

### 1. Object Detection (YOLOv8n)
Real-world scene images are messy and contain backgrounds, multiple people, and overlapping accessories. When users want to "shop a look," they are looking for specific garments (a bag, a dress, a pair of shoes), not the background.
*   **Model:** `YOLOv8 Nano` (pre-trained on COCO).
*   **Why:** It is extremely fast (~50-100ms on CPU) and detects specific apparel categories (person, tie, backpack, handbag, suitcase). In the Streamlit web application, the system automatically extracts bounding boxes of these fashion items, querying both the full scene and individual garments against the catalog to significantly boost relevance and filter out visual clutter.

### 2. Visual Embedding & Search (CLIP ViT-B/32 + FAISS)
To find similar items, we project both scene crops and catalog products into a shared latent space.
*   **Model:** OpenAI's `CLIP (ViT-B/32)`.
*   **Why:** Provides an exceptional balance between zero-shot domain transfer and CPU efficiency. While larger models (ViT-L/14) or fashion-specific models (FashionCLIP) exist, standard ViT-B/32 offers rapid inference with a tiny memory footprint. (Note: Dynamic int8 quantization was tested but actually increased latency on standard CPUs, so native FP32 PyTorch inference is used).
*   **Indexing:** Pre-computed normalized catalog vectors are indexed via `FAISS IndexFlatIP`. Since the vectors are L2-normalized, inner-product search is mathematically equivalent to cosine similarity.

### 3. Category-Aware Reranking & Explainability
*   **Zero-Shot Classification:** The scene crops and candidate products are classified into one of 8 fashion categories using CLIP's text encoder (`"shoes or footwear"`, `"top or shirt or blouse"`, etc.).
*   **Reranking:** The initial visual similarity score is boosted (×1.2) if the candidate product's predicted category matches the scene's predicted category, heavily reducing false positives (e.g., retrieving a purse that visually looks like a black shoe).
*   **Explainability:** The system probes both the scene crop and product against text descriptions of Style, Color, and Pattern to generate a human-readable explanation of why the product was recommended.

---

## Dataset

*   **Catalog (`product_catelog.jsonl`):** Contains ~50,000 fashion products. Due to local compute/memory constraints, the baseline pipeline indexes a subset of **1,000 unique products**.
*   **Validation (`validation.jsonl`):** 330 scene-to-product mapping pairs used to establish ground truth.
*   **Images:** All images are hosted on the Pinterest CDN and are fetched dynamically via their 32-character hex hashes. Caching and thread pooling (`ThreadPoolExecutor`) are used heavily to minimize network latency.

---

## File Structure

*   `app.py` — The main Streamlit web application. Features glassmorphism UI, interactive search (via Hash or direct Image Upload), YOLO-based background isolation, and visual result matching.
*   `train.py` — The standalone offline indexing script. Embeds the catalog subset, saves the FAISS index (`faiss.index`) and embeddings matrix (`product_embeddings.npy`), and runs the baseline validation evaluation.
*   `technical_document.md` — Detailed breakdown of technical design choices and metric definitions.
*   `requirements.txt` — Python dependencies needed to run the application.

---

## Usage

**1. Generate Embeddings & Index (Offline)**
```bash
python train.py --limit 1000
```
This generates `faiss.index`, `product_ids.json`, and `product_embeddings.npy`.

**2. Run the Web Application**
```bash
streamlit run app.py
```
*   You can test it by inputting a scene hash (e.g., `cdab9160072dd1800038227960ff6467`).
*   Or by uploading a scene image. The system uses YOLO behind the scenes to detect and isolate clothes within the image, filtering out background noise and aggregating the best matches into a single, unified list of recommendations.

---

## Future Improvements

*   **Shift to FashionCLIP:** Re-indexing the catalog using `patrickjohncyh/fashion-clip` would significantly improve accuracy with minimal changes to the pipeline.
*   **Full Catalog Scaling:** Switch the FAISS index from `IndexFlatIP` to `IndexIVFPQ` or `IndexHNSW` to support the full 50,000 product catalog with sub-millisecond sub-linear search.
