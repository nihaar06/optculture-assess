"""
Shop-the-Look: Training & Indexing Pipeline
=============================================
Standalone training script (equivalent to the Jupyter notebook).

Model : CLIP ViT-B/32  (best accuracy/speed trade-off for CPU)
Index : FAISS IndexFlatIP (cosine similarity via L2-normalised vectors)
Catalog: 1000 product images embedded and indexed

Usage:
    python train.py                  # Index 1000 products (default)
    python train.py --limit 2000     # Index 2000 products
    python train.py --force          # Re-build even if cache exists
"""

import os, sys, json, time, random, warnings, argparse
from io import BytesIO
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm
import torch
import clip
import faiss

warnings.filterwarnings("ignore")

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Configuration ────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CATALOG_PATH    = "product_catelog.jsonl"
VALIDATION_PATH = "validation.jsonl"

# Output paths (root-level, matching existing files)
EMBED_CACHE_FILE = Path("product_embeddings.npy")
PRODUCT_IDS_FILE = Path("product_ids.json")
FAISS_INDEX_FILE = Path("faiss.index")

# Hyperparameters
TOP_K       = 10
BATCH_SIZE  = 64
MAX_WORKERS = 8
IMG_TIMEOUT = 5

# ── URL Utilities ────────────────────────────────────────────────────────────
def hash_to_url(sig):
    """Convert a Pinterest image hash to a CDN URL."""
    return f"http://i.pinimg.com/400x/{sig[0:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"


def fetch_image(sig, timeout=IMG_TIMEOUT):
    """Download and return a PIL Image from a Pinterest hash."""
    url = hash_to_url(sig)
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        return Image.open(BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


def fetch_images_parallel(sigs, max_workers=MAX_WORKERS):
    """Download multiple images in parallel. Returns {sig: PIL.Image}."""
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_image, s): s for s in sigs}
        for fut in as_completed(futures):
            s = futures[fut]
            img = fut.result()
            if img is not None:
                results[s] = img
    return results


# ── Dataset Loading ──────────────────────────────────────────────────────────
def load_jsonl(path):
    """Load a JSONL file, skipping malformed lines."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def load_datasets():
    """Load catalog and validation data, print statistics."""
    catalog_raw = load_jsonl(CATALOG_PATH)
    validation  = load_jsonl(VALIDATION_PATH)

    # Deduplicate catalog
    catalog_products = list(dict.fromkeys(r["product"] for r in catalog_raw))

    # Ground-truth map: scene -> [product, ...]
    gt_map = defaultdict(list)
    for v in validation:
        gt_map[v["scene"]].append(v["product"])

    val_products = set(v["product"] for v in validation)
    val_scenes   = set(v["scene"]   for v in validation)
    in_catalog   = val_products & set(catalog_products)

    print("\n" + "=" * 48)
    print("  DATASET STATISTICS")
    print("=" * 48)
    print(f"  Catalog lines       : {len(catalog_raw):>8,}")
    print(f"  Unique products     : {len(catalog_products):>8,}")
    print(f"  Validation pairs    : {len(validation):>8,}")
    print(f"  Val unique products : {len(val_products):>8,}")
    print(f"  Val unique scenes   : {len(val_scenes):>8,}")
    print(f"  Val products in cat : {len(in_catalog):>8,} ({len(in_catalog)/len(val_products)*100:.0f}%)")
    print("=" * 48)

    return catalog_products, validation, gt_map


# ── CLIP Model ───────────────────────────────────────────────────────────────
def load_clip_model():
    """Load CLIP ViT-B/32 — best accuracy/speed for CPU inference."""
    print(f"\nLoading CLIP ViT-B/32 on {DEVICE} ...")
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    print(f"  Input resolution : {model.visual.input_resolution}px")
    print(f"  Embed dimension  : {model.visual.output_dim}")
    return model, preprocess


@torch.no_grad()
def embed_images(model, preprocess, images, batch_size=BATCH_SIZE):
    """Embed a list of PIL images. Returns L2-normalised (N, D) float32 array."""
    if not images:
        return np.empty((0, model.visual.output_dim), dtype=np.float32)
    all_vecs = []
    for i in range(0, len(images), batch_size):
        batch   = images[i:i+batch_size]
        tensors = torch.stack([preprocess(img) for img in batch]).to(DEVICE)
        vecs    = model.encode_image(tensors)
        vecs    = vecs / vecs.norm(dim=-1, keepdim=True)
        all_vecs.append(vecs.cpu().float().numpy())
    return np.vstack(all_vecs)


@torch.no_grad()
def embed_single(model, preprocess, image):
    """Embed one PIL image. Returns shape (D,) float32."""
    t   = preprocess(image).unsqueeze(0).to(DEVICE)
    vec = model.encode_image(t)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.cpu().float().numpy()[0]


# ── Catalog Embedding & FAISS Index ──────────────────────────────────────────
def build_or_load_index(model, preprocess, catalog_products, limit=1000, force=False):
    """
    Build FAISS index from catalog product images.
    Returns (faiss_index, product_id_list, embeddings_matrix).
    """
    subset_catalog = catalog_products[:limit]

    if (not force and
            EMBED_CACHE_FILE.exists() and
            PRODUCT_IDS_FILE.exists() and
            FAISS_INDEX_FILE.exists()):
        print("\nCache found — loading embeddings and FAISS index ...")
        embeddings  = np.load(str(EMBED_CACHE_FILE))
        product_ids = json.loads(PRODUCT_IDS_FILE.read_text())
        index       = faiss.read_index(str(FAISS_INDEX_FILE))
        print(f"  Loaded {len(product_ids):,} products from cache.")
        return index, product_ids, embeddings

    print(f"\nDownloading and embedding {len(subset_catalog):,} product images ...")
    print(f"  (This may take a few minutes on CPU)\n")

    DOWNLOAD_BATCH = 200
    all_embeddings = []
    indexed_ids    = []
    fail_count     = 0

    for start in tqdm(range(0, len(subset_catalog), DOWNLOAD_BATCH), desc="Embedding catalog"):
        batch_sigs  = subset_catalog[start:start+DOWNLOAD_BATCH]
        img_map     = fetch_images_parallel(batch_sigs, max_workers=MAX_WORKERS)
        valid_sigs  = [s for s in batch_sigs if s in img_map]
        valid_imgs  = [img_map[s] for s in valid_sigs]
        fail_count += len(batch_sigs) - len(valid_sigs)
        if not valid_imgs:
            continue

        vecs = embed_images(model, preprocess, valid_imgs, batch_size=BATCH_SIZE)
        all_embeddings.append(vecs)
        indexed_ids.extend(valid_sigs)

    embeddings = np.vstack(all_embeddings).astype(np.float32)
    print(f"\nEmbedded {len(indexed_ids):,} products | Failed: {fail_count:,}")

    # Save cache
    np.save(str(EMBED_CACHE_FILE), embeddings)
    PRODUCT_IDS_FILE.write_text(json.dumps(indexed_ids))

    # Build FAISS index (Inner Product for cosine similarity on normalised vectors)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_FILE))

    print(f"Index saved: {FAISS_INDEX_FILE} ({index.ntotal} vectors, dim={dim})")
    return index, indexed_ids, embeddings


# ── Category-Aware Retrieval ─────────────────────────────────────────────────
CATEGORY_PROBES = [
    "shoes or footwear", "top or shirt or blouse", "pants or jeans",
    "dress or gown", "skirt", "jacket or coat", "bag or handbag", "jewelry"
]


@torch.no_grad()
def get_category_scores(model, preprocess, img):
    """Predict category likelihoods using CLIP zero-shot classification."""
    img_vec = embed_single(model, preprocess, img)
    tokens = clip.tokenize(CATEGORY_PROBES).to(DEVICE)
    text_vecs = model.encode_text(tokens)
    text_vecs = text_vecs / text_vecs.norm(dim=-1, keepdim=True)
    probs = (100.0 * torch.from_numpy(img_vec) @ text_vecs.T.cpu()).softmax(dim=-1)
    return CATEGORY_PROBES[probs.argmax()], probs.numpy()


def retrieve(model, preprocess, faiss_index, product_id_list,
             scene_sig, top_k=TOP_K):
    """Retrieve top-K catalog products for a scene image."""
    img = fetch_image(scene_sig)
    if img is None:
        return []

    # Step 1: Visual similarity via FAISS
    query_vec = embed_single(model, preprocess, img).reshape(1, -1).astype(np.float32)
    scores, indices = faiss_index.search(query_vec, top_k * 2)

    # Step 2: Category-aware reranking
    main_cat, _ = get_category_scores(model, preprocess, img)

    final_results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0:
            continue
        p_id  = product_id_list[idx]
        p_img = fetch_image(p_id)
        p_cat = ""
        if p_img:
            p_cat, _ = get_category_scores(model, preprocess, p_img)

        # Boost if category matches (shape/type priority)
        boosted_score = score * (1.2 if p_cat == main_cat else 0.8)
        final_results.append({"product": p_id, "score": float(boosted_score), "rank": 0})

    # Re-sort and take top K
    final_results = sorted(final_results, key=lambda x: x["score"], reverse=True)[:top_k]
    for i, res in enumerate(final_results, 1):
        res["rank"] = i
    return final_results


def retrieve_batch(model, preprocess, faiss_index, product_id_list,
                   scene_sigs, top_k=TOP_K):
    """Retrieve for multiple scenes. Returns {scene: [results]}."""
    # Simple batch: just embed and search without category reranking for speed
    results = {}
    for sig in scene_sigs:
        img = fetch_image(sig)
        if img is None:
            results[sig] = []
            continue

        query_vec = embed_single(model, preprocess, img).reshape(1, -1).astype(np.float32)
        scores, indices = faiss_index.search(query_vec, top_k)

        scene_results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
            if idx >= 0:
                scene_results.append({
                    "product": product_id_list[idx],
                    "score":   float(score),
                    "rank":    rank,
                })
        results[sig] = scene_results
    return results


# ── Evaluation Metrics ───────────────────────────────────────────────────────
def recall_at_k(gt, preds, k):
    """Fraction of GT (scene, product) pairs where product appears in top-k."""
    hits = total = 0
    for scene, gt_prods in gt.items():
        retrieved = {r["product"] for r in preds.get(scene, [])[:k]}
        for p in gt_prods:
            total += 1
            hits  += p in retrieved
    return hits / total if total > 0 else 0.0


def mean_reciprocal_rank(gt, preds):
    """MRR over all GT (scene, product) pairs."""
    rr_sum = total = 0
    for scene, gt_prods in gt.items():
        retrieved = [r["product"] for r in preds.get(scene, [])]
        for p in gt_prods:
            total += 1
            if p in retrieved:
                rr_sum += 1.0 / (retrieved.index(p) + 1)
    return rr_sum / total if total > 0 else 0.0


def evaluate(gt_map, predictions):
    """Compute and print retrieval metrics."""
    metrics = {
        "Recall@1" : recall_at_k(gt_map, predictions, 1),
        "Recall@5" : recall_at_k(gt_map, predictions, 5),
        "Recall@10": recall_at_k(gt_map, predictions, 10),
        "MRR"      : mean_reciprocal_rank(gt_map, predictions),
    }

    print("\n" + "=" * 48)
    print("       EVALUATION METRICS")
    print("=" * 48)
    for name, val in metrics.items():
        bar = "█" * int(val * 30)
        print(f"  {name:<10} {val*100:6.2f}%  {bar}")
    print("=" * 48)

    return metrics


# ── Submission Generation ────────────────────────────────────────────────────
def generate_submission(validation, gt_map, predictions):
    """Generate submission.json with detailed results."""
    submission = []
    for v in validation:
        scene     = v["scene"]
        gt_prod   = v["product"]
        results   = predictions.get(scene, [])
        retrieved = [r["product"] for r in results]
        is_exact  = gt_prod in retrieved

        submission.append({
            "scene"            : scene,
            "scene_url"        : hash_to_url(scene),
            "ground_truth"     : gt_prod,
            "exact_match_found": is_exact,
            "exact_match_rank" : (retrieved.index(gt_prod) + 1) if is_exact else -1,
            "top1_product"     : results[0]["product"] if results else "",
            "top1_score"       : round(results[0]["score"], 4) if results else 0.0,
            "top5_products"    : [r["product"] for r in results[:5]],
            "top10_products"   : [r["product"] for r in results[:10]],
        })

    with open("submission.json", "w") as f:
        json.dump(submission, f, indent=2)

    print(f"\nsubmission.json saved ({len(submission)} records)")
    return submission


# ── Main Pipeline ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Shop-the-Look Training Pipeline")
    parser.add_argument("--limit", type=int, default=1000,
                        help="Number of catalog products to index (default: 1000)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-build index even if cache exists")
    args = parser.parse_args()

    print("=" * 56)
    print("  SHOP-THE-LOOK: Training & Indexing Pipeline")
    print("=" * 56)
    print(f"  Device     : {DEVICE}")
    print(f"  Limit      : {args.limit} products")
    print(f"  Force build: {args.force}")

    # 1. Load datasets
    catalog_products, validation, gt_map = load_datasets()

    # 2. Load CLIP model
    model, preprocess = load_clip_model()

    # 3. Build or load index
    t0 = time.time()
    faiss_index, product_id_list, embeddings = build_or_load_index(
        model, preprocess, catalog_products,
        limit=args.limit, force=args.force
    )
    print(f"Index ready: {faiss_index.ntotal} products ({time.time()-t0:.1f}s)")

    # 4. Run batch retrieval on validation scenes
    all_scenes  = list(gt_map.keys())
    predictions = {}
    EVAL_BATCH  = 50

    print(f"\nRunning retrieval for {len(all_scenes)} validation scenes ...")
    for start in tqdm(range(0, len(all_scenes), EVAL_BATCH), desc="Evaluating"):
        batch = all_scenes[start:start+EVAL_BATCH]
        predictions.update(
            retrieve_batch(model, preprocess, faiss_index, product_id_list,
                           batch, top_k=TOP_K)
        )

    scenes_fetched = sum(1 for v in predictions.values() if v)
    print(f"Done: {scenes_fetched}/{len(all_scenes)} scenes fetched successfully")

    # 5. Evaluate
    metrics = evaluate(gt_map, predictions)

    # 6. Generate submission
    submission = generate_submission(validation, gt_map, predictions)

    # 7. Final summary
    exact_found = sum(1 for r in submission if r["exact_match_found"])
    rank_dist   = [r["exact_match_rank"] for r in submission if r["exact_match_rank"] > 0]

    print("\n" + "=" * 56)
    print("         FINAL RESULTS SUMMARY")
    print("=" * 56)
    print(f"  Catalog indexed         : {faiss_index.ntotal}")
    print(f"  Validation pairs        : {len(submission)}")
    print(f"  Scenes fetched          : {scenes_fetched}")
    print(f"  Exact match found @10   : {exact_found} ({exact_found/len(submission)*100:.1f}%)")
    for k in [1, 5, 10]:
        val = metrics.get(f"Recall@{k}", 0)
        print(f"  Recall@{k:<2}               : {val*100:.2f}%")
    print(f"  MRR                     : {metrics.get('MRR', 0)*100:.2f}%")
    if rank_dist:
        print(f"  Avg rank of GT hits     : {np.mean(rank_dist):.2f}")
    print("=" * 56)
    print("\n✓ Output files:")
    print(f"  {FAISS_INDEX_FILE}           — FAISS index")
    print(f"  {PRODUCT_IDS_FILE}        — Product ID list")
    print(f"  {EMBED_CACHE_FILE}  — Embedding matrix")
    print(f"  submission.json           — Prediction records")
    print("\n✓ Ready to run:  streamlit run app.py")


if __name__ == "__main__":
    main()
