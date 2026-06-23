"""
Shop-the-Look: Visual Product Discovery
========================================
Industry-ready Streamlit web application.

Features:
  • CLIP ViT-B/32 visual embeddings + FAISS nearest-neighbour retrieval
  • Category-aware reranking with CLIP zero-shot classification
  • Natural-language similarity explanations via CLIP attribute probing
  • Exact vs. similar match detection
  • Sample scene gallery with one-click search
  • Responsive premium dark-mode UI with glassmorphism design

Run:
    streamlit run app.py
"""

import json
import random
import time
import warnings
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import clip
try:
    from ultralytics import YOLO
    DETECTOR = YOLO('yolov8n.pt')
except Exception:
    DETECTOR = None
import faiss
import numpy as np
import requests
import streamlit as st
import torch
from PIL import Image

warnings.filterwarnings("ignore")

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Shop the Look — Visual Product Discovery",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Constants ────────────────────────────────────────────────────────────────
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
IMG_TIMEOUT = 5
TOP_K       = 10

CATEGORY_PROBES = [
    "shoes or footwear", "top or shirt or blouse", "pants or jeans",
    "dress or gown", "skirt", "jacket or coat", "bag or handbag",
    "jewelry or accessories",
]

ATTRIBUTE_PROBES = {
    "Color": [
        "red clothing", "blue clothing", "black clothing",
        "white clothing", "green clothing", "yellow clothing",
        "pink clothing", "grey clothing", "brown clothing",
        "multicolor patterned clothing",
    ],
    "Style": [
        "casual everyday outfit", "formal business outfit",
        "streetwear urban style", "bohemian boho style",
        "minimalist clean style", "sporty athletic outfit",
        "elegant chic outfit", "vintage retro clothing",
    ],
    "Category": [
        "top or blouse or shirt", "dress or gown",
        "pants or trousers or jeans", "skirt",
        "jacket or coat or blazer", "shoes or footwear",
        "bag or handbag or purse", "accessories or jewelry",
    ],
    "Pattern": [
        "solid plain color", "striped pattern",
        "floral pattern", "geometric abstract pattern",
        "checkered plaid pattern", "animal print pattern",
        "tie dye or ombre pattern",
    ],
}

# File paths — check root first, then cache/ directory
def _find_file(name):
    if Path(name).exists():
        return str(Path(name))
    if Path("cache") / name:
        p = Path("cache") / name
        if p.exists():
            return str(p)
    return str(Path(name))

FAISS_INDEX_PATH = _find_file("faiss.index")
PRODUCT_IDS_PATH = _find_file("product_ids.json")
VALIDATION_PATH  = "validation.jsonl"


# ── Custom CSS ───────────────────────────────────────────────────────────────
def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    /* ── Global ────────────────────────────────── */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #12122a 40%, #0d1117 100%);
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* ── Hero Section ──────────────────────────── */
    .hero-container {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
        position: relative;
    }

    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(6,182,212,0.2));
        border: 1px solid rgba(124,58,237,0.3);
        border-radius: 50px;
        padding: 6px 18px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #a78bfa;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }

    .hero-title {
        font-family: 'Outfit', sans-serif;
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #e2e8f0 0%, #7c3aed 40%, #06b6d4 70%, #e2e8f0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.15;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 400;
        margin-top: 0.75rem;
        line-height: 1.6;
    }

    /* ── Glass Panels ──────────────────────────── */
    .glass-panel {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    .glass-panel-accent {
        background: linear-gradient(135deg, rgba(124,58,237,0.08), rgba(6,182,212,0.05));
        backdrop-filter: blur(20px);
        border: 1px solid rgba(124,58,237,0.15);
        border-radius: 16px;
        padding: 1.5rem;
    }

    /* ── Section Headers ───────────────────────── */
    .section-label {
        font-family: 'Outfit', sans-serif;
        font-size: 0.7rem;
        font-weight: 700;
        color: #7c3aed;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    .section-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 0 0 0.3rem;
    }

    .section-desc {
        color: #64748b;
        font-size: 0.85rem;
        margin: 0;
    }

    /* ── Product Cards ─────────────────────────── */
    .product-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 0.85rem;
        transition: all 0.3s ease;
        height: 100%;
    }

    .product-card:hover {
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(124,58,237,0.3);
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(124,58,237,0.1);
    }

    .product-card img {
        border-radius: 10px;
        width: 100%;
        aspect-ratio: 1;
        object-fit: cover;
    }

    .match-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    .badge-exact {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .badge-similar {
        background: rgba(251, 191, 36, 0.12);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.25);
    }

    .score-bar-bg {
        background: rgba(255,255,255,0.06);
        border-radius: 6px;
        height: 6px;
        width: 100%;
        overflow: hidden;
        margin: 6px 0;
    }

    .score-bar-fill {
        height: 100%;
        border-radius: 6px;
        background: linear-gradient(90deg, #7c3aed, #06b6d4);
        transition: width 0.8s ease;
    }

    .explanation-text {
        color: #94a3b8;
        font-size: 0.78rem;
        line-height: 1.5;
        margin-top: 0.5rem;
        padding: 0.5rem;
        background: rgba(255,255,255,0.02);
        border-radius: 8px;
        border-left: 2px solid rgba(124,58,237,0.3);
    }

    .attr-tag {
        display: inline-block;
        background: rgba(124,58,237,0.12);
        color: #a78bfa;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.65rem;
        font-weight: 500;
        margin: 2px;
    }

    /* ── Rank Badge ─────────────────────────────── */
    .rank-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 700;
        color: white;
    }

    .rank-1 { background: linear-gradient(135deg, #f59e0b, #d97706); }
    .rank-2 { background: linear-gradient(135deg, #94a3b8, #64748b); }
    .rank-3 { background: linear-gradient(135deg, #cd7f32, #a0522d); }
    .rank-other { background: rgba(255,255,255,0.1); color: #94a3b8; }

    /* ── Sample Chips ──────────────────────────── */
    .sample-chip {
        display: inline-block;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.72rem;
        color: #94a3b8;
        font-family: 'SF Mono', 'Fira Code', monospace;
        cursor: pointer;
        transition: all 0.2s ease;
    }

    .sample-chip:hover {
        background: rgba(124,58,237,0.15);
        border-color: rgba(124,58,237,0.3);
        color: #a78bfa;
    }

    /* ── Scene Card ─────────────────────────────── */
    .scene-card {
        background: linear-gradient(135deg, rgba(124,58,237,0.1), rgba(6,182,212,0.05));
        border: 1px solid rgba(124,58,237,0.2);
        border-radius: 16px;
        padding: 1rem;
        text-align: center;
    }

    .scene-card img {
        border-radius: 12px;
        max-height: 350px;
        object-fit: contain;
    }

    /* ── Metrics Row ────────────────────────────── */
    .metric-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #7c3aed, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        color: #64748b;
        font-size: 0.75rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }

    /* ── Footer ─────────────────────────────────── */
    .footer-text {
        text-align: center;
        color: #334155;
        font-size: 0.75rem;
        padding: 2rem 0 1rem;
        border-top: 1px solid rgba(255,255,255,0.04);
        margin-top: 3rem;
    }

    /* ── Override Streamlit Defaults ────────────── */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-family: 'SF Mono', 'Fira Code', monospace !important;
        font-size: 0.9rem !important;
        padding: 0.75rem 1rem !important;
    }

    .stTextInput > div > div > input:focus {
        border-color: rgba(124,58,237,0.5) !important;
        box-shadow: 0 0 0 2px rgba(124,58,237,0.15) !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #6d28d9) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        letter-spacing: 0.3px !important;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #6d28d9, #5b21b6) !important;
        box-shadow: 0 8px 25px rgba(124,58,237,0.3) !important;
        transform: translateY(-1px) !important;
    }

    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
    }

    div[data-testid="stExpander"] {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
    }

    .stSpinner > div {
        border-top-color: #7c3aed !important;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Loading shimmer ───────────────────────── */
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }

    .shimmer {
        background: linear-gradient(90deg,
            rgba(255,255,255,0.03) 25%,
            rgba(255,255,255,0.08) 50%,
            rgba(255,255,255,0.03) 75%);
        background-size: 200% 100%;
        animation: shimmer 1.5s infinite;
        border-radius: 12px;
    }

    /* ── Fade in animation ─────────────────────── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .fade-in {
        animation: fadeInUp 0.5s ease forwards;
    }
    </style>
    """, unsafe_allow_html=True)


# ── Resource Loading (cached) ────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load CLIP ViT-B/32 model."""
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    return model, preprocess


@st.cache_resource(show_spinner=False)
def load_index():
    """Load FAISS index and product IDs."""
    index       = faiss.read_index(FAISS_INDEX_PATH)
    product_ids = json.loads(Path(PRODUCT_IDS_PATH).read_text())
    return index, product_ids


@st.cache_data(show_spinner=False)
def load_validation():
    """Load validation data and build ground-truth map."""
    if not Path(VALIDATION_PATH).exists():
        return [], defaultdict(list), set()
    records = []
    with open(VALIDATION_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    gt_map = defaultdict(list)
    for v in records:
        gt_map[v["scene"]].append(v["product"])
    val_products = set(v["product"] for v in records)
    return records, gt_map, val_products


@st.cache_data(show_spinner=False)
def get_sample_scenes():
    """Get sample scene hashes for quick demo."""
    validation, gt_map, _ = load_validation()
    if gt_map:
        scenes = list(gt_map.keys())
        random.seed(42)
        return random.sample(scenes, min(8, len(scenes)))
    return ["cdab9160072dd1800038227960ff6467"]


# ── Image Utilities ──────────────────────────────────────────────────────────
def hash_to_url(sig):
    """Convert Pinterest hash to image URL."""
    return f"http://i.pinimg.com/400x/{sig[0:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"


def fetch_image(sig, timeout=IMG_TIMEOUT):
    """Download image from Pinterest CDN."""
    url = hash_to_url(sig)
    try:
        r = requests.get(url, timeout=timeout,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        return Image.open(BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


# ── CLIP Inference ───────────────────────────────────────────────────────────
@torch.no_grad()
def embed_single(model, preprocess, image):
    """Embed a single PIL image. Returns (D,) float32 array."""
    t   = preprocess(image).unsqueeze(0).to(DEVICE)
    vec = model.encode_image(t)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.cpu().float().numpy()[0]


@torch.no_grad()
def get_category(model, preprocess, img=None, img_vec=None):
    """Predict fashion category via CLIP zero-shot classification."""
    if img_vec is None:
        img_vec = embed_single(model, preprocess, img)
    tokens    = clip.tokenize(CATEGORY_PROBES).to(DEVICE)
    text_vecs = model.encode_text(tokens)
    text_vecs = text_vecs / text_vecs.norm(dim=-1, keepdim=True)
    probs     = (100.0 * torch.from_numpy(img_vec) @ text_vecs.T.cpu()).softmax(dim=-1)
    idx       = probs.argmax().item()
    return CATEGORY_PROBES[idx], float(probs[idx])


@torch.no_grad()
def top_attribute(model, preprocess, img=None, img_vec=None, attr_list=None):
    """Return the attribute label most similar to the image."""
    if img_vec is None:
        img_vec = embed_single(model, preprocess, img)
    tokens    = clip.tokenize(attr_list).to(DEVICE)
    text_vecs = model.encode_text(tokens)
    text_vecs = (text_vecs / text_vecs.norm(dim=-1, keepdim=True)).cpu().float().numpy()
    return attr_list[int(np.argmax(text_vecs @ img_vec))]


def generate_explanation(model, preprocess, scene_vec, product_vec, score):
    """Generate a natural-language explanation for a recommendation."""
    if scene_vec is None or product_vec is None:
        return f"Recommended based on visual similarity (score: {score:.3f}).", []

    shared_attrs = []
    attr_tags    = []
    for attr_name, probes in ATTRIBUTE_PROBES.items():
        s_attr = top_attribute(model, preprocess, img_vec=scene_vec, attr_list=probes)
        p_attr = top_attribute(model, preprocess, img_vec=product_vec, attr_list=probes)
        if s_attr == p_attr:
            # Clean up label
            clean = s_attr.replace(" clothing", "").replace(" outfit", "").replace(" pattern", "").strip()
            shared_attrs.append(f"{attr_name.lower()} ({clean})")
            attr_tags.append(f"{attr_name}: {clean}")

    if shared_attrs:
        explanation = (f"This product shares similar {', '.join(shared_attrs)} "
                       f"with the scene item (similarity: {score:.3f}).")
    else:
        explanation = (f"Matched by overall visual similarity ({score:.3f}), "
                       f"including texture, silhouette, and visual appearance.")
    return explanation, attr_tags


# ── Retrieval Pipeline ───────────────────────────────────────────────────────
def search_products(model, preprocess, index, product_ids,
                    scene_sig=None, top_k=TOP_K, gt_products=None, uploaded_img=None):
    """
    Full retrieval pipeline for a scene image.
    Returns list of result dicts with explanations.
    """
    if uploaded_img is not None:
        scene_img = uploaded_img
    else:
        scene_img = fetch_image(scene_sig)

    if scene_img is None:
        return None, []

    # Detect and extract fashion items using YOLO
    crops = [scene_img]
    if DETECTOR is not None:
        try:
            res = DETECTOR(scene_img, verbose=False)
            for box in res[0].boxes:
                cls = int(box.cls[0].item())
                # COCO classes: 0=person, 24=backpack, 26=handbag, 27=tie, 28=suitcase
                if cls in [0, 24, 26, 27, 28]:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    crop = scene_img.crop((x1, y1, x2, y2))
                    if crop.width > 20 and crop.height > 20:
                        crops.append(crop)
        except Exception as e:
            print(f"Detection error: {e}")

    # 1. Embed scene and extracted crops → FAISS search
    query_vecs = []
    for c_img in crops:
        query_vecs.append(embed_single(model, preprocess, c_img))
        
    all_indices = []
    all_scores = []
    for vec in query_vecs:
        q_vec = vec.reshape(1, -1).astype(np.float32)
        scores, indices = index.search(q_vec, top_k * 2)
        all_indices.extend(indices[0])
        all_scores.extend(scores[0])

    best_scores = {}
    for idx, score in zip(all_indices, all_scores):
        if idx >= 0:
            p_id = product_ids[idx]
            if p_id not in best_scores or score > best_scores[p_id]:
                best_scores[p_id] = score

    candidates_raw = [{"id": k, "score": v} for k, v in best_scores.items()]
    candidates_raw = sorted(candidates_raw, key=lambda x: x["score"], reverse=True)[:top_k * 2]

    # 2. Category-aware reranking
    # Use the original scene embedding (query_vecs[0]) for the overall category
    scene_cat, _ = get_category(model, preprocess, img_vec=query_vecs[0])

    # Parallel fetch and embed
    def fetch_and_embed(c):
        p_img = fetch_image(c["id"])
        if p_img:
            p_vec = embed_single(model, preprocess, p_img)
            p_cat, _ = get_category(model, preprocess, img_vec=p_vec)
            return p_img, p_vec, p_cat
        return None, None, None

    fetched_data = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_c = {executor.submit(fetch_and_embed, c): c["id"] for c in candidates_raw}
        for future in as_completed(future_to_c):
            p_id = future_to_c[future]
            try:
                fetched_data[p_id] = future.result()
            except Exception:
                fetched_data[p_id] = (None, None, None)

    candidates = []
    for c in candidates_raw:
        p_id = c["id"]
        p_img, p_vec, p_cat = fetched_data.get(p_id, (None, None, None))

        score = float(c["score"])
        boosted = score * (1.2 if p_cat == scene_cat else 0.8)
        
        candidates.append({
            "product":  p_id,
            "score":    boosted,
            "raw_score": score,
            "category": p_cat,
            "image":    p_img,
            "vec":      p_vec
        })

    # Sort and take top K
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]

    # 3. Generate explanations & detect exact matches
    results = []
    gt_set  = set(gt_products) if gt_products else set()

    for rank, c in enumerate(candidates, 1):
        is_exact = c["product"] in gt_set
        explanation = ""
        attr_tags = []
        if c["vec"] is not None:
            explanation, attr_tags = generate_explanation(
                model, preprocess, query_vecs[0], c["vec"], c["score"]
            )
            
        results.append({
            "rank":        rank,
            "product":     c["product"],
            "product_url": hash_to_url(c["product"]),
            "score":       c["score"],
            "raw_score":   c["raw_score"],
            "category":    c["category"],
            "is_exact":    is_exact,
            "explanation": explanation,
            "attr_tags":   attr_tags,
            "image":       c["image"],
        })

    return scene_img, results


# ── UI Rendering ─────────────────────────────────────────────────────────────
def render_hero():
    """Render the hero header section."""
    st.markdown("""
    <div class="hero-container">
        <div class="hero-badge">✦ AI-Powered Fashion Discovery</div>
        <h1 class="hero-title">Shop the Look</h1>
        <p class="hero-subtitle">
            Upload a scene image and discover matching products from our catalog.<br>
            Powered by CLIP ViT-B/32 embeddings with FAISS nearest-neighbour retrieval.
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_search_section():
    """Render the search input panel."""
    st.markdown("""
    <div class="section-label">Search</div>
    <div class="section-title">Find Products in a Scene</div>
    <div class="section-desc">Enter a Pinterest scene image hash or upload an image to discover matching catalog products.</div>
    """, unsafe_allow_html=True)
    st.markdown("")

    tab1, tab2 = st.tabs(["Enter Image Hash", "Upload Image"])
    
    with tab1:
        col1, col2, col3 = st.columns([5, 1.5, 1.5])
        with col1:
            scene_hash = st.text_input(
                "Scene Image Hash",
                value="cdab9160072dd1800038227960ff6467",
                placeholder="Enter 32-character scene hash...",
                label_visibility="collapsed",
            )
        with col2:
            top_k_hash = st.slider("Results", 3, 10, 6, key="k_hash", label_visibility="collapsed")
        with col3:
            search_clicked_hash = st.button("🔍 Discover Products", key="btn_hash", use_container_width=True)
            
    with tab2:
        col1, col2, col3 = st.columns([5, 1.5, 1.5])
        with col1:
            uploaded_file = st.file_uploader("Upload scene image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        with col2:
            top_k_upload = st.slider("Results", 3, 10, 6, key="k_upload", label_visibility="collapsed")
        with col3:
            search_clicked_upload = st.button("🔍 Discover Products", key="btn_upload", use_container_width=True)

    if search_clicked_upload:
        return "upload", None, uploaded_file, top_k_upload, True
    elif search_clicked_hash:
        return "hash", scene_hash, None, top_k_hash, True
        
    return "none", None, None, 6, False


def render_sample_scenes():
    """Render clickable sample scene chips."""
    samples = get_sample_scenes()
    st.markdown("""
    <div style="margin-top: 0.5rem;">
        <span style="color: #64748b; font-size: 0.78rem; font-weight: 500;">
            Try a sample →
        </span>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(len(samples))
    clicked_hash = None
    for i, h in enumerate(samples):
        with cols[i]:
            if st.button(f"{h[:8]}…", key=f"sample_{i}", use_container_width=True):
                clicked_hash = h
    return clicked_hash


def render_scene_card(scene_img, scene_hash):
    """Render the query scene image card."""
    st.markdown("""
    <div class="section-label" style="margin-top:1.5rem;">Query Scene</div>
    """, unsafe_allow_html=True)
    st.image(scene_img, caption=f"Scene: {scene_hash[:20]}…", use_container_width=True)


def render_metrics_row(results, scene_cat):
    """Render quick stats about the search results."""
    exact_count  = sum(1 for r in results if r["is_exact"])
    avg_score    = np.mean([r["score"] for r in results]) if results else 0
    top_score    = results[0]["score"] if results else 0
    top_category = scene_cat

    cols = st.columns(4)
    metrics_data = [
        (f"{len(results)}", "Products Found"),
        (f"{exact_count}", "Exact Matches"),
        (f"{top_score:.3f}", "Top Score"),
        (top_category.split(" or ")[0].title(), "Scene Category"),
    ]
    for col, (value, label) in zip(cols, metrics_data):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)


def render_product_card(result, idx):
    """Render a single product result card."""
    rank      = result["rank"]
    score     = result["score"]
    score_pct = min(score * 100, 100)
    is_exact  = result["is_exact"]
    p_hash    = result["product"]

    # Rank badge
    rank_cls = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")

    # Match badge
    badge_cls  = "badge-exact" if is_exact else "badge-similar"
    badge_text = "Exact Match" if is_exact else "Similar"

    # Attribute tags HTML
    tags_html = "".join(f'<span class="attr-tag">{t}</span>' for t in result.get("attr_tags", []))

    # Product image
    if result["image"]:
        st.image(result["image"], use_container_width=True)
    else:
        st.markdown(f'<div class="shimmer" style="height:180px;"></div>',
                    unsafe_allow_html=True)

    st.markdown(f"""
    <div style="margin-top: 0.5rem;">
        <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.4rem;">
            <span class="rank-badge {rank_cls}">#{rank}</span>
            <span class="match-badge {badge_cls}">{badge_text}</span>
        </div>
        <div style="color:#94a3b8; font-size:0.72rem; font-family:'SF Mono',monospace;">
            {p_hash[:16]}…
        </div>
        <div style="display:flex; align-items:center; gap:0.5rem; margin-top:0.3rem;">
            <span style="color:#e2e8f0; font-weight:600; font-size:0.85rem;">{score:.3f}</span>
            <div class="score-bar-bg" style="flex:1;">
                <div class="score-bar-fill" style="width:{score_pct}%;"></div>
            </div>
        </div>
        <div style="margin-top:0.3rem;">{tags_html}</div>
    </div>
    """, unsafe_allow_html=True)

    # Explanation in expander
    with st.expander("Why this match?", expanded=False):
        st.caption(result["explanation"])


def render_results(results, scene_img, scene_hash, scene_cat):
    """Render the full results section."""
    st.markdown("---")

    # Metrics row
    render_metrics_row(results, scene_cat)
    st.markdown("")

    # Results header
    st.markdown(f"""
    <div style="margin-top:1rem;">
        <div class="section-label">Results</div>
        <div class="section-title">Matched Catalog Products</div>
        <div class="section-desc">
            Ranked by CLIP visual similarity with category-aware boosting.
            Exact matches are products confirmed in the validation set.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")

    # Product grid (3 columns)
    n_cols = 3
    rows   = (len(results) + n_cols - 1) // n_cols
    for row_idx in range(rows):
        cols = st.columns(n_cols)
        for col_idx in range(n_cols):
            i = row_idx * n_cols + col_idx
            if i < len(results):
                with cols[col_idx]:
                    st.markdown('<div class="product-card fade-in">', unsafe_allow_html=True)
                    render_product_card(results[i], i)
                    st.markdown('</div>', unsafe_allow_html=True)


def render_footer():
    """Render the page footer."""
    st.markdown("""
    <div class="footer-text">
        Shop-the-Look — Visual Product Discovery<br>
        CLIP ViT-B/32 · FAISS IndexFlatIP · Category-Aware Retrieval<br>
        Built for ML Internship Assignment
    </div>
    """, unsafe_allow_html=True)


# ── Main Application ─────────────────────────────────────────────────────────
def main():
    inject_custom_css()

    # Load resources with status
    with st.spinner("Loading AI model..."):
        model, preprocess = load_model()
        index, product_ids = load_index()
        validation, gt_map, val_products = load_validation()

    # Hero
    render_hero()

    # Search section
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    input_type, scene_hash, uploaded_file, top_k, search_clicked = render_search_section()
    clicked_sample = render_sample_scenes()
    st.markdown('</div>', unsafe_allow_html=True)

    # Handle sample click
    if clicked_sample:
        st.session_state["active_hash"] = clicked_sample
        st.session_state["input_type"] = "hash"
        st.rerun()

    # Use session state
    active_hash = st.session_state.get("active_hash", None)
    active_input_type = st.session_state.get("input_type", "none")
    
    if search_clicked:
        if input_type == "hash":
            active_hash = scene_hash.strip()
            st.session_state["active_hash"] = active_hash
            st.session_state["input_type"] = "hash"
            active_input_type = "hash"
        elif input_type == "upload":
            if uploaded_file is not None:
                st.session_state["uploaded_file"] = uploaded_file
            st.session_state["input_type"] = "upload"
            active_input_type = "upload"

    uploaded_file_state = st.session_state.get("uploaded_file", None)

    # Run search
    scene_img = None
    results = []
    elapsed = 0.0

    if active_input_type == "hash" and active_hash and len(active_hash) >= 10:
        gt_products = gt_map.get(active_hash, [])

        with st.spinner("🔍 Analyzing scene and searching catalog..."):
            t0 = time.time()
            scene_img, results = search_products(
                model, preprocess, index, product_ids,
                scene_sig=active_hash, top_k=top_k, gt_products=gt_products,
            )
            elapsed = time.time() - t0
    elif active_input_type == "upload" and uploaded_file_state is not None:
        gt_products = []
        with st.spinner("🔍 Analyzing uploaded scene..."):
            t0 = time.time()
            img = Image.open(uploaded_file_state).convert("RGB")
            scene_img, results = search_products(
                model, preprocess, index, product_ids,
                scene_sig=None, top_k=top_k, gt_products=[], uploaded_img=img
            )
            elapsed = time.time() - t0
            active_hash = "Uploaded Image"

    if active_input_type != "none":
        if scene_img is None:
            st.error("❌ Could not fetch or process scene image. Please check your input.")
        elif not results:
            st.warning("⚠️ No matching products found.")
        else:
            # Get scene category
            scene_cat, _ = get_category(model, preprocess, scene_img)

            # Layout: scene on left, results on right
            left_col, right_col = st.columns([1, 3])

            with left_col:
                render_scene_card(scene_img, active_hash)
                st.markdown(f"""
                <div class="glass-panel" style="margin-top:1rem; text-align:center;">
                    <div style="color:#64748b; font-size:0.75rem;">Search Latency</div>
                    <div style="color:#e2e8f0; font-size:1.2rem; font-weight:700;">{elapsed:.1f}s</div>
                </div>
                """, unsafe_allow_html=True)

                if gt_products:
                    st.markdown(f"""
                    <div class="glass-panel-accent" style="margin-top:0.5rem;">
                        <div style="color:#7c3aed; font-size:0.7rem; font-weight:700; letter-spacing:1px; text-transform:uppercase;">
                            Ground Truth
                        </div>
                        <div style="color:#94a3b8; font-size:0.78rem; margin-top:0.5rem;">
                            {len(gt_products)} product(s) in validation set
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            with right_col:
                render_results(results, scene_img, active_hash, scene_cat)

    # Footer
    render_footer()


if __name__ == "__main__":
    main()
