from pathlib import Path
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CLASSES = ["Normal", "Pneumonia", "COVID-19"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PulmoRetrieve • CBIR Citra Medis Paru",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top left, #0f2027 0%, #0b131e 55%, #070c13 100%);
        color: #e6edf3;
    }

    section[data-testid="stSidebar"] {
        background-color: #0d1622;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    .hero-box {
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.14), rgba(56, 189, 248, 0.08));
        border: 1px solid rgba(45, 212, 191, 0.25);
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 20px;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(45, 212, 191, 0.15);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.3);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 10px;
    }

    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        color: #f8fafc;
    }

    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 14px 0 10px 0;
    }

    .metric-card {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 14px 16px;
        min-height: 92px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .metric-label {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 6px;
    }

    .metric-value {
        font-size: clamp(1.15rem, 1.8vw, 1.75rem);
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
        word-break: break-word;
    }

    .dist-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 14px 0 10px 0;
    }

    .dist-label {
        font-size: 0.82rem;
        color: #cbd5e1;
        margin-bottom: 6px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .rank-pill {
        display: inline-block;
        font-size: 11px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        margin-bottom: 8px;
    }

    .badge-normal {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.3);
    }

    .badge-alert {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(244, 63, 94, 0.15);
        color: #fb7185;
        border: 1px solid rgba(251, 113, 133, 0.3);
    }

    .score-label {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: #cbd5e1;
        margin-top: 10px;
        margin-bottom: 4px;
    }

    .bar-bg {
        width: 100%;
        height: 7px;
        background: rgba(148, 163, 184, 0.18);
        border-radius: 999px;
        overflow: hidden;
    }

    .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #2dd4bf, #38bdf8);
    }

    .gallery-placeholder {
        background: rgba(15, 23, 42, 0.65);
        border: 1px dashed rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 20px 14px;
        text-align: center;
        color: #94a3b8;
        font-size: 12px;
        margin: 6px 0 8px 0;
    }

    .gallery-placeholder code {
        color: #7dd3fc;
        font-size: 11px;
    }

    .disclaimer-note {
        font-size: 12px;
        color: #94a3b8;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
        padding-top: 12px;
        margin-top: 24px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    class ResNet50FeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.features = nn.Sequential(*list(resnet.children())[:-1])
            self.gap = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            x = self.features(x)
            x = self.gap(x)
            return torch.flatten(x, 1)

    model = ResNet50FeatureExtractor().to(DEVICE)
    model.eval()
    return model

@st.cache_data
def load_database():
    feats_path = BASE_DIR / "db_features.npy"
    labels_path = BASE_DIR / "db_labels.npy"
    paths_path = BASE_DIR / "db_paths.npy"

    feats = np.load(feats_path)
    labels = np.load(labels_path, allow_pickle=True)
    paths = np.load(paths_path, allow_pickle=True) if paths_path.exists() else np.array([""] * len(labels))

    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats_norm = feats / np.where(norms > 0, norms, 1e-10)
    return feats_norm, labels, paths

def resolve_image_path(raw_path) -> Path | None:
    p = Path(str(raw_path))
    candidates = [
        p,
        BASE_DIR / p.name,
        BASE_DIR / "images" / p.name,
        BASE_DIR / "dataset" / p.name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None

def label_to_name(raw_label) -> str:
    try:
        idx = int(raw_label)
        if 0 <= idx < len(CLASSES):
            return CLASSES[idx]
    except (TypeError, ValueError):
        pass
    return str(raw_label)

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def extract_single_feature(img, model):
    img_t = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = model(img_t).cpu().numpy()[0]
    norm = np.linalg.norm(feat)
    return feat / (norm if norm > 0 else 1e-10)

# Header
st.markdown("""
<div class="hero-box">
    <div class="hero-badge">CONTENT-BASED IMAGE RETRIEVAL • DEEP LEARNING</div>
    <div class="hero-title">Sistem CBIR Citra Medis Paru-Paru</div>
    <p class="hero-sub">Pencarian kemiripan citra X-Ray dada berbasis ekstraksi fitur <b>ResNet-50</b> dan pengukuran <b>Cosine Similarity</b>.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### Pengaturan Pencarian")
    k_value = st.slider("Jumlah hasil (Top-K)", min_value=1, max_value=20, value=6)
    grid_cols = st.selectbox("Jumlah kolom kartu", options=[2, 3, 4, 5], index=2)
    st.markdown("---")
    st.markdown("### Informasi Sistem")
    st.caption(f"Perangkat aktif: **{str(DEVICE).upper()}**")
    st.caption("Backbone: **ResNet-50 (ImageNet)**")
    st.caption("Metrik: **Cosine Similarity**")

# Upload area
uploaded = st.file_uploader(
    "Unggah citra X-Ray paru (JPG, JPEG, atau PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")

    with st.spinner("Mengekstraksi fitur dan mencari citra paling mirip..."):
        model = load_model()
        db_feats, db_labels, db_paths = load_database()
        q_feat = extract_single_feature(img, model)
        sims = np.dot(db_feats, q_feat)
        top_idx = np.argsort(-sims)[:k_value]

    top_classes = [label_to_name(db_labels[i]) for i in top_idx]
    best_score = float(sims[top_idx[0]])
    avg_score = float(np.mean(sims[top_idx]))
    dominant_class = max(set(top_classes), key=top_classes.count)

    # Ringkasan & Citra Kueri
    col_q, col_m = st.columns([1, 2.2], gap="large")

    with col_q:
        st.markdown('<div class="section-title">Citra Kueri</div>', unsafe_allow_html=True)
        st.image(img, caption=uploaded.name, use_container_width=True)

    with col_m:
        st.markdown('<div class="section-title">Ringkasan Hasil Retrieval</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns([1, 1, 1.35], gap="medium")
        with m1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Skor Tertinggi</div><div class="metric-value">{best_score:.3f}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Rata-rata Top-K</div><div class="metric-value">{avg_score:.3f}</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Kelas Dominan</div><div class="metric-value">{dominant_class}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="dist-title">Distribusi Kelas pada Top-K:</div>', unsafe_allow_html=True)
        d_cols = st.columns(len(CLASSES), gap="medium")
        for idx_c, cname in enumerate(CLASSES):
            cnt = top_classes.count(cname)
            pct = (cnt / k_value) * 100 if k_value > 0 else 0.0
            with d_cols[idx_c]:
                st.markdown(f"""
                <div class="dist-label">{cname}: {cnt}/{k_value} ({pct:.0f}%)</div>
                <div class="bar-bg">
                    <div class="bar-fill" style="width: {pct:.1f}%;"></div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # Grid Hasil Retrieval
    st.markdown('<div class="section-title">Hasil Citra Paling Mirip</div>', unsafe_allow_html=True)
    for row_start in range(0, len(top_idx), grid_cols):
        row_indices = top_idx[row_start:row_start + grid_cols]
        cols = st.columns(grid_cols, gap="medium")
        for col_i, idx in enumerate(row_indices):
            rank_num = row_start + col_i + 1
            label_name = label_to_name(db_labels[idx])
            score_val = float(sims[idx])
            score_pct = max(
                0.0,
                min(100.0, ((score_val + 1.0) / 2.0) * 100.0 if score_val < 0 else min(100.0, score_val * 100.0))
            )

            badge_html = (
                f'<span class="badge-normal">● {label_name}</span>'
                if label_name == "Normal"
                else f'<span class="badge-alert">▲ {label_name}</span>'
            )

            with cols[col_i]:
                with st.container(border=True):
                    st.markdown(f'<span class="rank-pill">RANK #{rank_num}</span>', unsafe_allow_html=True)
                    raw_ref = db_paths[idx] if idx < len(db_paths) else ""
                    ref_name = Path(str(raw_ref)).name if str(raw_ref) else f"item_{idx}"
                    resolved = resolve_image_path(raw_ref)
                    if resolved is not None:
                        st.image(Image.open(resolved), use_container_width=True)
                    else:
                        st.markdown(
                            f'<div class="gallery-placeholder">Citra galeri tidak disertakan di repo<br><code>{ref_name}</code></div>',
                            unsafe_allow_html=True,
                        )

                    st.markdown(f"""
                        <div style="margin-top: 8px;">{badge_html}</div>
                        <div class="score-label">
                            <span>Similarity</span>
                            <b>{score_val:.4f}</b>
                        </div>
                        <div class="bar-bg">
                            <div class="bar-fill" style="width: {score_pct:.1f}%;"></div>
                        </div>
                    """, unsafe_allow_html=True)

else:
    st.info("Silakan unggah citra X-Ray dada pada panel di atas untuk memulai pencarian kemiripan.")

eval_files = [
    ("hasil_evaluasi.png", "Hasil Evaluasi"),
    ("retrieval_0.png", "Contoh Retrieval #0"),
    ("retrieval_292.png", "Contoh Retrieval #292"),
]
existing_evals = [(BASE_DIR / fname, caption) for fname, caption in eval_files if (BASE_DIR / fname).is_file()]
if existing_evals:
    with st.expander("Lihat Visualisasi Evaluasi Tersimpan"):
        e_cols = st.columns(len(existing_evals))
        for col, (fpath, caption) in zip(e_cols, existing_evals):
            with col:
                st.image(str(fpath), caption=caption, use_container_width=True)

st.markdown("""
<div class="disclaimer-note">
    Catatan: Aplikasi ini ditujukan untuk keperluan eksplorasi akademik/riset CBIR dan bukan pengganti diagnosis medis profesional.
</div>
""", unsafe_allow_html=True)
