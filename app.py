import streamlit as st
import pandas as pd
from src.retriever import search_parts as retrieve_parts
from src.llm import generate_response as generate_llm_response

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="NexusPart AI", layout="wide")

# =========================
# AI SPEED FIX (CACHE)
# =========================
@st.cache_data(show_spinner=False)
def cached_llm(query, df):
    return generate_llm_response(query, df)

# =========================
# CUSTOM CSS (UNIFIED DARK)
# =========================
st.markdown("""
<style>

/* ===== GLOBAL ===== */
html, body, [class*="css"] {
    background: #020617 !important;
    color: #e2e8f0;
}

.main {
    background-color: #020617 !important;
}

/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    background: #020617 !important;
    border-right: 1px solid #1e293b;
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* ===== HEADER (FIXED DARK GLASS) ===== */
.glass-header {
    background: #020617 !important;
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 25px 30px;
    margin-bottom: 25px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.6);
}

.glass-title {
    font-size: 40px;
    font-weight: 800;
    color: #ffffff !important;
}

.glass-subtitle {
    font-size: 18px;
    color: #38bdf8 !important;
}

/* ===== INPUT ===== */
.stTextInput input {
    background-color: #1e293b !important;
    color: white !important;
    border-radius: 12px;
    padding: 12px;
    border: 2px solid #facc15;
}

/* ===== BUTTON ===== */
.stButton button {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    color: white;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 600;
}

/* ===== KPI CARDS ===== */
.kpi-card {
    background: #facc15;
    color: black;
    padding: 20px;
    border-radius: 14px;
    text-align: center;
    font-weight: 600;
}

/* ===== SECTION HEADINGS ===== */
.section-title {
    font-size: 26px;
    font-weight: 800;
    color: #facc15 !important;
    text-shadow: 0 0 8px rgba(250, 204, 21, 0.4);
    margin-top: 40px;
    margin-bottom: 15px;
}

/* ===== TABLE ===== */
.dataframe {
    border-radius: 10px;
    overflow: hidden;
}

/* ===== WARNING ===== */
.warning {
    color: #facc15;
    margin-top: 10px;
    margin-bottom: 30px;
}

/* ===== SUCCESS ===== */
.green-box {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    color: white;
    padding: 12px;
    border-radius: 10px;
    font-weight: 600;
    margin-bottom: 15px;
}

/* ===== AI BOX ===== */
.ai-box {
    background: #020617 !important;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
    color: #e2e8f0;
    line-height: 1.6;
}

/* ===== FOOTER ===== */
.footer-box {
    background: #020617 !important;
    border: 1px solid #334155;
    padding: 12px;
    border-radius: 10px;
    text-align: center;
    color: #facc15 !important;  /* ✅ CHANGED TO YELLOW */
    font-weight: 500;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================
st.sidebar.markdown("## ⚙️ NexusPart Settings")

top_k = st.sidebar.slider("📊 Number of similar parts", 1, 10, 5)

st.sidebar.markdown("---")
st.sidebar.success("🟢 System Running")

st.sidebar.markdown("""
### 🔎 System Info
- FAISS (Vector Search)
- HuggingFace Embeddings
- Ollama (Mistral LLM)
- Industrial AI System
""")

# =========================
# HEADER
# =========================
st.markdown("""
<div class="glass-header">
    <div class="glass-title">🔧 NexusPart: AI Supply Chain Assistant</div>
    <div class="glass-subtitle">🚀 Local RAG + LLM for Intelligent Part Matching</div>
</div>
""", unsafe_allow_html=True)

# =========================
# KPI CARDS
# =========================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="kpi-card">📦<br>1000+<br>Parts Indexed</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="kpi-card">⚡<br>FAISS<br>Fast Search</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="kpi-card">🤖<br>Mistral<br>LLM Powered</div>', unsafe_allow_html=True)

st.markdown("---")

# =========================
# INPUT
# =========================
query = st.text_input("🔎 Enter part requirement:", placeholder="e.g. fast acting fuse 5A 250V")

search_clicked = st.button("🚀 Find Matching Parts")

# =========================
# RESULTS
# =========================
if search_clicked and query:

    df_results = retrieve_parts(query, top_k)

    st.markdown('<div class="section-title">📦 Top Matching Parts</div>', unsafe_allow_html=True)
    st.dataframe(df_results)

    st.markdown('<div class="warning">⚠️ Semantic results (approximate matching using embeddings)</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🧠 AI Recommendation & Justification</div>', unsafe_allow_html=True)

    with st.spinner("🤖 AI analyzing parts..."):
        response = cached_llm(query, df_results)

    st.markdown('<div class="green-box">✅ AI analysis complete</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="ai-box">
    {response}
    </div>
    """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("""
<div class="footer-box">
🚀 Built with FAISS (Vector DB) + HuggingFace Embeddings + Ollama (Mistral LLM)
</div>
""", unsafe_allow_html=True)
