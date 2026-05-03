# =========================================================
# NEXUSPART - STREAMLIT UI
# Local RAG + LLM Interface
# =========================================================

import streamlit as st

# Hum apne banaye hue modules import karenge
from src.retriever import search_parts
from src.llm import generate_response


# =========================================================
# STEP 0: PAGE CONFIGURATION
# =========================================================
# Browser tab ka title aur layout set karte hain

st.set_page_config(
    page_title="NexusPart AI",
    layout="wide"
)

# Title aur description
st.title("🔧 NexusPart: AI Supply Chain Assistant")
st.markdown("Local RAG + LLM system for intelligent part substitution")


# =========================================================
# STEP 1: USER INPUT SECTION
# =========================================================
# User se query lena (jaise: fuse 5A 250V)

query = st.text_input(
    "🔍 Enter part requirement:",
    "fast acting fuse 5A 250V"
)

# Kitne similar parts chahiye (Top-K)
top_k = st.slider(
    "📊 Number of similar parts",
    min_value=1,
    max_value=10,
    value=5
)


# =========================================================
# STEP 2: SEARCH BUTTON ACTION
# =========================================================
# Jab user "Search" button click kare

if st.button("🚀 Find Matching Parts"):

    # -----------------------------------------------------
    # STEP 2.1: RETRIEVAL (FAISS SEARCH)
    # -----------------------------------------------------
    # Query ke basis par similar parts retrieve karte hain

    st.info("🔍 Searching similar parts using embeddings...")

    results = search_parts(query, top_k)

    # Table me results dikhana
    st.subheader("📦 Top Matching Parts")
    st.dataframe(results)


    # -----------------------------------------------------
    # STEP 2.2: CONTEXT BUILDING (RAG STEP)
    # -----------------------------------------------------
    # Retrieved data ko ek single text me convert karte hain

    context = "\n".join(results["search_context"].astype(str).tolist())


    # -----------------------------------------------------
    # STEP 2.3: LLM REASONING
    # -----------------------------------------------------
    # LLM ko query + context dekar explanation generate karte hain

    with st.spinner("🤖 AI is analyzing and generating recommendation..."):

        response = generate_response(query, context)


    # -----------------------------------------------------
    # STEP 2.4: OUTPUT DISPLAY
    # -----------------------------------------------------
    # Final AI explanation show karte hain

    st.subheader("🧠 AI Recommendation & Justification")
    st.write(response)


# =========================================================
# STEP 3: FOOTER
# =========================================================

st.markdown("---")
st.markdown("🚀 Built using Local RAG + FAISS + Ollama (Mistral)")