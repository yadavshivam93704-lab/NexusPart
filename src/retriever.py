# =========================================================
# 📦 IMPORT LIBRARIES
# =========================================================
# FAISS → fast similarity search
# pickle → saved dataframe load karne ke liye
# numpy → vector handling
# SentenceTransformer → embeddings model

import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


# =========================================================
# 🚀 STEP 1: LOAD EMBEDDING MODEL
# =========================================================
# Yeh wahi model hai jo 03_RAG_embeddings me use hua tha
# IMPORTANT: same model hona chahiye warna mismatch hoga

print("🔄 Loading embedding model...")

model = SentenceTransformer('all-MiniLM-L6-v2')

print("✅ Model loaded successfully")


# =========================================================
# 📦 STEP 2: LOAD FAISS INDEX
# =========================================================
# Yeh vector database hai jo humne 03 me save kiya tha

print("📥 Loading FAISS index...")

index = faiss.read_index("models/faiss_index.bin")

print(f"✅ FAISS index loaded | Total vectors: {index.ntotal}")


# =========================================================
# 📊 STEP 3: LOAD METADATA (DATAFRAME)
# =========================================================
# Yeh original cleaned data hai (pickle format me)
# Isse hum search ke baad actual rows retrieve karenge

print("📥 Loading metadata...")

with open("models/metadata.pkl", "rb") as f:
    df = pickle.load(f)

print(f"✅ Metadata loaded | Rows: {df.shape[0]}")


# =========================================================
# 🔍 STEP 4: SEARCH FUNCTION (CORE RAG LOGIC)
# =========================================================
# Input: user query (text)
# Output: top similar parts (dataframe)

def search_parts(query, top_k=5):
    """
    🔍 Yeh function user query ko similar parts me convert karta hai

    Steps:
    1. Query → embedding
    2. FAISS search
    3. Top-K indices nikalna
    4. Dataframe se matching rows lana
    """

    # -----------------------------------------------------
    # STEP 4.1: QUERY → EMBEDDING
    # -----------------------------------------------------
    # User query ko vector me convert karte hain

    query_vector = model.encode([query]).astype("float32")


    # -----------------------------------------------------
    # STEP 4.2: FAISS SEARCH
    # -----------------------------------------------------
    # Yeh closest vectors (similar parts) return karega

    distances, indices = index.search(query_vector, top_k)


    # -----------------------------------------------------
    # STEP 4.3: RESULTS FETCH KARNA
    # -----------------------------------------------------
    # Indices ke basis par dataframe se rows nikalte hain

    results = df.iloc[indices[0]].copy()


    # -----------------------------------------------------
    # STEP 4.4: CLEAN OUTPUT (IMPORTANT)
    # -----------------------------------------------------
    # Kuch values NaN ho sakti hain → fill kar dete hain

    results['Rated Current (A)'] = results['Rated Current (A)'].fillna("N/A")
    results['Rated Voltage (V)'] = results['Rated Voltage (V)'].fillna("N/A")


    # -----------------------------------------------------
    # STEP 4.5: FINAL OUTPUT
    # -----------------------------------------------------
    # search_context = best readable column (DESCRIPTION me NaN tha)

    return results[['search_context', 'Rated Current (A)', 'Rated Voltage (V)']]


# =========================================================
# 🧪 STEP 5: TEST (OPTIONAL - DEBUG PURPOSE)
# =========================================================
# Isse check kar sakte ho ki retriever sahi kaam kar raha hai

if __name__ == "__main__":

    test_query = "fast acting fuse 5A 250V"

    print("\n🔍 Test Query:", test_query)

    output = search_parts(test_query)

    print("\n🎯 Top Results:")
    print(output)