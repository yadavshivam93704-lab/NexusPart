# 🔧 NexusPart: Local RAG System for Industrial Supply Chains

## 🚀 Project Overview

NexusPart is a **local AI-powered system** that performs semantic search on industrial parts and provides **LLM-based justification for part substitution**.

This system uses:

* FAISS for vector search
* HuggingFace embeddings
* Local LLM (Mistral via Ollama)
* Streamlit UI

---

## 🎯 Problem Statement

Industrial systems require intelligent part substitution during:

* Supply chain disruptions
* Maintenance & repair
* Engineering decisions

This project solves that using **Retrieval-Augmented Generation (RAG)**.

---

## 🧠 System Architecture

User Query → Embeddings → FAISS Search → Top-K Parts → LLM → Justified Answer

---

## 📊 Features

✔ Semantic search over industrial parts
✔ Local embeddings using SentenceTransformers
✔ Fast retrieval using FAISS
✔ LLM-based reasoning (Mistral)
✔ Streamlit UI for interaction

---

## 📁 Project Structure

```
data/
  raw/Parts.csv
  processed/data_clean.csv

models/
  faiss_index.bin
  metadata.pkl

notebooks/
  01_data_prep.ipynb
  02_eda.ipynb
  03_RAG_embeddings.ipynb

src/
  retriever.py
  llm.py

app.py
```

---

## ⚙️ Setup Instructions

### 1. Clone Repo

```bash
git clone <your-repo-link>
cd Final_Project_NexusPart
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama

Download from:
https://ollama.com/download

Run:

```bash
ollama run mistral
```

---

## ▶️ Run Application

### Step 1: Test Retrieval

```bash
python src/retriever.py
```

### Step 2: Test LLM

```bash
python src/llm.py
```

### Step 3: Run UI

```bash
streamlit run app.py
```

---

## 📈 Results

✔ Accurate semantic retrieval
✔ Context-aware LLM responses
✔ Explainable recommendations
✔ Fully local execution

---

## 🧪 Example Query

```
fast acting fuse 5A 250V
```

Output:

* Top matching parts
* AI justification with reasoning

---

## 🏁 Conclusion

This project demonstrates:

* End-to-end RAG pipeline
* Local LLM deployment
* Real-world industrial AI use case

---

## 🧑‍💻 Author

Shivam Yadav
