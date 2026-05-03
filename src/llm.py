# =========================================================
# 📦 IMPORT LIBRARY
# =========================================================
# requests → HTTP API call ke liye use hota hai (Ollama ko request bhejne ke liye)

import requests


# =========================================================
# 🌐 OLLAMA LOCAL SERVER CONFIG
# =========================================================
# Ollama locally run hota hai (no internet required)
# Default port = 11434

OLLAMA_URL = "http://localhost:11434/api/generate"


# =========================================================
# 🤖 FUNCTION: GENERATE LLM RESPONSE
# =========================================================
def generate_response(query, context):
    """
    🧠 Yeh function LLM (Mistral via Ollama) ko call karta hai

    INPUT:
    - query   → user ka question (e.g. "5A fuse 250V")
    - context → retrieved parts (FAISS output)

    OUTPUT:
    - LLM ka explanation (text)
    """


    # -----------------------------------------------------
    # STEP 1: PROMPT DESIGN (VERY IMPORTANT)
    # -----------------------------------------------------
    # RAG ka core = query + retrieved context
    # Yaha hum LLM ko role + instructions de rahe hain

    prompt = f"""
You are an expert in industrial electronic components.

User Requirement:
{query}

Available Similar Parts:
{context}

Your Task:
1. Identify the best matching part from the list
2. Explain why it is suitable
3. Compare key specifications (Current, Voltage)
4. Mention if there are any limitations or trade-offs

Answer in clear and professional language.
"""


    # -----------------------------------------------------
    # STEP 2: SEND REQUEST TO OLLAMA
    # -----------------------------------------------------
    # Yeh POST request local LLM ko bheji jaati hai

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": "mistral",   # IMPORTANT: same model installed hona chahiye
                "prompt": prompt,
                "stream": False       # full response ek baar me chahiye
            }
        )

        # -------------------------------------------------
        # STEP 3: RESPONSE HANDLE KARNA
        # -------------------------------------------------

        if response.status_code == 200:
            return response.json()["response"]
        else:
            return f"❌ Error from LLM: {response.text}"

    except Exception as e:
        # Agar Ollama run nahi ho raha ho ya connection issue ho
        return f"❌ Connection Error: {str(e)}"


# =========================================================
# 🧪 OPTIONAL TEST (RUN DIRECTLY)
# =========================================================
# Isse check kar sakte ho LLM working hai ya nahi

if __name__ == "__main__":

    test_query = "fast acting fuse 5A 250V"

    test_context = """
    Fuse 5A 250V fast acting
    Fuse 4A 250V slow blow
    Fuse 6A 250V medium delay
    """

    print("🔍 Testing LLM...\n")

    output = generate_response(test_query, test_context)

    print("🤖 LLM Response:\n")
    print(output)