import numpy as np
import faiss
import torch
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import InferenceClient
from typing import Optional, List

# --- Load Vector Store ---
INDEX_PATH = "vectorstore/faiss_index.bin"
CHUNKS_PATH = "vectorstore/chunks.npy"

index = faiss.read_index(INDEX_PATH)
chunks = np.load(CHUNKS_PATH, allow_pickle=True)

# --- Embedding Model ---
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
model = AutoModel.from_pretrained(EMBED_MODEL)

# --- Global Hugging Face Client ---
client: Optional[InferenceClient] = None


def set_hf_token(token: str) -> None:
    """
    Initialize Hugging Face Inference client with user token.
    """
    global client
    client = InferenceClient(
        model="HuggingFaceH4/zephyr-7b-beta",
        token=token
    )


def get_embedding(text: str) -> np.ndarray:
    """
    Generate embedding for a given text using transformer model.
    """
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )
    with torch.no_grad():
        output = model(**tokens)
    return output.last_hidden_state.mean(dim=1).squeeze().numpy()


def search_faiss(query: str, top_k: int = 5) -> List[str]:
    """
    Search FAISS index and return top-k relevant chunks.
    """
    query_emb = get_embedding(query).reshape(1, -1)

    distances, indices = index.search(query_emb, top_k)

    results = []
    for idx in indices[0]:
        if idx < len(chunks):
            results.append(chunks[idx])

    return results


def build_prompt(context: str, query: str) -> str:
    """
    Build structured prompt for the LLM.
    """
    return f"""
You are a helpful assistant that answers ONLY from the provided context.
- Always start with "Answer -"
- Write in clear full sentences
- If there are multiple points, format them as bullet points
- If the context does not contain the answer, reply exactly with:
"I could not find the answer in the PDF."

Context:
{context}

Question: {query}

Answer -
"""


def retrieve_and_generate(query: str, top_k: int = 5) -> str:
    """
    Retrieve context from FAISS and generate an answer with Zephyr.
    """
    global client
    if client is None:
        return "⚠️ Please enter your Hugging Face token in the sidebar first."

    # --- Handle smalltalk quickly ---
    smalltalk = {"hello", "hi", "hey", "how are you", "thanks", "thank you", "bye"}
    if query.lower().strip() in smalltalk:
        return f"👋 Hi there! You said: '{query}'. How can I help you today?"

    # --- Step 1: Retrieve from FAISS ---
    retrieved = search_faiss(query, top_k=top_k)
    if not retrieved:
        return "I could not find the answer in the PDF."

    context = "\n".join(retrieved)

    # --- Step 2: Build prompt ---
    prompt = build_prompt(context, query)

    # --- Step 3: Query HuggingFace Inference API ---
    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
        )
    except Exception as e:
        return f"⚠️ Error: {str(e)}"

    # --- Step 4: Handle response variations ---
    if isinstance(response, str):
        return response.strip()

    if isinstance(response, dict):
        if "choices" in response and response["choices"]:
            return response["choices"][0]["message"]["content"].strip()
        if "generated_text" in response:
            return response["generated_text"].strip()

    return "⚠️ Error: No response from model."
