import os
import numpy as np
import faiss
from PyPDF2 import PdfReader
from transformers import AutoTokenizer, AutoModel
import torch

# Paths
DOCS_DIR = "docs"
VECTOR_DIR = "vectorstore"
os.makedirs(VECTOR_DIR, exist_ok=True)

# Embedding Model
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def get_embedding(text):
    tokens = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        output = model(**tokens)
    return output.last_hidden_state.mean(dim=1).squeeze().numpy()

def load_pdfs(doc_folder):
    texts = []
    for file in os.listdir(doc_folder):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(doc_folder, file))
            for page in reader.pages:
                if page.extract_text():
                    texts.append(page.extract_text())
    return texts

def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

print("📄 Loading PDFs...")
all_chunks = []
for text in load_pdfs(DOCS_DIR):
    all_chunks.extend(chunk_text(text))

print(f"🔎 Creating embeddings for {len(all_chunks)} chunks...")
embeddings = [get_embedding(chunk) for chunk in all_chunks]

# Build FAISS index
dim = len(embeddings[0])
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings).astype("float32"))

# Save index + chunks
faiss.write_index(index, os.path.join(VECTOR_DIR, "faiss_index.bin"))
np.save(os.path.join(VECTOR_DIR, "chunks.npy"), all_chunks)

print("✅ Vectorstore saved!")
