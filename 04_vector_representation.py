# 04_vector_representation.py
import json
import numpy as np
from sentence_transformers import SentenceTransformer

def generate_embeddings(chunks_file: str = "chunks.json"):
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, batch_size=32, convert_to_numpy=True)
    np.save("embeddings.npy", embeddings)
    with open("chunks_final.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    return embeddings, chunks

if __name__ == "__main__":
    generate_embeddings()
