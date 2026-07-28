# 05_create_chroma_store.py
import json
import numpy as np
import chromadb

def build_chroma_db():
    with open("chunks_final.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load("embeddings.npy")
    client = chromadb.PersistentClient(path="chroma_store")
    try:
        client.delete_collection("first_aid_book")
    except Exception:
        pass
    collection = client.create_collection(name="first_aid_book", metadata={"hnsw:space": "cosine"})
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [{"page": c["page"]} for c in chunks]
    embeddings_list = embeddings.tolist()
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings_list[start:end],
        )

if __name__ == "__main__":
    build_chroma_db()
