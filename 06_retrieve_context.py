# 06_retrieve_context.py
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="chroma_store")
collection = client.get_collection("first_aid_book")

def retrieve_context(query: str, n_results: int = 3):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=n_results)
    retrieved = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        retrieved.append({"text": doc, "page": meta["page"], "distance": dist})
    return retrieved

if __name__ == "__main__":
    print(retrieve_context("كيف نتصرف عند حدوث كسر؟"))
