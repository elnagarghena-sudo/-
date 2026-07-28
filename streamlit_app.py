# streamlit_app.py
import streamlit as st
import requests
from sentence_transformers import SentenceTransformer
import chromadb

st.set_page_config(page_title="مساعد الإسعافات الأولية", page_icon="🏥")

@st.cache_resource
def load_rag():
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    client = chromadb.PersistentClient(path="chroma_store")
    collection = client.get_collection("first_aid_book")
    return model, collection

model, collection = load_rag()

def retrieve_context(query: str, n_results: int = 3):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=n_results)
    retrieved = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        retrieved.append({"text": doc, "page": meta["page"], "distance": dist})
    return retrieved

def ask_llm(query: str, api_key: str, model_name: str):
    retrieved = retrieve_context(query)
    context_parts = [f"[مصدر {i+1} - صفحة {chunk['page']}]\n{chunk['text']}" for i, chunk in enumerate(retrieved)]
    context = "\n\n".join(context_parts)
    prompt = f"""أنت مساعد متخصص في الإسعافات الأولية والإصابات الرياضية.
أجب على سؤال المستخدم بالاعتماد فقط على السياق المرفق أدناه.
إذا لم تجد إجابة كافية في السياق، قل بوضوح إن المعلومة غير متوفرة في المصدر.
اذكر رقم الصفحة كمصدر لكل معلومة تستخدمها في إجابتك.

السياق:
{context}

سؤال المستخدم: {query}

الإجابة:"""

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model_name, "messages": [{"role": "user", "content": prompt}]},
    )
    if response.status_code != 200:
        return f"❌ خطأ من OpenRouter: {response.status_code}", []
    res = response.json()
    return res["choices"][0]["message"]["content"], retrieved

st.title("🏥 مساعد الإسعافات الأولية الذكي (RAG)")
st.write("اسأل عن أي إصابة أو إجراء إسعافي من الكتاب.")

OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = st.secrets.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")

query = st.text_input("أدخل سؤالك:")

if st.button("إرسال السؤال") and query:
    if not OPENROUTER_API_KEY:
        st.error("رجاءً قم بإضافة OPENROUTER_API_KEY في Streamlit Secrets.")
    else:
        with st.spinner("جاري استرجاع المعلومات وتحليلها..."):
            answer, sources = ask_llm(query, OPENROUTER_API_KEY, OPENROUTER_MODEL)
            st.subheader("💡 الإجابة:")
            st.write(answer)
            st.subheader("📚 المصادر المعتمدة من الكتاب:")
            for s in sources:
                st.write(f"- صفحة {s['page']} (درجة التشابه: {1-s['distance']:.3f})")
