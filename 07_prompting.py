# 07_prompting.py
import requests
from retrieve_context_06 import retrieve_context

def build_prompt(query: str, retrieved_chunks: list) -> str:
    context_parts = [f"[مصدر {i+1} - صفحة {chunk['page']}]\n{chunk['text']}" for i, chunk in enumerate(retrieved_chunks)]
    context = "\n\n".join(context_parts)
    return f"""أنت مساعد متخصص في الإسعافات الأولية والإصابات الرياضية.
أجب على سؤال المستخدم بالاعتماد فقط على السياق المرفق أدناه.
إذا لم تجد إجابة كافية في السياق، قل بوضوح إن المعلومة غير متوفرة في المصدر.
اذكر رقم الصفحة كمصدر لكل معلومة تستخدمها في إجابتك.

السياق:
{context}

سؤال المستخدم: {query}

الإجابة:"""

def ask_llm(query: str, api_key: str, model_name: str = "openai/gpt-4o-mini", n_results: int = 3):
    retrieved = retrieve_context(query, n_results=n_results)
    prompt = build_prompt(query, retrieved)
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model_name, "messages": [{"role": "user", "content": prompt}]},
    )
    if response.status_code != 200:
        return {"answer": f"❌ خطأ: {response.status_code}", "sources": []}
    result = response.json()
    answer = result["choices"][0]["message"]["content"]
    return {"answer": answer, "sources": [{"page": r["page"], "distance": r["distance"]} for r in retrieved]}
