# 03_chunking.py
import json, re, os
from langchain_text_splitters import RecursiveCharacterTextSplitter

def is_low_quality(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 40:
        return True
    arabic_chars = re.findall(r"[\u0600-\u06FF]", stripped)
    letters_only = re.findall(r"[^\W\d_]", stripped, flags=re.UNICODE)
    if len(letters_only) == 0:
        return True
    if len(arabic_chars) / len(letters_only) < 0.6:
        return True
    words = stripped.split()
    if len(words) > 0 and (sum(len(w) for w in words) / len(words)) < 2:
        return True
    return False

def create_chunks(cleaned_dir: str = "cleaned_pages"):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150, separators=["\n\n", "\n", "。", ".", " ", ""]
    )
    all_chunks = []
    for fname in sorted(os.listdir(cleaned_dir)):
        page_num = int(fname.replace("page_", "").replace(".txt", ""))
        with open(f"{cleaned_dir}/{fname}", "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            for chunk_text in splitter.split_text(text):
                all_chunks.append({"text": chunk_text, "page": page_num})

    good_chunks = [c for c in all_chunks if not is_low_quality(c["text"])]
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(good_chunks, f, ensure_ascii=False, indent=2)
    return good_chunks

if __name__ == "__main__":
    create_chunks()
