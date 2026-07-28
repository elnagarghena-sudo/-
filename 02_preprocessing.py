# 02_preprocessing.py
import os, re

def clean_page_text(text: str) -> str:
    watermark_keywords = ["شعبان", "عبدالعزيز", "اسماعيل", "محمود", "أسهاميل", "ميد العزيز"]
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        word_count = len(stripped.split())
        keyword_hits = sum(1 for kw in watermark_keywords if kw in stripped)
        if word_count <= 8 and keyword_hits >= 2:
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)
    return text.strip()

def preprocess_all_pages(output_dir: str = "ocr_pages", cleaned_dir: str = "cleaned_pages"):
    os.makedirs(cleaned_dir, exist_ok=True)
    combined = []
    for fname in sorted(os.listdir(output_dir)):
        page_num = int(fname.replace("page_", "").replace(".txt", ""))
        with open(f"{output_dir}/{fname}", "r", encoding="utf-8") as f:
            raw = f.read()
        cleaned = clean_page_text(raw)
        with open(f"{cleaned_dir}/{fname}", "w", encoding="utf-8") as f:
            f.write(cleaned)
        if cleaned:
            combined.append({"page": page_num, "text": cleaned})

    with open("cleaned_book.txt", "w", encoding="utf-8") as f:
        for item in combined:
            f.write(f"\n\n--- PAGE {item['page']} ---\n\n{item['text']}")
    return combined

if __name__ == "__main__":
    preprocess_all_pages()
