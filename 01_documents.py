# 01_documents.py
import os
import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path

def process_pdf_to_text(pdf_path: str, output_dir: str = "ocr_pages") -> str:
    os.makedirs(output_dir, exist_ok=True)
    info = pdfinfo_from_path(pdf_path)
    total_pages = info["Pages"]
    batch_size = 10
    for start in range(1, total_pages + 1, batch_size):
        end = min(start + batch_size - 1, total_pages)
        already_done = all(os.path.exists(f"{output_dir}/page_{p:04d}.txt") for p in range(start, end + 1))
        if already_done:
            continue
        pages = convert_from_path(pdf_path, dpi=200, first_page=start, last_page=end)
        for i, page_img in enumerate(pages):
            page_num = start + i
            text = pytesseract.image_to_string(page_img, lang="ara")
            with open(f"{output_dir}/page_{page_num:04d}.txt", "w", encoding="utf-8") as f:
                f.write(text)

    all_text = []
    for fname in sorted(os.listdir(output_dir)):
        path = os.path.join(output_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        page_num = fname.replace("page_", "").replace(".txt", "")
        all_text.append(f"\n\n--- PAGE {page_num} ---\n\n{text}")

    full_text = "".join(all_text)
    with open("full_book_raw.txt", "w", encoding="utf-8") as f:
        f.write(full_text)
    return full_text

if __name__ == "__main__":
    process_pdf_to_text("first_aid_book.pdf")
