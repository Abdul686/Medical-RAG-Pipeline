# =====================================================
# Visual Comparison Tool
# Raw PDF vs Clean Markdown vs First Chunk
# =====================================================

import fitz
import json
from pathlib import Path
import textwrap

BASE_DIR = Path(__file__).parent

PDF_DIR = BASE_DIR / "data" / "pdfs"
MD_DIR = BASE_DIR / "output" / "markdown"
CHUNK_DIR = BASE_DIR / "output" / "chunks"


def get_raw_pdf_sample(pdf_path, page_num=0, max_chars=1200):
    doc = fitz.open(pdf_path)
    text = doc[page_num].get_text()
    return text[:max_chars]


def visualize(file_stem):
    pdf_path = PDF_DIR / f"{file_stem}.pdf"
    md_path = MD_DIR / f"{file_stem}.md"
    chunk_path = CHUNK_DIR / f"{file_stem}_chunks.json"

    print("\n" + "=" * 80)
    print("📄 RAW PDF SAMPLE")
    print("=" * 80)
    print(textwrap.fill(get_raw_pdf_sample(pdf_path), width=100))

    if md_path.exists():
        print("\n" + "=" * 80)
        print("🧹 CLEAN MARKDOWN SAMPLE")
        print("=" * 80)
        md_text = md_path.read_text(encoding="utf-8")
        print(textwrap.fill(md_text[:1200], width=100))

    if chunk_path.exists():
        print("\n" + "=" * 80)
        print("✂️ FIRST CHUNK SAMPLE")
        print("=" * 80)
        data = json.loads(chunk_path.read_text(encoding="utf-8"))
        if data:
            print("Section:", data[0]["section_hierarchy"])
            print("-" * 40)
            print(textwrap.fill(data[0]["content"], width=100))


if __name__ == "__main__":
    # 👉 change to your actual PDF name (without .pdf)
    visualize("Osteosarcoma")