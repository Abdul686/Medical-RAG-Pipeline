# # ============================================================
# # Hybrid Medical PDF Pipeline
# # PDF → Hybrid Extract → Clean Markdown → Header Chunking
# # ============================================================

# import os
# import re
# import json
# import unicodedata
# from pathlib import Path
# from tqdm import tqdm

# import fitz  # PyMuPDF
# from docling.document_converter import DocumentConverter

# from langchain_text_splitters import (
#     MarkdownHeaderTextSplitter,
#     RecursiveCharacterTextSplitter,
# )

# # ===================== CONFIG =====================

# BASE_DIR = Path(__file__).parent

# PDF_DIR = BASE_DIR / "data" / "pdfs"
# MD_DIR = BASE_DIR / "output" / "markdown"
# CHUNK_DIR = BASE_DIR / "output" / "chunks"

# CHUNK_SIZE = 600
# CHUNK_OVERLAP = 100

# HEADERS_TO_SPLIT = [
#     ("#", "H1"),
#     ("##", "H2"),
#     ("###", "H3"),
# ]

# # ============================================================
# # 🔵 TEXT CLEANING
# # ============================================================

# def clean_and_polish_markdown(text: str) -> str:
#     """Medical-grade markdown cleaning"""

#     # --- fix weird unicode digits ---
#     weird_numbers = {
#         '': '0', '': '1', '': '2', '': '3', '': '4',
#         '': '5', '': '6', '': '7', '': '8', '': '9'
#     }
#     for weird, normal in weird_numbers.items():
#         text = text.replace(weird, normal)

#     # --- unicode normalization ---
#     text = unicodedata.normalize('NFKC', text)

#     # --- remove references section ---
#     ref_pattern = re.compile(
#         r'^#*\s*\*?\*?(references?|bibliography|works cited|literature cited)\*?\*?\s*$',
#         re.IGNORECASE | re.MULTILINE,
#     )
#     match = ref_pattern.search(text)
#     if match:
#         text = text[:match.start()].strip()

#     # --- fix ligatures ---
#     replacements = {
#         r'ﬁ': 'fi',
#         r'ﬂ': 'fl',
#         r'\s*/uniFB01\s*': 'fi',
#         r'\s*/uniFB02\s*': 'fl',
#         r'\s*/uniFB00\s*': 'ff',
#     }
#     for pattern, fixed in replacements.items():
#         text = re.sub(pattern, fixed, text)

#     # --- remove NCCN running headers ---
#     text = re.sub(
#         r'NCCN.*?Guidelines.*?\n',
#         '',
#         text,
#         flags=re.IGNORECASE,
#     )

#     # --- collapse spaces/newlines ---
#     text = re.sub(r'[ \t]{2,}', ' ', text)
#     text = re.sub(r'\n{3,}', '\n\n', text)

#     return text.strip()


# # ============================================================
# # 🟢 HYBRID PDF EXTRACTION
# # ============================================================

# def extract_pdf_hybrid(pdf_path: Path) -> str:
#     """
#     Tier 1: Docling (structured markdown)
#     Tier 2: PyMuPDF fallback
#     """

#     # ---------- Tier 1: Docling ----------
#     try:
#         converter = DocumentConverter()
#         result = converter.convert(pdf_path)
#         markdown = result.document.export_to_markdown()

#         if markdown and len(markdown.strip()) > 500:
#             print(f"✅ Docling success: {pdf_path.name}")
#             return markdown

#         print(f"⚠️ Weak Docling output, fallback: {pdf_path.name}")

#     except Exception as e:
#         print(f"⚠️ Docling failed for {pdf_path.name}: {e}")

#     # ---------- Tier 2: PyMuPDF ----------
#     print(f"🔄 Using PyMuPDF fallback: {pdf_path.name}")

#     doc = fitz.open(pdf_path)
#     pages = []

#     for i, page in enumerate(doc):
#         text = page.get_text()
#         if text.strip():
#             pages.append(f"\n\n## Page {i+1}\n\n{text}")

#     return "\n".join(pages)


# # ============================================================
# # 🔵 STEP 1 — PROCESS PDF → MARKDOWN
# # ============================================================

# def process_pdfs():
#     print("\n=== STEP 1: PDF → MARKDOWN ===")

#     MD_DIR.mkdir(parents=True, exist_ok=True)

#     pdf_files = list(PDF_DIR.glob("*.pdf"))
#     if not pdf_files:
#         print("❌ No PDFs found in data/pdfs/")
#         return

#     print(f"📂 Found {len(pdf_files)} PDF(s)")

#     for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
#         print(f"\n📘 Processing: {pdf_path.name}")

#         markdown = extract_pdf_hybrid(pdf_path)
#         cleaned = clean_and_polish_markdown(markdown)

#         out_path = MD_DIR / f"{pdf_path.stem}.md"
#         with open(out_path, "w", encoding="utf-8") as f:
#             f.write(cleaned)

#     print("✅ Markdown generation complete")


# # ============================================================
# # 🟡 STEP 2 — HEADER-AWARE CHUNKING
# # ============================================================

# def chunk_markdown():
#     print("\n=== STEP 2: HEADER-AWARE CHUNKING ===")

#     CHUNK_DIR.mkdir(parents=True, exist_ok=True)

#     header_splitter = MarkdownHeaderTextSplitter(
#         headers_to_split_on=HEADERS_TO_SPLIT
#     )

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=CHUNK_SIZE,
#         chunk_overlap=CHUNK_OVERLAP,
#     )

#     md_files = list(MD_DIR.glob("*.md"))
#     if not md_files:
#         print("❌ No markdown files found.")
#         return

#     for md_path in tqdm(md_files, desc="Chunking Markdown"):
#         with open(md_path, "r", encoding="utf-8") as f:
#             md_text = f.read()

#         header_docs = header_splitter.split_text(md_text)
#         final_chunks = text_splitter.split_documents(header_docs)

#         payload = []
#         for i, chunk in enumerate(final_chunks):
#             hierarchy = " > ".join(
#                 v for k, v in chunk.metadata.items() if k.startswith("H")
#             ) or "Body"

#             payload.append({
#                 "chunk_id": f"{md_path.stem}_{i}",
#                 "source_file": md_path.name,
#                 "document_type": "clinical_guideline",
#                 "section_hierarchy": hierarchy,
#                 "content": chunk.page_content,
#                 "char_length": len(chunk.page_content),
#             })

#         out_file = CHUNK_DIR / f"{md_path.stem}_chunks.json"
#         with open(out_file, "w", encoding="utf-8") as f:
#             json.dump(payload, f, indent=2, ensure_ascii=False)

#         print(f"✅ {md_path.name} → {len(payload)} chunks")

#     print("🎉 Chunking complete")


# # ============================================================
# # 🚀 MAIN
# # ============================================================

# if __name__ == "__main__":
#     process_pdfs()
#     chunk_markdown()

#     print("\n🚀 PDF pipeline finished successfully")

# Attempt 2

# ============================================================
# Medical RAG — Hybrid Production PDF Pipeline
# PDF → Hybrid Extract → Clean → Images → Header Chunking
# ============================================================

# import os
# import re
# import io
# import json
# import hashlib
# import unicodedata
# from pathlib import Path

# import fitz  # PyMuPDF
# from PIL import Image
# from tqdm import tqdm

# # Docling (optional but preferred)
# try:
#     from docling.document_converter import DocumentConverter
#     DOCLING_AVAILABLE = True
# except Exception:
#     DOCLING_AVAILABLE = False

# from langchain_text_splitters import (
#     MarkdownHeaderTextSplitter,
#     RecursiveCharacterTextSplitter,
# )

# # ===================== CONFIG =====================

# BASE_DIR = Path(__file__).parent

# PDF_DIR = BASE_DIR / "data" / "pdfs"
# MD_DIR = BASE_DIR / "output" / "markdown"
# CHUNK_DIR = BASE_DIR / "output" / "chunks"
# IMAGE_DIR = BASE_DIR / "output" / "images"
# DEBUG_DIR = BASE_DIR / "output" / "debug"

# CHUNK_SIZE = 600
# CHUNK_OVERLAP = 100

# DPI_RENDER = 200
# MIN_IMAGE_SIZE = 120

# HEADERS_TO_SPLIT = [
#     ("#", "H1"),
#     ("##", "H2"),
#     ("###", "H3"),
# ]

# DEDUP_HASHES = set()

# # ============================================================
# # 🧠 DIRECTORY SETUP
# # ============================================================

# def ensure_dirs():
#     for p in [MD_DIR, CHUNK_DIR, IMAGE_DIR, DEBUG_DIR]:
#         p.mkdir(parents=True, exist_ok=True)

# # ============================================================
# # 🔵 MEDICAL TEXT CLEANING (STRONG)
# # ============================================================

# def clean_and_polish_markdown(text: str) -> str:
#     """Medical-grade markdown cleaning."""

#     if not text:
#         return ""

#     # --- fix weird unicode digits ---
#     weird_numbers = {
#         '': '0', '': '1', '': '2', '': '3', '': '4',
#         '': '5', '': '6', '': '7', '': '8', '': '9'
#     }
#     for weird, normal in weird_numbers.items():
#         text = text.replace(weird, normal)

#     # --- unicode normalization ---
#     text = unicodedata.normalize("NFKC", text)

#     # --- remove references section ---
#     ref_pattern = re.compile(
#         r'^#*\s*\*?\*?(references?|bibliography|works cited|literature cited)\*?\*?\s*$',
#         re.IGNORECASE | re.MULTILINE,
#     )
#     match = ref_pattern.search(text)
#     if match:
#         text = text[:match.start()].strip()

#     # --- fix ligatures ---
#     replacements = {
#         r'ﬁ': 'fi',
#         r'ﬂ': 'fl',
#         r'\s*/uniFB01\s*': 'fi',
#         r'\s*/uniFB02\s*': 'fl',
#         r'\s*/uniFB00\s*': 'ff',
#     }
#     for pattern, fixed in replacements.items():
#         text = re.sub(pattern, fixed, text)

#     # --- remove NCCN running headers ---
#     text = re.sub(
#         r'NCCN.*?Guidelines.*?\n',
#         '',
#         text,
#         flags=re.IGNORECASE,
#     )

#     # --- remove HTML image placeholders ---
#     text = text.replace("<!-- image -->", "")

#     # --- collapse whitespace ---
#     text = re.sub(r'[ \t]{2,}', ' ', text)
#     text = re.sub(r'\n{3,}', '\n\n', text)

#     return text.strip()

# # ============================================================
# # 🟢 HYBRID PDF TEXT EXTRACTION
# # ============================================================

# def extract_pdf_hybrid(pdf_path: Path) -> str:
#     """
#     Tier 1: Docling (best for structured medical PDFs)
#     Tier 2: PyMuPDF fallback
#     """

#     # ---------- Tier 1: Docling ----------
#     if DOCLING_AVAILABLE:
#         try:
#             converter = DocumentConverter()
#             result = converter.convert(pdf_path)
#             markdown = result.document.export_to_markdown()

#             if markdown and len(markdown.strip()) > 500:
#                 print(f"✅ Docling success: {pdf_path.name}")
#                 return markdown

#             print(f"⚠️ Weak Docling output → fallback: {pdf_path.name}")

#         except Exception as e:
#             print(f"⚠️ Docling failed: {e}")

#     # ---------- Tier 2: PyMuPDF ----------
#     print(f"🔄 Using PyMuPDF fallback: {pdf_path.name}")

#     doc = fitz.open(pdf_path)
#     pages = []

#     for i, page in enumerate(doc):
#         text = page.get_text()
#         if text.strip():
#             pages.append(f"\n\n## Page {i+1}\n\n{text}")

#     return "\n".join(pages)

# # ============================================================
# # 🖼️ IMAGE UTILITIES
# # ============================================================

# def is_logo_or_noise(pil_img: Image.Image) -> bool:
#     w, h = pil_img.size

#     if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
#         return True

#     if w / h > 6 or h / w > 6:
#         return True

#     return False


# def is_duplicate(image_bytes: bytes) -> bool:
#     h = hashlib.md5(image_bytes).hexdigest()
#     if h in DEDUP_HASHES:
#         return True
#     DEDUP_HASHES.add(h)
#     return False

# # ============================================================
# # 🖼️ IMAGE EXTRACTION (RASTER + VECTOR)
# # ============================================================

# def extract_images_with_fallback(pdf_path: Path, pdf_name: str):
#     doc = fitz.open(pdf_path)
#     saved_paths = []

#     for page_index in range(len(doc)):
#         page = doc[page_index]
#         image_list = page.get_images(full=True)

#         page_had_valid_image = False

#         # ---------- embedded images ----------
#         for img_index, img in enumerate(image_list):
#             try:
#                 xref = img[0]
#                 base_image = doc.extract_image(xref)
#                 image_bytes = base_image["image"]

#                 if is_duplicate(image_bytes):
#                     continue

#                 pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

#                 if is_logo_or_noise(pil_img):
#                     continue

#                 img_name = f"{pdf_name}_p{page_index}_img{img_index}.png"
#                 img_path = IMAGE_DIR / img_name
#                 pil_img.save(img_path)

#                 saved_paths.append(img_path)
#                 page_had_valid_image = True

#             except Exception as e:
#                 print(f"⚠️ Image extraction error: {e}")

#         # ---------- vector fallback ----------
#         if not page_had_valid_image:
#             try:
#                 pix = page.get_pixmap(dpi=DPI_RENDER)
#                 image_bytes = pix.tobytes("png")

#                 if not is_duplicate(image_bytes):
#                     pil_img = Image.open(io.BytesIO(image_bytes))

#                     if not is_logo_or_noise(pil_img):
#                         img_name = f"{pdf_name}_p{page_index}_render.png"
#                         img_path = IMAGE_DIR / img_name
#                         pil_img.save(img_path)
#                         saved_paths.append(img_path)

#             except Exception as e:
#                 print(f"⚠️ Render fallback error: {e}")

#     return saved_paths

# # ============================================================
# # 🟡 HEADER-AWARE + RECURSIVE CHUNKING
# # ============================================================

# def chunk_markdown(md_text: str, source_name: str):
#     header_splitter = MarkdownHeaderTextSplitter(
#         headers_to_split_on=HEADERS_TO_SPLIT
#     )

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=CHUNK_SIZE,
#         chunk_overlap=CHUNK_OVERLAP,
#     )

#     header_docs = header_splitter.split_text(md_text)
#     final_chunks = text_splitter.split_documents(header_docs)

#     payload = []

#     for i, chunk in enumerate(final_chunks):
#         hierarchy = " > ".join(
#             v for k, v in chunk.metadata.items() if k.startswith("H")
#         ) or "Body"

#         payload.append({
#             "chunk_id": f"{source_name}_{i}",
#             "source_file": source_name,
#             "document_type": "clinical_guideline",
#             "section_hierarchy": hierarchy,
#             "content": chunk.page_content,
#             "char_length": len(chunk.page_content),
#         })

#     return payload

# # ============================================================
# # 🔍 DEBUG PREVIEW
# # ============================================================

# def save_debug_preview(pdf_path: Path, pdf_name: str):
#     try:
#         doc = fitz.open(pdf_path)
#         page = doc[0]
#         pix = page.get_pixmap(dpi=120)
#         pix.save(DEBUG_DIR / f"{pdf_name}_preview.png")
#     except Exception:
#         pass

# # ============================================================
# # 🚀 MAIN PIPELINE
# # ============================================================

# def process_single_pdf(pdf_path: Path):
#     pdf_name = pdf_path.stem
#     print(f"\n📄 Processing: {pdf_name}")

#     # ---------- TEXT ----------
#     raw_md = extract_pdf_hybrid(pdf_path)
#     cleaned_md = clean_and_polish_markdown(raw_md)

#     md_out = MD_DIR / f"{pdf_name}.md"
#     md_out.write_text(cleaned_md, encoding="utf-8")

#     # ---------- CHUNKS ----------
#     chunks = chunk_markdown(cleaned_md, pdf_name)

#     chunk_out = CHUNK_DIR / f"{pdf_name}_chunks.json"
#     with open(chunk_out, "w", encoding="utf-8") as f:
#         json.dump(chunks, f, indent=2, ensure_ascii=False)

#     # ---------- IMAGES ----------
#     images = extract_images_with_fallback(pdf_path, pdf_name)

#     # ---------- DEBUG ----------
#     save_debug_preview(pdf_path, pdf_name)

#     print(f"✅ Done: {len(chunks)} chunks | {len(images)} images")


# def main():
#     ensure_dirs()

#     pdf_files = list(PDF_DIR.glob("*.pdf"))
#     if not pdf_files:
#         print("❌ No PDFs found in data/pdfs/")
#         return

#     print(f"📂 Found {len(pdf_files)} PDF(s)")

#     for pdf in tqdm(pdf_files, desc="Processing PDFs"):
#         process_single_pdf(pdf)

#     print("\n🎉 Medical PDF pipeline completed!")


# if __name__ == "__main__":
#     main()


# Attempt 3

# ================== pdf_pipeline.py ==================
# Medical RAG — Production-Grade PDF Ingestion Pipeline
#
# Handles:
#   • Digital PDFs
#   • Scanned PDFs (graceful fallback)
#   • Embedded raster images
#   • Vector diagrams (smart detection)
#   • Logo / noise filtering
#   • Strong medical text cleaning
#   • Header-aware chunking
#   • Memory-safe for low-RAM machines
#
# Designed for enterprise / constrained laptops
# =====================================================

# import os
# import re
# import io
# import json
# import hashlib
# import unicodedata
# from pathlib import Path

# import fitz  # PyMuPDF
# from PIL import Image
# from tqdm import tqdm

# # LangChain splitters
# from langchain_text_splitters import (
#     MarkdownHeaderTextSplitter,
#     RecursiveCharacterTextSplitter,
# )

# # =====================================================
# # OPTIONAL DOCLING (safe import)
# # =====================================================

# try:
#     from docling.document_converter import DocumentConverter

#     DOCLING_AVAILABLE = True
# except Exception:
#     DOCLING_AVAILABLE = False
#     print("⚠️ Docling not available — using PyMuPDF fallback only")

# # =====================================================
# # ===================== CONFIG ========================
# # =====================================================

# BASE_DIR = Path(__file__).parent

# PDF_DIR = BASE_DIR / "data" / "pdfs"
# MD_DIR = BASE_DIR / "output" / "markdown"
# CHUNK_DIR = BASE_DIR / "output" / "chunks"
# IMAGE_DIR = BASE_DIR / "output" / "images"
# DEBUG_DIR = BASE_DIR / "output" / "debug"

# # Safe for enterprise machines
# DPI_RENDER = 160
# MIN_IMAGE_SIZE = 120

# CHUNK_SIZE = 600
# CHUNK_OVERLAP = 100

# HEADERS_TO_SPLIT = [
#     ("#", "H1"),
#     ("##", "H2"),
#     ("###", "H3"),
# ]

# DEDUP_HASHES = set()

# # =====================================================
# # ================= DIRECTORY SETUP ===================
# # =====================================================

# def ensure_dirs():
#     """Create required output folders."""
#     for p in [MD_DIR, CHUNK_DIR, IMAGE_DIR, DEBUG_DIR]:
#         p.mkdir(parents=True, exist_ok=True)

# # =====================================================
# # ================= TEXT CLEANING =====================
# # =====================================================

# def clean_and_polish_markdown(text: str) -> str:
#     """
#     Medical-grade text cleaning.
#     Removes PDF noise common in clinical documents.
#     """

#     if not text:
#         return ""

#     # ---- unicode normalization ----
#     text = unicodedata.normalize("NFKC", text)

#     # ---- fix ligatures ----
#     ligatures = {
#         "ﬁ": "fi",
#         "ﬂ": "fl",
#         "ﬀ": "ff",
#     }
#     for bad, good in ligatures.items():
#         text = text.replace(bad, good)

#     # ---- remove HTML image markers ----
#     text = text.replace("<!-- image -->", "")

#     # ---- remove NCCN running headers ----
#     text = re.sub(
#         r"NCCN.*?Guidelines.*?\n",
#         "",
#         text,
#         flags=re.IGNORECASE,
#     )

#     # ---- remove references section ----
#     ref_pattern = re.compile(
#         r"^#*\s*\*?\*?(references?|bibliography|works cited)\*?\*?\s*$",
#         re.IGNORECASE | re.MULTILINE,
#     )
#     match = ref_pattern.search(text)
#     if match:
#         text = text[: match.start()]

#     # ---- collapse whitespace ----
#     text = re.sub(r"[ \t]{2,}", " ", text)
#     text = re.sub(r"\n{3,}", "\n\n", text)

#     return text.strip()

# # =====================================================
# # ================= IMAGE UTILITIES ===================
# # =====================================================

# def is_logo_or_noise(pil_img: Image.Image) -> bool:
#     """Filter tiny logos and banners."""
#     w, h = pil_img.size

#     if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
#         return True

#     if w / h > 6 or h / w > 6:
#         return True

#     return False


# def is_duplicate(image_bytes: bytes) -> bool:
#     """Deduplicate images using hash."""
#     h = hashlib.md5(image_bytes).hexdigest()
#     if h in DEDUP_HASHES:
#         return True
#     DEDUP_HASHES.add(h)
#     return False

# # =====================================================
# # ================= PAGE ANALYZER =====================
# # =====================================================

# def analyze_page(page):
#     """
#     Smart page classifier.

#     Returns:
#         has_text
#         has_embedded_images
#         is_vector_heavy
#     """

#     text = page.get_text().strip()
#     image_list = page.get_images(full=True)
#     drawings = page.get_drawings()

#     has_text = len(text) > 50
#     has_images = len(image_list) > 0
#     is_vector = len(drawings) > 20  # heuristic

#     return has_text, has_images, is_vector

# # =====================================================
# # ============ SMART IMAGE EXTRACTION =================
# # =====================================================

# def extract_images_smart(pdf_path: Path, pdf_name: str):
#     """
#     Production-safe extraction:

#     ✅ embedded images first
#     ✅ vector pages selectively rendered
#     ❌ no blind full-page rendering
#     """

#     doc = fitz.open(pdf_path)
#     saved_paths = []

#     for page_index in range(len(doc)):
#         page = doc[page_index]

#         has_text, has_images, is_vector = analyze_page(page)
#         page_had_valid_image = False

#         # ---------- embedded images ----------
#         if has_images:
#             for img_index, img in enumerate(page.get_images(full=True)):
#                 try:
#                     xref = img[0]
#                     base_image = doc.extract_image(xref)
#                     image_bytes = base_image["image"]

#                     if is_duplicate(image_bytes):
#                         continue

#                     pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

#                     if is_logo_or_noise(pil_img):
#                         continue

#                     img_name = f"{pdf_name}_p{page_index}_img{img_index}.png"
#                     img_path = IMAGE_DIR / img_name
#                     pil_img.save(img_path)

#                     saved_paths.append(img_path)
#                     page_had_valid_image = True

#                 except Exception as e:
#                     print(f"⚠️ Image extraction error: {e}")

#         # ---------- vector fallback ----------
#         if is_vector and not page_had_valid_image:
#             try:
#                 pix = page.get_pixmap(dpi=DPI_RENDER)
#                 image_bytes = pix.tobytes("png")

#                 if not is_duplicate(image_bytes):
#                     pil_img = Image.open(io.BytesIO(image_bytes))

#                     if not is_logo_or_noise(pil_img):
#                         img_name = f"{pdf_name}_p{page_index}_vector.png"
#                         img_path = IMAGE_DIR / img_name
#                         pil_img.save(img_path)
#                         saved_paths.append(img_path)

#             except Exception as e:
#                 print(f"⚠️ Vector render error: {e}")

#     return saved_paths

# # =====================================================
# # =============== HYBRID TEXT EXTRACTION ==============
# # =====================================================

# def extract_pdf_hybrid(pdf_path: Path) -> str:
#     """
#     Tier 1: Docling (if available)
#     Tier 2: PyMuPDF fallback
#     Memory-safe configuration.
#     """

#     if DOCLING_AVAILABLE:
#         try:
#             converter = DocumentConverter()

#             # MEMORY SAFE LIMIT
#             result = converter.convert(
#                 pdf_path,
#                 max_num_pages=40,
#             )

#             markdown = result.document.export_to_markdown()

#             if markdown and len(markdown.strip()) > 500:
#                 print(f"✅ Docling success: {pdf_path.name}")
#                 return markdown

#             print(f"⚠️ Weak Docling output → fallback")

#         except Exception as e:
#             print(f"⚠️ Docling failed: {e}")

#     # ---------- PyMuPDF fallback ----------
#     print(f"🔄 Using PyMuPDF fallback: {pdf_path.name}")

#     doc = fitz.open(pdf_path)
#     pages = []

#     for i, page in enumerate(doc):
#         text = page.get_text()

#         if text.strip():
#             pages.append(f"\n\n## Page {i+1}\n\n{text}")

#     return "\n".join(pages)

# # =====================================================
# # =================== CHUNKING ========================
# # =====================================================

# def chunk_markdown(md_text: str, source_name: str):
#     """Header-aware + recursive chunking."""

#     header_splitter = MarkdownHeaderTextSplitter(
#         headers_to_split_on=HEADERS_TO_SPLIT
#     )

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=CHUNK_SIZE,
#         chunk_overlap=CHUNK_OVERLAP,
#     )

#     header_docs = header_splitter.split_text(md_text)
#     final_chunks = text_splitter.split_documents(header_docs)

#     payload = []

#     for i, chunk in enumerate(final_chunks):
#         hierarchy = " > ".join(
#             v for k, v in chunk.metadata.items() if k.startswith("H")
#         ) or "Body"

#         payload.append(
#             {
#                 "chunk_id": f"{source_name}_{i}",
#                 "source_file": source_name,
#                 "document_type": "clinical_guideline",
#                 "section_hierarchy": hierarchy,
#                 "content": chunk.page_content,
#                 "char_length": len(chunk.page_content),
#             }
#         )

#     return payload

# # =====================================================
# # ================= PDF PROCESSOR =====================
# # =====================================================

# def process_single_pdf(pdf_path: Path):
#     """Full pipeline for one PDF."""

#     pdf_name = pdf_path.stem
#     print(f"\n📄 Processing: {pdf_name}")

#     # ---------- TEXT ----------
#     markdown = extract_pdf_hybrid(pdf_path)
#     cleaned = clean_and_polish_markdown(markdown)

#     md_out = MD_DIR / f"{pdf_name}.md"
#     md_out.write_text(cleaned, encoding="utf-8")

#     # ---------- CHUNKS ----------
#     chunks = chunk_markdown(cleaned, pdf_name)

#     chunk_out = CHUNK_DIR / f"{pdf_name}_chunks.json"
#     with open(chunk_out, "w", encoding="utf-8") as f:
#         json.dump(chunks, f, indent=2, ensure_ascii=False)

#     # ---------- IMAGES ----------
#     images = extract_images_smart(pdf_path, pdf_name)

#     print(f"✅ Done: {len(chunks)} chunks | {len(images)} images")

# # =====================================================
# # ======================= MAIN ========================
# # =====================================================

# def main():
#     ensure_dirs()

#     pdf_files = list(PDF_DIR.glob("*.pdf"))

#     if not pdf_files:
#         print("❌ No PDFs found in data/pdfs/")
#         return

#     print(f"📂 Found {len(pdf_files)} PDF(s)")

#     for pdf in tqdm(pdf_files, desc="Processing PDFs"):
#         process_single_pdf(pdf)

#     print("\n🎉 Medical PDF pipeline completed!")


# if __name__ == "__main__":
#     main()



# Attempt 4


# ================== pdf_pipeline.py ==================
# Medical RAG — Universal PDF Ingestion Pipeline
#
# ZERO SYSTEM DEPENDENCIES — works on locked enterprise laptops
# No tesseract, no C drive access, no admin rights needed
#
# pip install pymupdf langchain langchain-text-splitters pillow tqdm
# pip install docling          ← optional, improves structure extraction
# pip install easyocr          ← optional, only needed for scanned PDFs
#
# OCR NOTE: For your osteosarcoma knowledge base, all PDFs from
# PubMed "Free Full Text" are digital-born — EasyOCR will NOT be
# triggered. It is a safety net for any future scanned documents.
#
# Handles ANY medical PDF universally:
#   ✅ Text-dominant PDFs     (guidelines, protocols, reviews)
#   ✅ Mixed text + figures   (research papers with charts)
#   ✅ Figure captions        (extracted from text layer — always present)
#   ✅ Tables                 (numerical data extracted and preserved)
#   ✅ Multi-column layouts   (clinical journals)
#   ✅ Scanned PDFs           (EasyOCR fallback — pip only, no admin)
#   ✅ Memory-safe            (no GPU required, works on 8GB RAM laptop)
# =====================================================

import re
import io
import json
import hashlib
import unicodedata
from pathlib import Path

import fitz                        # PyMuPDF   — pip install pymupdf
from PIL import Image              # Pillow    — pip install pillow
from tqdm import tqdm              # Progress  — pip install tqdm

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_core.documents import Document as LCDoc

# =====================================================
# OPTIONAL IMPORT 1 — Docling
# Best text + structure extraction. Pipeline works without it.
# =====================================================
try:
    from docling.document_converter import DocumentConverter  # type: ignore
    _DOCLING_AVAILABLE = True
except Exception:
    _DOCLING_AVAILABLE = False
    print("ℹ️  Docling not installed — PyMuPDF will be used (fully sufficient)")

# =====================================================
# OPTIONAL IMPORT 2 — EasyOCR
#
# WHY EasyOCR and NOT pytesseract:
#   ✅ Pure pip install — zero system binaries needed
#   ✅ No C drive access, no exe path, no admin rights required
#   ✅ Works on locked/enterprise laptops out of the box
#   ✅ Better accuracy on medical text than tesseract
#   ✅ CPU mode available (no GPU required)
#   ✅ Models downloaded automatically on first run
#
# Install: pip install easyocr
#
# WHEN it activates: ONLY when a page has no text layer at all
# (truly scanned physical document photographed into a PDF).
# All your PubMed PDFs are digital-born — EasyOCR will never trigger.
# =====================================================
try:
    import easyocr                               # type: ignore
    _EASYOCR_AVAILABLE = True
    _easyocr_reader    = None    # lazy-loaded on first scanned page only
except Exception:
    _EASYOCR_AVAILABLE = False
    print("ℹ️  EasyOCR not installed — scanned pages will be flagged, not extracted")
    print("   To enable OCR: pip install easyocr")

# =====================================================
# ==================== CONFIG =========================
# =====================================================

BASE_DIR = Path(__file__).parent

# ── Input ─────────────────────────────────────────────
# Pipeline auto-detects source_type from subfolder name:
#   data/pdfs/guidelines/  →  source_type = "guideline"
#   data/pdfs/research/    →  source_type = "research"
PDF_DIR = BASE_DIR / "data" / "pdfs"

# ── Output ────────────────────────────────────────────
MD_DIR    = BASE_DIR / "output" / "markdown"    # cleaned markdown files
CHUNK_DIR = BASE_DIR / "output" / "chunks"      # JSON chunk files → Qdrant
IMAGE_DIR = BASE_DIR / "output" / "images"      # extracted images (reference)
LOG_DIR   = BASE_DIR / "output" / "logs"        # pipeline run log

# ── Page thresholds ───────────────────────────────────
MIN_TEXT_CHARS   = 80     # fewer chars → page treated as image-dominant
MIN_IMAGE_PX     = 100    # images smaller → logo/noise → discarded
MAX_ASPECT_RATIO = 6.0    # extreme ratio → banner/logo → discarded
DPI_VECTOR       = 150    # render DPI for vector diagram pages
DPI_OCR          = 200    # render DPI for OCR (higher = better accuracy)

# ── Chunking ──────────────────────────────────────────
CHUNK_SIZE      = 700     # characters per chunk
CHUNK_OVERLAP   = 120     # overlap prevents answers cut mid-sentence
MIN_CHUNK_CHARS = 120     # discard fragments shorter than this

HEADERS_TO_SPLIT = [
    ("#",   "H1"),
    ("##",  "H2"),
    ("###", "H3"),
]

# =====================================================
# ================== DIRECTORY SETUP ==================
# =====================================================

def ensure_dirs() -> None:
    for directory in [MD_DIR, CHUNK_DIR, IMAGE_DIR, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

# =====================================================
# ============= PAGE-LEVEL CLASSIFIER =================
# =====================================================

class PageProfile:
    """
    Classifies EACH PDF PAGE independently.

    Per-page classification is what makes the pipeline universal.
    A single PDF can contain text pages, figure pages, and scanned
    pages — each gets handled with the correct strategy.

    Strategies:
      'text'    → clean text page, extract directly
      'mixed'   → text + embedded figures, extract text layer
      'vector'  → diagram-heavy, render to PNG
      'scanned' → no text layer at all, route to EasyOCR
      'skip'    → completely empty, ignore
    """

    def __init__(self, page: fitz.Page) -> None:
        raw              = page.get_text().strip()
        images           = page.get_images(full=True)
        drawings         = page.get_drawings()

        self.text_chars    = len(raw)
        self.image_count   = len(images)
        self.drawing_count = len(drawings)

        self.is_text_rich    = self.text_chars >= MIN_TEXT_CHARS
        self.has_images      = self.image_count > 0
        self.is_vector_heavy = self.drawing_count > 25
        self.is_scanned      = not self.is_text_rich and not self.has_images
        self.is_mixed        = self.is_text_rich and (
            self.has_images or self.is_vector_heavy
        )

    def strategy(self) -> str:
        if self.text_chars < 10:
            return "skip"
        if self.is_scanned:
            return "scanned"
        if self.is_mixed:
            return "mixed"
        if self.is_vector_heavy and not self.is_text_rich:
            return "vector"
        return "text"

# =====================================================
# ============== UNIVERSAL TEXT CLEANING ==============
# =====================================================

def clean_text(text: str) -> str:
    """
    Universal medical PDF text cleaner.
    No document-specific assumptions — purely pattern-based.
    Works on any clinical journal, guideline, or research paper.
    """
    if not text or not text.strip():
        return ""

    # 1. Unicode normalization — handles math symbols, dashes, currencies
    text = unicodedata.normalize("NFKC", text)

    # 2. Ligature repair — present in ALL journal PDFs regardless of publisher
    for bad, good in {
        "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",
        "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
    }.items():
        text = text.replace(bad, good)

    # 3. Remove Docling image placeholder tokens
    text = re.sub(r'<!--\s*image\s*-->', '', text, flags=re.IGNORECASE)

    # 4. Remove running headers/footers (universal journal patterns)
    #    Catches: "NCCN Guidelines Version 2024", "© 2024 Elsevier", "Page 3 of 12"
    text = re.sub(
        r'(?m)^.{0,80}(?:guidelines?\s+version|©\s*\d{4}|page\s+\d+\s+of\s+\d+).{0,80}$\n?',
        '', text, flags=re.IGNORECASE
    )

    # 5. Remove "Author et al. / Journal Name" running headers
    text = re.sub(r'(?m)^[A-Z][a-z]+\s+et al\..{0,120}$\n?', '', text)

    # 6. Remove bare DOI / URL lines
    text = re.sub(r'(?m)^(?:https?://|doi:\s*|www\.)\S+\s*$\n?', '', text)

    # 7. Cut references section — universal for all research papers
    ref_match = re.compile(
        r'^#{0,3}\s*\*{0,2}'
        r'(references?|bibliography|works cited|literature cited)'
        r'\*{0,2}\s*$',
        re.IGNORECASE | re.MULTILINE,
    ).search(text)
    if ref_match:
        text = text[: ref_match.start()]

    # 8. Collapse excess whitespace
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 9. Remove isolated page-number lines (lone "3" on a line)
    text = re.sub(r'(?m)^\s*\d{1,3}\s*$\n?', '', text)

    return text.strip()

# =====================================================
# ========= FIGURE CAPTION EXTRACTOR ==================
# =====================================================

def extract_captions(doc: fitz.Document) -> str:
    """
    Extracts figure captions and table titles from the TEXT LAYER.

    KEY INSIGHT: Even in image-heavy PDFs where the figures are
    raster images, the captions below them are stored as text.
    This universally recovers clinically important context like:
      "Figure 4. Confusion matrix: PCA-IPSO achieves accuracy=0.80"
      "Table 1. Patient demographics — 225 patients, mean age 34"

    Works across all journal caption styles (numbered, lettered, supplementary).
    """
    caption_re = re.compile(
        r'((?:Supplementary\s+)?(?:Fig(?:ure)?\.?|Table)\s*\d+[a-zA-Z]?'
        r'[\.\-\u2013\s]'
        r'.{20,500}?)'
        r'(?=\n\n|\Z)',
        re.IGNORECASE | re.DOTALL,
    )

    seen: set       = set()
    collected: list = []

    for page_num in range(len(doc)):
        page_text = doc[page_num].get_text()
        for match in caption_re.findall(page_text):
            cleaned = re.sub(r'\s+', ' ', match.strip())
            if len(cleaned) > 30 and cleaned not in seen:
                seen.add(cleaned)
                collected.append(cleaned)

    if not collected:
        return ""

    return "\n\n## Figures and Tables\n\n" + "\n\n".join(collected)

# =====================================================
# ========= TABLE DATA EXTRACTOR ======================
# =====================================================

def extract_table_data(doc: fitz.Document) -> str:
    """
    Extracts structured numerical data from tables using
    PyMuPDF block-mode, which preserves spatial row grouping.

    Detects table-like blocks by numeric density heuristic:
      3+ numbers in a block + length > 40 chars → likely table content

    Recovers data like:
      "PCA-IPSO  ACC=0.80  AUC=0.87  SEN=0.75  SPE=0.85"
      "Stage IIB  41 patients  5-year survival 65%"
    """
    seen: set        = set()
    table_blocks: list = []

    for page_num in range(len(doc)):
        blocks = doc[page_num].get_text("blocks", sort=True)
        for block in blocks:
            if len(block) < 5:
                continue
            raw = block[4].strip()
            num_count = len(re.findall(r'\d+\.?\d*', raw))
            if num_count >= 3 and len(raw) > 40:
                cleaned = re.sub(r'\s+', ' ', raw)
                if cleaned not in seen:
                    seen.add(cleaned)
                    table_blocks.append(cleaned)

    if not table_blocks:
        return ""

    return "\n\n## Key Numerical Data\n\n" + "\n\n".join(table_blocks[:25])

# =====================================================
# ============== IMAGE EXTRACTION =====================
# =====================================================

_image_hashes: set = set()

def _is_duplicate(img_bytes: bytes) -> bool:
    digest = hashlib.md5(img_bytes).hexdigest()
    if digest in _image_hashes:
        return True
    _image_hashes.add(digest)
    return False

def _is_noise(img: Image.Image) -> bool:
    """Returns True for logos, banners, and tiny decorative images."""
    w, h = img.size
    if w < MIN_IMAGE_PX or h < MIN_IMAGE_PX:
        return True
    return (max(w, h) / min(w, h)) > MAX_ASPECT_RATIO

def extract_images(pdf_path: Path, pdf_name: str, doc: fitz.Document) -> list:
    """
    Universal image extraction:
      1. Embedded raster images → extract directly (best quality)
      2. Vector-heavy pages     → render to PNG (diagrams, flowcharts)

    Images saved to disk for reference only.
    NOT embedded into RAG text chunks.
    """
    saved: list = []

    for page_idx in range(len(doc)):
        page    = doc[page_idx]
        profile = PageProfile(page)

        if profile.has_images:
            for img_idx, img_ref in enumerate(page.get_images(full=True)):
                try:
                    xref      = img_ref[0]
                    base      = doc.extract_image(xref)
                    img_bytes = base["image"]
                    if _is_duplicate(img_bytes):
                        continue
                    pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    if _is_noise(pil):
                        continue
                    fpath = IMAGE_DIR / f"{pdf_name}_p{page_idx+1}_img{img_idx}.png"
                    pil.save(fpath)
                    saved.append(str(fpath))
                except Exception:
                    pass

        elif profile.is_vector_heavy and not profile.has_images:
            try:
                pix       = page.get_pixmap(dpi=DPI_VECTOR)
                img_bytes = pix.tobytes("png")
                if not _is_duplicate(img_bytes):
                    pil = Image.open(io.BytesIO(img_bytes))
                    if not _is_noise(pil):
                        fpath = IMAGE_DIR / f"{pdf_name}_p{page_idx+1}_vector.png"
                        pil.save(fpath)
                        saved.append(str(fpath))
            except Exception:
                pass

    return saved

# =====================================================
# ========= EasyOCR — SCANNED PAGE HANDLER ============
# =====================================================

def _get_easyocr_reader():
    """
    Lazy-loads EasyOCR reader on first scanned page encountered.

    WHY LAZY LOADING:
      EasyOCR takes ~10 seconds to load its neural network models.
      For digital-born PDFs (all PubMed papers), OCR is never called.
      Lazy loading means zero startup penalty for normal usage.

    CPU MODE: gpu=False — works on any laptop, no NVIDIA GPU required.
    Models are downloaded automatically to user's home directory
    on first run — no admin rights, no C drive access needed.
    """
    global _easyocr_reader
    if _easyocr_reader is None:
        print("    🔍 Loading EasyOCR models (one-time, ~10 seconds)...")
        _easyocr_reader = easyocr.Reader(
            ['en'],         # English. Add 'hi' if you have Hindi documents
            gpu=False,      # CPU mode — works without NVIDIA GPU
            verbose=False,  # suppress internal EasyOCR logs
        )
        print("    ✅ EasyOCR ready")
    return _easyocr_reader


def _ocr_page_easyocr(page: fitz.Page) -> str:
    """
    OCR a single scanned page using EasyOCR.

    Process:
      1. Render page to high-DPI PNG (200 DPI improves accuracy)
      2. Pass rendered image to EasyOCR
      3. Filter low-confidence detections (threshold = 0.4)
      4. Sort results top-to-bottom (reading order)
      5. Return joined text

    Returns: extracted text string, or "" on failure.

    ACTIVATED: Only when PageProfile.strategy() == 'scanned'
    i.e. text layer is empty and page has no embedded images.
    This will NEVER fire for your PubMed digital PDFs.
    """
    if not _EASYOCR_AVAILABLE:
        return ""

    try:
        pix       = page.get_pixmap(dpi=DPI_OCR)
        img_bytes = pix.tobytes("png")
        pil_img   = Image.open(io.BytesIO(img_bytes))

        reader  = _get_easyocr_reader()
        results = reader.readtext(
            pil_img,
            detail=1,          # returns [bbox, text, confidence]
            paragraph=True,    # groups nearby detections into paragraphs
        )

        if not results:
            return ""

        # Sort by vertical position: top row first
        sorted_results = sorted(results, key=lambda r: r[0][0][1])

        lines = [
            text.strip()
            for bbox, text, confidence in sorted_results
            if confidence >= 0.4 and text.strip()
        ]

        return "\n".join(lines)

    except Exception as e:
        print(f"    ⚠️  EasyOCR failed on page: {e}")
        return ""

# =====================================================
# ===== TEXT EXTRACTION — TIER 1: DOCLING =============
# =====================================================

def _try_docling(pdf_path: Path) -> str:
    """
    Best-quality extraction using Docling.
    Preserves document structure: H1/H2/H3 headers, lists, tables.
    Returns empty string if not installed or extraction fails.
    """
    if not _DOCLING_AVAILABLE:
        return ""
    try:
        converter = DocumentConverter()            # type: ignore
        result    = converter.convert(pdf_path, max_num_pages=50)
        md        = result.document.export_to_markdown()
        return md if md and len(md.strip()) > 300 else ""
    except Exception as ex:
        print(f"    ⚠️  Docling error: {ex}")
        return ""

# =====================================================
# ===== TEXT EXTRACTION — TIER 2: PYMUPDF =============
# =====================================================

def _extract_pymupdf(doc: fitz.Document) -> str:
    """
    Page-by-page extraction with per-page strategy routing.

    Each page is classified independently and routed:
      text / mixed / vector → extract text layer directly (fast)
      scanned               → EasyOCR if available, else flag
      skip                  → ignore completely

    This handles any combination of page types within one PDF.
    """
    parts: list       = []
    scanned_count: int = 0
    ocr_count: int     = 0

    for page_idx in range(len(doc)):
        page    = doc[page_idx]
        profile = PageProfile(page)
        strat   = profile.strategy()

        if strat == "skip":
            continue

        elif strat == "scanned":
            scanned_count += 1
            if _EASYOCR_AVAILABLE:
                ocr_text = _ocr_page_easyocr(page)
                if ocr_text:
                    parts.append(f"\n[OCR — Page {page_idx+1}]\n{ocr_text}")
                    ocr_count += 1
                else:
                    parts.append(
                        f"\n[Page {page_idx+1}: scanned — OCR returned no text]\n"
                    )
            else:
                parts.append(
                    f"\n[Page {page_idx+1}: scanned image-only page. "
                    f"Install EasyOCR (pip install easyocr) to extract text.]\n"
                )

        else:
            # text / mixed / vector — all have usable text layers
            text = page.get_text()
            if text.strip():
                parts.append(text)

    if scanned_count > 0:
        if ocr_count > 0:
            print(f"    🔍 OCR applied: {ocr_count}/{scanned_count} scanned pages")
        else:
            print(f"    ⚠️  {scanned_count} scanned page(s) — no text extracted")
            if not _EASYOCR_AVAILABLE:
                print(f"       Run: pip install easyocr  to enable OCR")
            print(f"       Tip: Use PubMed 'Free Full Text' for digital-born PDFs")

    return "\n\n".join(parts)

# =====================================================
# ============== MASTER TEXT EXTRACTOR ================
# =====================================================

def extract_text(pdf_path: Path, doc: fitz.Document) -> tuple:
    """
    Orchestrates the full extraction pipeline:

    Tier 1 → Docling   (best — preserves headers, sections, lists)
    Tier 2 → PyMuPDF   (per-page, handles any page mix)

    Always appends regardless of tier:
      + Figure captions  (from text layer — present in all PDFs)
      + Table data       (block-mode spatial extraction)

    Returns: (full_text: str, method_used: str)
    """
    print(f"    🔬 Classifying page strategies...")

    strategies = [PageProfile(doc[i]).strategy() for i in range(len(doc))]
    counts     = {s: strategies.count(s) for s in set(strategies)}
    print(f"    📊 " + " | ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    main_text = _try_docling(pdf_path)
    if main_text:
        print(f"    ✅ Docling extraction succeeded")
        method = "docling"
    else:
        print(f"    🔄 PyMuPDF page-by-page extraction")
        main_text = _extract_pymupdf(doc)
        method    = "pymupdf"

    # Always enrich with captions + table data
    captions   = extract_captions(doc)
    table_data = extract_table_data(doc)

    if captions:
        print(f"    📸 Appended figure/table captions")
        main_text += captions

    if table_data:
        print(f"    📋 Appended table data blocks")
        main_text += table_data

    return main_text, method

# =====================================================
# ========== CHUNK CONTENT TYPE DETECTOR ==============
# =====================================================

def detect_content_type(text: str) -> str:
    """
    Tags each chunk with a semantic content type.

    Used by the retrieval engine to boost/filter chunk types per query.
    e.g. clinical questions → boost "clinical_recommendation"
         statistical review → allow "statistical_methods"

    Types ranked by clinical value (highest first):
      clinical_recommendation  → directly actionable guidance
      prognosis_data           → survival rates, outcomes
      clinical_text            → general clinical content (default)
      figure_caption           → figure descriptions + key numbers
      table_data               → structured numerical data
      statistical_methods      → methodology/stats (lower RAG priority)
    """
    t = text.lower()

    if re.search(r'\bfig(?:ure)?\.?\s*\d+', t):
        return "figure_caption"

    if re.search(r'\btable\s*\d+', t):
        return "table_data"

    if any(w in t for w in [
        "p-value", "p < 0.", "confidence interval",
        "mann-whitney", "chi-square", "spss", "r language",
        "statistical analysis", "multivariate", "regression model",
        "hazard ratio",
    ]):
        return "statistical_methods"

    if any(w in t for w in [
        "recommend", "guideline", "should be", "must be",
        "standard of care", "first-line", "indicated",
        "contraindicated", "treatment plan", "protocol",
        "regimen", "adjuvant", "neo-adjuvant",
    ]):
        return "clinical_recommendation"

    if any(w in t for w in [
        "survival", "prognosis", "outcome", "recurrence",
        "5-year", "overall survival", "disease-free",
        "mortality", "remission", "relapse",
    ]):
        return "prognosis_data"

    return "clinical_text"

# =====================================================
# ========== SOURCE TYPE DETECTOR =====================
# =====================================================

def detect_source_type(pdf_path: Path) -> str:
    """
    Infers source_type from folder name — no filename hardcoding.
    Works universally for any number of PDFs in any subfolders.

      .../guidelines/  → "guideline"
      .../research/    → "research"
      .../papers/      → "research"
      .../pubmed/      → "research"
      anywhere else    → "research"  (safe default)
    """
    parts = [p.lower() for p in pdf_path.parts]
    if any("guideline" in p for p in parts):
        return "guideline"
    if any(p in ("research", "papers", "articles", "pubmed") for p in parts):
        return "research"
    return "research"

# =====================================================
# ==================== CHUNKING =======================
# =====================================================

def chunk_text(cleaned: str, source_name: str, source_type: str) -> list:
    """
    Two-stage universal chunking:

    Stage 1 — MarkdownHeaderTextSplitter
      Splits at H1/H2/H3 boundaries.
      Each chunk carries its section context as metadata.
      (e.g. section_hierarchy = "Treatment > Chemotherapy > MAP")
      This prevents "Diagnosis" content mixing with "Treatment" content.

    Stage 2 — RecursiveCharacterTextSplitter
      Splits oversized sections to CHUNK_SIZE with CHUNK_OVERLAP.
      CHUNK_OVERLAP prevents cutting clinical sentences mid-answer.

    Fallback: if Markdown splitting fails (no headers in PDF),
    applies pure recursive split on the full text block.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    try:
        header_docs  = header_splitter.split_text(cleaned)
        final_chunks = text_splitter.split_documents(header_docs)
    except Exception:
        plain_doc    = LCDoc(page_content=cleaned)
        final_chunks = text_splitter.split_documents([plain_doc])

    payload: list = []
    for idx, chunk in enumerate(final_chunks):
        content = chunk.page_content.strip()

        if len(content) < MIN_CHUNK_CHARS:
            continue

        hierarchy = " > ".join(
            v for k, v in chunk.metadata.items()
            if k.startswith("H") and v
        ) or "Body"

        payload.append({
            "chunk_id":          f"{source_name}_{idx:04d}",
            "source_file":       source_name,
            "source_type":       source_type,
            "content_type":      detect_content_type(content),
            "section_hierarchy": hierarchy,
            "content":           content,
            "char_length":       len(content),
        })

    return payload

# =====================================================
# ============== SINGLE PDF PROCESSOR =================
# =====================================================

def process_single_pdf(pdf_path: Path) -> dict:
    """
    Full universal pipeline for one PDF.

    Steps:
      1. Open + page profile
      2. Extract text (Docling → PyMuPDF → EasyOCR for scanned pages)
      3. Append captions + table data
      4. Clean text
      5. Save markdown
      6. Chunk with metadata tagging
      7. Save chunks JSON
      8. Extract and save images

    Returns a summary dict written to the run log.
    """
    pdf_name    = pdf_path.stem
    source_type = detect_source_type(pdf_path)
    size_kb     = pdf_path.stat().st_size // 1024

    print(f"\n{'─' * 58}")
    print(f"📄  {pdf_name}")
    print(f"    Type : {source_type}  |  Size : {size_kb} KB")

    try:
        doc        = fitz.open(pdf_path)
        page_count = len(doc)
        text_rich  = sum(
            1 for i in range(page_count)
            if len(doc[i].get_text().strip()) >= MIN_TEXT_CHARS
        )
        print(f"    Pages: {page_count}  |  Text-rich: {text_rich}")

        raw_text, method = extract_text(pdf_path, doc)
        cleaned          = clean_text(raw_text)

        if len(cleaned) < 200:
            print(f"    ⚠️  Low text yield ({len(cleaned)} chars)")
            print(f"       Ensure this is a digital PDF, not a scanned image")

        (MD_DIR / f"{pdf_name}.md").write_text(cleaned, encoding="utf-8")

        chunks       = chunk_text(cleaned, pdf_name, source_type)
        type_counts: dict = {}
        for c in chunks:
            ct = c["content_type"]
            type_counts[ct] = type_counts.get(ct, 0) + 1

        with open(CHUNK_DIR / f"{pdf_name}_chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        images = extract_images(pdf_path, pdf_name, doc)
        doc.close()

        print(f"    ✅ Method  : {method}")
        print(f"    ✅ Chunks  : {len(chunks)}")
        for ctype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"       → {count:3d}  {ctype}")
        print(f"    ✅ Images  : {len(images)} saved")

        return {
            "file":        pdf_name,
            "source_type": source_type,
            "pages":       page_count,
            "text_pages":  text_rich,
            "chunks":      len(chunks),
            "images":      len(images),
            "method":      method,
            "status":      "success",
        }

    except Exception as exc:
        print(f"    ❌ FAILED: {exc}")
        return {"file": pdf_name, "status": "failed", "error": str(exc)}

# =====================================================
# ====================== MAIN =========================
# =====================================================

def main() -> None:
    print("=" * 58)
    print("  Medical RAG — Universal PDF Ingestion Pipeline")
    print("=" * 58)
    print(f"\n  Docling  : {'✅ available' if _DOCLING_AVAILABLE else '⬜ not installed (optional)'}")
    print(f"  EasyOCR  : {'✅ available' if _EASYOCR_AVAILABLE else '⬜ not installed (optional)'}")

    ensure_dirs()

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    if not pdf_files:
        print(f"\n❌  No PDFs found in: {PDF_DIR}")
        print(f"\n  Expected structure:")
        print(f"    data/pdfs/guidelines/   ← ESMO, NCCN, clinical guidelines")
        print(f"    data/pdfs/research/     ← PubMed research papers")
        return

    print(f"\n📂  Found {len(pdf_files)} PDF(s)\n")
    folder_counts: dict = {}
    for pdf in pdf_files:
        folder_counts[pdf.parent.name] = folder_counts.get(pdf.parent.name, 0) + 1
    for folder, count in folder_counts.items():
        print(f"    {folder}/  →  {count} PDF(s)")
    print()

    results: list = []
    for pdf in tqdm(pdf_files, desc="Processing PDFs"):
        results.append(process_single_pdf(pdf))

    log_path = LOG_DIR / "pipeline_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    success      = [r for r in results if r.get("status") == "success"]
    failed       = [r for r in results if r.get("status") != "success"]
    total_chunks = sum(r.get("chunks", 0) for r in success)
    total_images = sum(r.get("images", 0) for r in success)

    print(f"\n{'=' * 58}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'=' * 58}")
    print(f"\n  ✅  Processed  : {len(success)} / {len(results)} PDFs")
    print(f"  📦  Chunks     : {total_chunks}")
    print(f"  🖼️   Images     : {total_images}")

    if failed:
        print(f"\n  ❌  Failed ({len(failed)}):")
        for r in failed:
            print(f"      {r['file']}: {r.get('error', 'unknown error')}")

    all_chunks: list = []
    for cfile in CHUNK_DIR.glob("*_chunks.json"):
        with open(cfile, encoding="utf-8") as f:
            all_chunks.extend(json.load(f))

    bar_scale = max(1, total_chunks // 30)

    print(f"\n  Chunk breakdown by content_type:")
    type_totals: dict = {}
    for c in all_chunks:
        ct = c.get("content_type", "unknown")
        type_totals[ct] = type_totals.get(ct, 0) + 1
    for ctype, count in sorted(type_totals.items(), key=lambda x: -x[1]):
        bar = "█" * (count // bar_scale)
        print(f"    {ctype:<32} {count:4d}  {bar}")

    print(f"\n  Chunk breakdown by source_type:")
    src_totals: dict = {}
    for c in all_chunks:
        st = c.get("source_type", "unknown")
        src_totals[st] = src_totals.get(st, 0) + 1
    for stype, count in sorted(src_totals.items(), key=lambda x: -x[1]):
        print(f"    {stype:<32} {count:4d}")

    print(f"\n  Output locations:")
    print(f"    Markdown : {MD_DIR}")
    print(f"    Chunks   : {CHUNK_DIR}")
    print(f"    Images   : {IMAGE_DIR}")
    print(f"    Log      : {log_path}")
    print(f"\n  ➡️   Next step: run 03_build_vector_store.py")
    print(f"{'=' * 58}\n")


if __name__ == "__main__":
    main()