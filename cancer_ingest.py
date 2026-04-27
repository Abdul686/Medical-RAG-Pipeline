# ================== cancer_ingestion.py ==================
# Osteosarcoma RAG — Merged Universal Ingestion Pipeline
#
# Combines the best of:
#   cancer_ingestion.py  — unicode digit fix, /uniFB codes, word stitching,
#                          embedded Qdrant ingestion, BGE embeddings
#   pdf_pipeline.py      — Docling fallback, page classification, caption
#                          extraction, content_type tagging, source_type,
#                          header removal, persistence fix
#
# pip install pymupdf pillow tqdm docling easyocr
# pip install langchain langchain-text-splitters langchain-core
# pip install langchain-huggingface langchain-qdrant
# pip install sentence-transformers qdrant-client
#
# Folder structure:
#   data/pdfs/guidelines/   ←  ESMO, NCCN guidelines
#   data/pdfs/research/     ←  PubMed research papers
# ==========================================================

import os
import re
import io
import json
import hashlib
import unicodedata
from pathlib import Path

import fitz                         # PyMuPDF   — pip install pymupdf
from PIL import Image               # Pillow    — pip install pillow
from tqdm import tqdm               # Progress  — pip install tqdm

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_core.documents import Document as LCDoc
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

# ─── Optional: Docling ────────────────────────────────────
try:
    from docling.document_converter import DocumentConverter  # type: ignore
    _DOCLING = True
except Exception:
    _DOCLING = False
    print("ℹ️  Docling not installed — PyMuPDF fallback will be used")

# ─── Optional: EasyOCR (for scanned PDFs only) ────────────
try:
    import easyocr                                            # type: ignore
    _EASYOCR = True
    _ocr_reader = None      # lazy-loaded only when a scanned page is found
except Exception:
    _EASYOCR = False

# ==========================================================
# ======================= CONFIG ===========================
# ==========================================================

BASE_DIR = Path(__file__).parent

# ── Input ──────────────────────────────────────────────────
# Subfolder name auto-sets source_type:
#   data/pdfs/guidelines/ → "guideline"
#   data/pdfs/research/   → "research"
PDF_DIR = BASE_DIR / "data" / "pdfs"

# ── Intermediate outputs ───────────────────────────────────
MD_DIR    = BASE_DIR / "output" / "markdown"   # cleaned .md files
CHUNK_DIR = BASE_DIR / "output" / "chunks"     # .json chunk files
IMAGE_DIR = BASE_DIR / "output" / "images"     # extracted images
LOG_DIR   = BASE_DIR / "output" / "logs"       # run log

# ── Qdrant — persistent local database ─────────────────────
# Single shared Qdrant path, TWO separate collections inside it.
# IMPORTANT: Copy QDRANT_DIR + both collection names to cancer_retrieval.py
#
# Collection routing is automatic — driven by folder name:
#   data/pdfs/guidelines/ → COLLECTION_GUIDELINES  (ESMO, NCCN, WHO)
#   data/pdfs/research/   → COLLECTION_RESEARCH    (PubMed papers)
#
# WHY two collections:
#   Retrieval can target each independently:
#     "What does ESMO recommend?"  → search COLLECTION_GUIDELINES only
#     "What are cisplatin effects?" → search COLLECTION_RESEARCH only
#     "Everything about Stage IIB"  → search BOTH and merge results
#
QDRANT_DIR           = BASE_DIR / "vector_db" / "qdrant_store"
COLLECTION_GUIDELINES = "clinical_guidelines"   # ESMO, NCCN, WHO PDFs
COLLECTION_RESEARCH   = "research_articles"     # PubMed papers
EMBEDDING_MODEL       = "BAAI/bge-base-en-v1.5"  # 768-dim, CPU-friendly

# Maps source_type string → collection name
# If you add a new source type, add it here
COLLECTION_MAP = {
    "guideline": COLLECTION_GUIDELINES,
    "research":  COLLECTION_RESEARCH,
}

# ── Page classification ────────────────────────────────────
MIN_TEXT_CHARS   = 80
MIN_IMAGE_PX     = 100
MAX_ASPECT_RATIO = 6.0
DPI_VECTOR       = 150
DPI_OCR          = 200

# ── Chunking ───────────────────────────────────────────────
CHUNK_SIZE      = 1000    # kept from cancer_ingestion.py (good for dense clinical text)
CHUNK_OVERLAP   = 150     # kept from cancer_ingestion.py
MIN_CHUNK_CHARS = 120     # from pdf_pipeline.py — filters fragments

HEADERS_TO_SPLIT = [("#", "H1"), ("##", "H2"), ("###", "H3")]

# ==========================================================
# ================= DIRECTORY SETUP ========================
# ==========================================================

def ensure_dirs() -> None:
    for d in [MD_DIR, CHUNK_DIR, IMAGE_DIR, LOG_DIR, QDRANT_DIR]:
        d.mkdir(parents=True, exist_ok=True)

# ==========================================================
# ================ PAGE CLASSIFIER =========================
# ==========================================================

class PageProfile:
    """
    Classifies each PDF page independently.
    Per-page strategy is what makes the pipeline handle any document.
    """

    def __init__(self, page: fitz.Page) -> None:
        raw              = page.get_text().strip()
        self.text_chars    = len(raw)
        self.image_count   = len(page.get_images(full=True))
        self.drawing_count = len(page.get_drawings())
        self.is_text_rich    = self.text_chars >= MIN_TEXT_CHARS
        self.has_images      = self.image_count > 0
        self.is_vector_heavy = self.drawing_count > 25
        self.is_scanned      = not self.is_text_rich and not self.has_images
        self.is_mixed        = self.is_text_rich and (self.has_images or self.is_vector_heavy)

    def strategy(self) -> str:
        if self.text_chars < 10:     return "skip"
        if self.is_scanned:          return "scanned"
        if self.is_mixed:            return "mixed"
        if self.is_vector_heavy:     return "vector"
        return "text"

# ==========================================================
# ================== TEXT CLEANING =========================
# ==========================================================

def clean_text(text: str) -> str:
    """
    Merged cleaning from BOTH pipelines.

    From cancer_ingestion.py:
      ✅ Mathematical unicode digit map (LaTeX math mode artifacts)
      ✅ /uniFB01 raw Docling glyph codes
      ✅ /C15, /C19, /C20 encoding artifacts
      ✅ Broken word stitching after ligature repair

    From pdf_pipeline.py:
      ✅ Running header / footer removal
      ✅ Author et al. header removal
      ✅ DOI / URL line removal
      ✅ Standalone page number removal
    """
    if not text or not text.strip():
        return ""

    # ── 1. Mathematical bold digit repair (cancer_ingestion.py) ──
    # LaTeX math mode produces these in many research PDFs
    # NFKC alone does not reliably normalize all variants
    math_digits = {
        '\U0001D7CE': '0', '\U0001D7CF': '1', '\U0001D7D0': '2',
        '\U0001D7D1': '3', '\U0001D7D2': '4', '\U0001D7D3': '5',
        '\U0001D7D4': '6', '\U0001D7D5': '7', '\U0001D7D6': '8',
        '\U0001D7D7': '9',
        # Sans-serif bold digits
        '\U0001D7EC': '0', '\U0001D7ED': '1', '\U0001D7EE': '2',
        '\U0001D7EF': '3', '\U0001D7F0': '4', '\U0001D7F1': '5',
        '\U0001D7F2': '6', '\U0001D7F3': '7', '\U0001D7F4': '8',
        '\U0001D7F5': '9',
    }
    for weird, normal in math_digits.items():
        text = text.replace(weird, normal)

    # ── 2. Unicode normalization ──────────────────────────────────
    text = unicodedata.normalize("NFKC", text)

    # ── 3. Raw Docling glyph codes (cancer_ingestion.py) ─────────
    # These appear when Docling cannot decode specific font encodings
    glyph_codes = {
        r'\s*/uniFB01\s*': 'fi',   # fi ligature
        r'\s*/uniFB02\s*': 'fl',   # fl ligature
        r'\s*/uniFB00\s*': 'ff',   # ff ligature
        r'\s*/uniFB03\s*': 'ffi',  # ffi ligature
        r'\s*/uniFB04\s*': 'ffl',  # ffl ligature
        r'\s*/uniF642\s*': '%',    # percent sign
        r'\s*/C15\s*':    '-',     # soft hyphen / dash
        r'\s*/C19\s*':    'e',     # encoded 'e'
        r'\s*/C20\s*':    'c',     # encoded 'c'
        r'\s*/C211\s*':   ' ',     # space encoding
    }
    for pattern, fixed in glyph_codes.items():
        text = re.sub(pattern, fixed, text)

    # ── 4. Unicode ligature characters (both pipelines) ───────────
    for bad, good in {
        'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff',
        'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st',
    }.items():
        text = text.replace(bad, good)

    # ── 5. Broken word stitching (cancer_ingestion.py) ────────────
    # Fixes: "ef  fi  cacy" → "efficacy" after ligature repair
    text = re.sub(r'([a-zA-Z]+)\s+(fi|fl|ff|ffi|ffl)\s+([a-zA-Z]+)', r'\1\2\3', text)
    text = re.sub(r'([a-zA-Z]+)\s+(fi|fl|ff|ffi|ffl)(?=[a-zA-Z])',    r'\1\2',   text)
    text = re.sub(r'(?<=[a-zA-Z])(fi|fl|ff|ffi|ffl)\s+([a-zA-Z]+)',   r'\1\2',   text)

    # ── 6. Remove Docling image placeholder tokens ────────────────
    text = re.sub(r'<!--\s*image\s*-->', '', text, flags=re.IGNORECASE)

    # ── 7. Remove running journal headers/footers (pdf_pipeline.py) ──
    text = re.sub(
        r'(?m)^.{0,80}(?:guidelines?\s+version|©\s*\d{4}|page\s+\d+\s+of\s+\d+).{0,80}$\n?',
        '', text, flags=re.IGNORECASE
    )

    # ── 8. Remove "Author et al. / Journal" running headers ───────
    text = re.sub(r'(?m)^[A-Z][a-z]+\s+et al\..{0,120}$\n?', '', text)

    # ── 9. Remove bare DOI / URL lines ────────────────────────────
    text = re.sub(r'(?m)^(?:https?://|doi:\s*|www\.)\S+\s*$\n?', '', text)

    # ── 10. Cut references section ────────────────────────────────
    ref_match = re.compile(
        r'^#{0,3}\s*\*{0,2}(references?|bibliography|works cited|literature cited)\*{0,2}\s*$',
        re.IGNORECASE | re.MULTILINE,
    ).search(text)
    if ref_match:
        text = text[: ref_match.start()]

    # ── 11. Collapse whitespace ───────────────────────────────────
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # ── 12. Remove isolated page-number lines ─────────────────────
    text = re.sub(r'(?m)^\s*\d{1,3}\s*$\n?', '', text)

    return text.strip()

# ==========================================================
# ============== FIGURE CAPTION EXTRACTOR ==================
# ==========================================================

def extract_captions(doc: fitz.Document) -> str:
    """
    Recovers figure captions from the TEXT LAYER.
    Captions are always stored as text even when figures are raster images.
    """
    caption_re = re.compile(
        r'((?:Supplementary\s+)?(?:Fig(?:ure)?\.?|Table)\s*\d+[a-zA-Z]?'
        r'[\.\-\u2013\s].{20,500}?)'
        r'(?=\n\n|\Z)',
        re.IGNORECASE | re.DOTALL,
    )
    seen: set       = set()
    collected: list = []

    for page_num in range(len(doc)):
        for match in caption_re.findall(doc[page_num].get_text()):
            cleaned = re.sub(r'\s+', ' ', match.strip())
            if len(cleaned) > 30 and cleaned not in seen:
                seen.add(cleaned)
                collected.append(cleaned)

    return ("\n\n## Figures and Tables\n\n" + "\n\n".join(collected)) if collected else ""

# ==========================================================
# ============== TABLE DATA EXTRACTOR ======================
# ==========================================================

def extract_table_data(doc: fitz.Document) -> str:
    """
    Extracts numerical table content using PyMuPDF block-mode.
    Recovers data like: "PCA-IPSO  ACC=0.80  AUC=0.87  SEN=0.75"
    """
    seen: set   = set()
    blocks: list = []

    for page_num in range(len(doc)):
        for block in doc[page_num].get_text("blocks", sort=True):
            if len(block) < 5:
                continue
            raw = block[4].strip()
            if len(re.findall(r'\d+\.?\d*', raw)) >= 3 and len(raw) > 40:
                cleaned = re.sub(r'\s+', ' ', raw)
                if cleaned not in seen:
                    seen.add(cleaned)
                    blocks.append(cleaned)

    return ("\n\n## Key Numerical Data\n\n" + "\n\n".join(blocks[:25])) if blocks else ""

# ==========================================================
# ================ IMAGE EXTRACTION ========================
# ==========================================================

_img_hashes: set = set()

def _dedup(b: bytes) -> bool:
    h = hashlib.md5(b).hexdigest()
    if h in _img_hashes: return True
    _img_hashes.add(h); return False

def _noise(img: Image.Image) -> bool:
    w, h = img.size
    return w < MIN_IMAGE_PX or h < MIN_IMAGE_PX or (max(w,h)/min(w,h)) > MAX_ASPECT_RATIO

def extract_images(pdf_path: Path, name: str, doc: fitz.Document) -> list:
    saved = []
    for idx in range(len(doc)):
        page = doc[idx]; p = PageProfile(page)
        if p.has_images:
            for ii, ref in enumerate(page.get_images(full=True)):
                try:
                    b = doc.extract_image(ref[0])["image"]
                    if _dedup(b): continue
                    pil = Image.open(io.BytesIO(b)).convert("RGB")
                    if _noise(pil): continue
                    fp = IMAGE_DIR / f"{name}_p{idx+1}_img{ii}.png"
                    pil.save(fp); saved.append(str(fp))
                except Exception: pass
        elif p.is_vector_heavy:
            try:
                b = page.get_pixmap(dpi=DPI_VECTOR).tobytes("png")
                if not _dedup(b):
                    pil = Image.open(io.BytesIO(b))
                    if not _noise(pil):
                        fp = IMAGE_DIR / f"{name}_p{idx+1}_vector.png"
                        pil.save(fp); saved.append(str(fp))
            except Exception: pass
    return saved

# ==========================================================
# ==================== EASYOCR =============================
# ==========================================================

def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        print("    🔍 Loading EasyOCR (one-time ~10s)...")
        _ocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _ocr_reader

def _ocr_page(page: fitz.Page) -> str:
    if not _EASYOCR: return ""
    try:
        pil = Image.open(io.BytesIO(page.get_pixmap(dpi=DPI_OCR).tobytes("png")))
        results = _get_ocr().readtext(pil, detail=1, paragraph=True)
        lines = [t.strip() for _, t, c in sorted(results, key=lambda r: r[0][0][1]) if c >= 0.4 and t.strip()]
        return "\n".join(lines)
    except Exception: return ""

# ==========================================================
# ================== TEXT EXTRACTION =======================
# ==========================================================

def _try_docling(pdf_path: Path) -> str:
    if not _DOCLING: return ""
    try:
        result = DocumentConverter().convert(pdf_path, max_num_pages=50)  # type: ignore
        md = result.document.export_to_markdown()
        return md if md and len(md.strip()) > 300 else ""
    except Exception as e:
        print(f"    ⚠️  Docling error: {e}"); return ""

def _pymupdf_extract(doc: fitz.Document) -> str:
    parts = []; scanned = 0; ocr_done = 0
    for i in range(len(doc)):
        page = doc[i]; s = PageProfile(page).strategy()
        if s == "skip":
            continue
        elif s == "scanned":
            scanned += 1
            if _EASYOCR:
                t = _ocr_page(page)
                parts.append(f"\n[OCR p{i+1}]\n{t}" if t else f"\n[p{i+1}: OCR empty]\n")
                if t: ocr_done += 1
            else:
                parts.append(f"\n[p{i+1}: scanned — install easyocr to extract]\n")
        else:
            t = page.get_text()
            if t.strip(): parts.append(t)
    if scanned:
        print(f"    🔍 Scanned pages: {scanned} found, {ocr_done} OCR'd")
    return "\n\n".join(parts)

def extract_text(pdf_path: Path, doc: fitz.Document) -> tuple:
    strats  = [PageProfile(doc[i]).strategy() for i in range(len(doc))]
    counts  = {s: strats.count(s) for s in set(strats)}
    print("    📊 " + " | ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    text = _try_docling(pdf_path)
    method = "docling" if text else "pymupdf"
    if not text:
        print("    🔄 PyMuPDF fallback")
        text = _pymupdf_extract(doc)
    else:
        print("    ✅ Docling succeeded")

    caps  = extract_captions(doc)
    tabs  = extract_table_data(doc)
    if caps:  print("    📸 Captions appended"); text += caps
    if tabs:  print("    📋 Table data appended"); text += tabs

    return text, method

# ==========================================================
# ================ CONTENT TYPE TAGGING ====================
# ==========================================================

def detect_content_type(text: str) -> str:
    t = text.lower()
    if re.search(r'\bfig(?:ure)?\.?\s*\d+', t):          return "figure_caption"
    if re.search(r'\btable\s*\d+', t):                    return "table_data"
    if any(w in t for w in [
        "p-value","p < 0.","confidence interval","mann-whitney",
        "chi-square","spss","r language","statistical analysis",
        "multivariate","regression model","hazard ratio",
    ]):                                                    return "statistical_methods"
    if any(w in t for w in [
        "recommend","guideline","should be","must be","standard of care",
        "first-line","indicated","contraindicated","treatment plan",
        "protocol","regimen","adjuvant","neo-adjuvant",
    ]):                                                    return "clinical_recommendation"
    if any(w in t for w in [
        "survival","prognosis","outcome","recurrence","5-year",
        "overall survival","disease-free","mortality","remission","relapse",
    ]):                                                    return "prognosis_data"
    return "clinical_text"

def detect_source_type(pdf_path: Path) -> str:
    parts = [p.lower() for p in pdf_path.parts]
    if any("guideline" in p for p in parts): return "guideline"
    if any(p in ("research","papers","articles","pubmed") for p in parts): return "research"
    return "research"

# ==========================================================
# ====================== CHUNKING ==========================
# ==========================================================

def chunk_text(cleaned: str, source_name: str, source_type: str) -> list:
    """
    Two-stage chunking — same approach as cancer_ingestion.py
    but adds: content_type, source_type, char_length, min-length filter.
    """
    h_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS_TO_SPLIT)
    t_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    try:
        chunks = t_splitter.split_documents(h_splitter.split_text(cleaned))
    except Exception:
        chunks = t_splitter.split_documents([LCDoc(page_content=cleaned)])

    payload = []
    for i, chunk in enumerate(chunks):
        content = chunk.page_content.strip()
        if len(content) < MIN_CHUNK_CHARS:
            continue
        hierarchy = " > ".join(v for k, v in chunk.metadata.items() if k.startswith("H") and v) or "Body"
        payload.append({
            "chunk_id":          f"{source_name}_{i:04d}",
            "source_file":       source_name,
            "source_type":       source_type,
            "content_type":      detect_content_type(content),
            "section_hierarchy": hierarchy,
            "content":           content,
            "char_length":       len(content),
        })
    return payload

# ==========================================================
# =============== SINGLE PDF PROCESSOR =====================
# ==========================================================

def process_single_pdf(pdf_path: Path) -> dict:
    name        = pdf_path.stem
    source_type = detect_source_type(pdf_path)
    print(f"\n{'─'*58}")
    print(f"📄  {name}")
    print(f"    Type: {source_type}  |  Size: {pdf_path.stat().st_size//1024} KB")

    try:
        doc        = fitz.open(pdf_path)
        page_count = len(doc)
        text_rich  = sum(1 for i in range(page_count) if len(doc[i].get_text().strip()) >= MIN_TEXT_CHARS)
        print(f"    Pages: {page_count}  |  Text-rich: {text_rich}")

        raw, method = extract_text(pdf_path, doc)
        cleaned     = clean_text(raw)

        if len(cleaned) < 200:
            print(f"    ⚠️  Low text yield ({len(cleaned)} chars)")

        (MD_DIR / f"{name}.md").write_text(cleaned, encoding="utf-8")

        chunks      = chunk_text(cleaned, name, source_type)
        type_counts: dict = {}
        for c in chunks:
            ct = c["content_type"]
            type_counts[ct] = type_counts.get(ct, 0) + 1

        with open(CHUNK_DIR / f"{name}_chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        images = extract_images(pdf_path, name, doc)
        doc.close()

        print(f"    ✅ Method: {method}  |  Chunks: {len(chunks)}  |  Images: {len(images)}")
        for ct, n in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"       → {n:3d}  {ct}")

        return {"file": name, "source_type": source_type, "pages": page_count,
                "chunks": len(chunks), "images": len(images), "method": method, "status": "success"}
    except Exception as e:
        print(f"    ❌ FAILED: {e}")
        return {"file": name, "status": "failed", "error": str(e)}

# ==========================================================
# ============== QDRANT INGESTION ==========================
# ==========================================================

def build_vector_store(force_rebuild: bool = False) -> None:
    """
    Loads all chunk JSON files and ingests into TWO Qdrant collections.

    Collection routing — automatic from source_type in chunk metadata:
      source_type = "guideline"  →  COLLECTION_GUIDELINES ("clinical_guidelines")
      source_type = "research"   →  COLLECTION_RESEARCH   ("research_articles")

    source_type is set automatically from folder name during PDF processing:
      data/pdfs/guidelines/  →  "guideline"
      data/pdfs/research/    →  "research"

    Persistence behaviour:
      force_rebuild=False (default) → skip collections that already exist
      force_rebuild=True            → wipe both and rebuild from scratch
      First run   → builds both collections, saves to QDRANT_DIR on disk
      Later runs  → skips rebuild, collections load from disk instantly
      New PDFs    → run with force_rebuild=True to refresh everything
    """
    print(f"\n{'─'*58}")
    print("🗄️   BUILDING QDRANT VECTOR STORE — 2 COLLECTIONS")
    print(f"    Path: {QDRANT_DIR}")
    print(f"    Collections: '{COLLECTION_GUIDELINES}'  |  '{COLLECTION_RESEARCH}'")

    # ── Persistence check ─────────────────────────────────────
    qdrant_meta = QDRANT_DIR / "meta.json"
    if qdrant_meta.exists() and not force_rebuild:
        print(f"\n    ✅ Collections already exist on disk")
        print(f"    ⏭️   Skipping rebuild — pass force_rebuild=True to refresh")
        _print_retrieval_snippet()
        return

    if force_rebuild:
        print("    🔄 force_rebuild=True — rebuilding both collections")

    # ── Load all chunks and split by source_type ──────────────
    chunk_files = list(CHUNK_DIR.glob("*_chunks.json"))
    if not chunk_files:
        print("    ❌ No chunk files found — run PDF processing first")
        return

    # Separate buckets: one per collection
    buckets: dict = {
        COLLECTION_GUIDELINES: [],
        COLLECTION_RESEARCH:   [],
    }

    unrouted = 0
    for json_path in chunk_files:
        with open(json_path, "r", encoding="utf-8") as f:
            for chunk in json.load(f):
                source_type  = chunk.get("source_type", "research")
                collection   = COLLECTION_MAP.get(source_type)

                if collection is None:
                    # Unknown source_type — default to research
                    collection = COLLECTION_RESEARCH
                    unrouted  += 1

                buckets[collection].append(
                    LCDoc(page_content=chunk["content"], metadata=chunk)
                )

    # ── Print routing summary ─────────────────────────────────
    print(f"\n    Chunk routing:")
    for col, docs in buckets.items():
        print(f"      {col:<28} {len(docs):4d} chunks")
    if unrouted:
        print(f"      ⚠️  {unrouted} chunks had unknown source_type → routed to research")

    total = sum(len(d) for d in buckets.values())
    if total == 0:
        print("    ❌ No chunks to ingest")
        return

    # ── Load embedding model ONCE — shared across both collections ──
    print(f"\n    🔢 Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},  # required for cosine similarity
    )

    # ── Ingest each collection separately ─────────────────────
    for collection_name, documents in buckets.items():

        if not documents:
            print(f"\n    ⏭️   {collection_name}: no documents — skipping")
            continue

        print(f"\n    💾 Ingesting '{collection_name}' ({len(documents)} chunks)...")

        QdrantVectorStore.from_documents(
            documents=documents,
            embedding=embeddings,
            path=str(QDRANT_DIR),
            collection_name=collection_name,
            force_recreate=force_rebuild,
        )

        print(f"    ✅ '{collection_name}' saved to disk")

    _print_retrieval_snippet()


def _print_retrieval_snippet() -> None:
    """Prints the exact code needed in cancer_retrieval.py."""
    print(f"""
    ════════════════════════════════════════════════════
    Add this to cancer_retrieval.py
    ════════════════════════════════════════════════════

    from langchain_qdrant import QdrantVectorStore
    from langchain_huggingface import HuggingFaceEmbeddings
    from pathlib import Path

    QDRANT_DIR = Path(__file__).parent / "vector_db" / "qdrant_store"

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={{'device': 'cpu'}},
        encode_kwargs={{'normalize_embeddings': True}},
    )

    # Load each collection independently
    guidelines_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path=str(QDRANT_DIR),
        collection_name="clinical_guidelines",
    )
    research_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path=str(QDRANT_DIR),
        collection_name="research_articles",
    )

    # Query a single collection:
    results = guidelines_store.similarity_search(query, k=5)

    # Query BOTH and merge (for broad queries):
    from operator import itemgetter
    g_results = guidelines_store.similarity_search_with_score(query, k=5)
    r_results = research_store.similarity_search_with_score(query, k=5)
    all_results = sorted(g_results + r_results, key=itemgetter(1), reverse=True)[:5]
    ════════════════════════════════════════════════════
    """)

# ==========================================================
# ========================= MAIN ===========================
# ==========================================================

def main(force_rebuild: bool = False) -> None:
    print("=" * 58)
    print("  Osteosarcoma RAG — Universal Ingestion Pipeline")
    print("=" * 58)
    print(f"  Docling : {'✅' if _DOCLING else '⬜ not installed'}")
    print(f"  EasyOCR : {'✅' if _EASYOCR  else '⬜ not installed'}")

    ensure_dirs()

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))
    if not pdf_files:
        print(f"\n❌  No PDFs found in: {PDF_DIR}")
        print(f"    Place PDFs in:")
        print(f"      {PDF_DIR}/guidelines/   ← ESMO, NCCN")
        print(f"      {PDF_DIR}/research/      ← PubMed papers")
        return

    print(f"\n📂  {len(pdf_files)} PDF(s) found")
    fc: dict = {}
    for p in pdf_files:
        fc[p.parent.name] = fc.get(p.parent.name, 0) + 1
    for folder, count in fc.items():
        print(f"    {folder}/  →  {count} PDF(s)")

    # ── Step 1+2: Extract + Chunk all PDFs ──────────────────
    results = []
    for pdf in tqdm(pdf_files, desc="Processing PDFs"):
        results.append(process_single_pdf(pdf))

    # ── Save run log ────────────────────────────────────────
    log_path = LOG_DIR / "pipeline_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ── Step 3: Build Qdrant vector store ───────────────────
    build_vector_store(force_rebuild=force_rebuild)

    # ── Final summary ────────────────────────────────────────
    success      = [r for r in results if r.get("status") == "success"]
    failed       = [r for r in results if r.get("status") != "success"]
    total_chunks = sum(r.get("chunks", 0) for r in success)

    print(f"\n{'='*58}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*58}")
    print(f"  ✅  PDFs processed : {len(success)} / {len(results)}")
    print(f"  📦  Total chunks   : {total_chunks}")
    print(f"  🗄️   Qdrant saved   : {QDRANT_DIR}")

    if failed:
        print(f"\n  ❌  Failed:")
        for r in failed:
            print(f"      {r['file']}: {r.get('error','?')}")

    # Chunk type breakdown
    all_chunks: list = []
    for cf in CHUNK_DIR.glob("*_chunks.json"):
        with open(cf, encoding="utf-8") as f:
            all_chunks.extend(json.load(f))

    bar = max(1, total_chunks // 25)
    print(f"\n  Content type breakdown:")
    tt: dict = {}
    for c in all_chunks:
        k = c.get("content_type", "?"); tt[k] = tt.get(k, 0) + 1
    for k, v in sorted(tt.items(), key=lambda x: -x[1]):
        print(f"    {k:<32} {v:4d}  {'█'*(v//bar)}")

    print(f"\n  Source type breakdown:")
    st: dict = {}
    for c in all_chunks:
        k = c.get("source_type", "?"); st[k] = st.get(k, 0) + 1
    for k, v in sorted(st.items(), key=lambda x: -x[1]):
        print(f"    {k:<32} {v:4d}")

    print(f"\n  ➡️   Next: run cancer_retrieval.py")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    # Default: skip Qdrant rebuild if collection already exists
    # To force full rebuild: main(force_rebuild=True)
    main(force_rebuild=False)

# Explain the functionality of the code and also mentioned whether it is dealing with image embeddings