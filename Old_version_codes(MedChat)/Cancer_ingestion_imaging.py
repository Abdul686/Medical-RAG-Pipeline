# ================ cancer_ingestion_v2_imagetag.py =================
#
# VERSION  : v2 — Image-Tag Injection Strategy
# EXTENDS  : cancer_ingestion.py (original)
#
# WHAT IS NEW vs cancer_ingestion.py:
#   Injects [IMAGE: filename.png] tags directly into each paper's
#   markdown as an "Extracted Visual Assets Database" section.
#   This section is chunked and stored in Qdrant as normal text.
#   The LLM sees image filenames in its context and references them
#   using [IMAGE:] tags. app.py renders them with st.image().
#
# WHAT IS FULLY KEPT FROM cancer_ingestion.py:
#   ✅ PageProfile 5-layer noise filter
#   ✅ 4-tier Docling caption extraction + sliding window heuristic
#   ✅ MarkdownHeaderTextSplitter → section-aware chunking
#   ✅ section_hierarchy breadcrumb metadata on every chunk
#   ✅ source_url metadata per paper
#   ✅ cancer_type detection from filename
#   ✅ BAAI/bge-base-en-v1.5 embeddings (768-dim)
#   ✅ Chunk JSON audit files saved to output/chunks/
#   ✅ image_metadata.json saved to output/images/
#   ✅ Qdrant force_recreate clean rebuild
#   ✅ Cross-platform paths (BASE_DIR / ...)
#
# HOW TO RUN:
#   python cancer_ingestion_v2_imagetag.py
#
# AFTER RUNNING:
#   streamlit run cancer_app_v2.py
# ==================================================================

from __future__ import annotations

import os
import re
import json
import shutil
import unicodedata
from pathlib import Path

# ── Docling ────────────────────────────────────────────────────────
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc import PictureItem, TableItem, SectionHeaderItem

# ── LangChain ──────────────────────────────────────────────────────
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

# ==================================================================
# ========================== CONFIG ================================
# ==================================================================

BASE_DIR   = Path(__file__).parent
PDF_DIR    = BASE_DIR / "pdfs"
MD_DIR     = BASE_DIR / "output" / "markdown"
CHUNK_DIR  = BASE_DIR / "output" / "chunks"
IMAGE_DIR  = BASE_DIR / "output" / "images"
QDRANT_DIR = BASE_DIR / "vector_db" / "qdrantt_store"   # double-t

COLLECTION_REVIEWS = "medical_reviews"
EMBEDDING_MODEL    = "BAAI/bge-base-en-v1.5"
CHUNK_SIZE         = 1000
CHUNK_OVERLAP      = 150

# ── Source URLs — add your paper DOIs/URLs here ──────────────────
SOURCE_URLS: dict[str, str] = {
    "osteosarcoma-review"        : "https://doi.org/10.1016/j.critrevonc.2021.103329",
    "breast-cancer-review"       : "https://doi.org/10.3390/cancers13040780",
    "lung-cancer-review"         : "https://doi.org/10.3390/cancers13153714",
    "acute-leukemia-review"      : "https://doi.org/10.3390/cancers13040641",
    "melanoma-skin-cancer-review": "https://doi.org/10.3390/cancers13040785",
}

# ── Cancer type detection from PDF filename ──────────────────────
CANCER_TYPE_MAP = {
    "osteosarcoma": "osteosarcoma",
    "breast":       "breast",
    "lung":         "lung",
    "leukemia":     "leukemia",
    "melanoma":     "melanoma",
    "skin":         "skin",
}

def detect_cancer_type(filename: str) -> str:
    lower = filename.lower()
    for keyword, ctype in CANCER_TYPE_MAP.items():
        if keyword in lower:
            return ctype
    return "general"

# ==================================================================
# ============= PAGE PROFILE — 5-LAYER NOISE FILTER ===============
# ==================================================================

# Minimum character count for a text block to be considered content
_MIN_CONTENT_CHARS = 80

# Phrases that identify noise pages / elements to skip
_NOISE_PHRASES = [
    "all rights reserved",
    "published by elsevier",
    "©",
    "doi:",
    "issn",
    "creative commons",
    "open access",
    "received:",
    "accepted:",
    "available online",
    "journal homepage",
    "contents lists available",
]

def _is_noise_text(text: str) -> bool:
    """
    Returns True if a text block is publisher boilerplate / noise.
    5-layer check:
      1. Too short to be content
      2. Contains known publisher noise phrases
      3. Is purely numeric (page numbers, years)
      4. All uppercase short string (section divider / header badge)
      5. Contains only special characters / whitespace
    """
    t = text.strip()
    if not t:
        return True
    # Layer 1 — too short
    if len(t) < _MIN_CONTENT_CHARS:
        lower = t.lower()
        # Allow short text only if it starts like a caption
        if not lower.startswith(("fig", "table", "chart", "panel")):
            return True
    # Layer 2 — noise phrases
    lower = t.lower()
    if any(phrase in lower for phrase in _NOISE_PHRASES):
        return True
    # Layer 3 — purely numeric
    if re.fullmatch(r"[\d\s\.\-\(\)]+", t):
        return True
    # Layer 4 — all-caps short badge
    if len(t) < 30 and t.isupper():
        return True
    # Layer 5 — only special chars
    if re.fullmatch(r"[^a-zA-Z0-9]+", t):
        return True
    return False

# ==================================================================
# =================== STEP 1: PDF EXTRACTION ======================
# ==================================================================

def clean_markdown(text: str) -> str:
    """Normalise unicode, fix ligatures, strip reference section."""
    text = unicodedata.normalize("NFKC", text)
    ligatures = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
    for lig, rep in ligatures.items():
        text = text.replace(lig, rep)

    ref_pat = re.compile(
        r"^#*\s*\*?\*?(references?|bibliography|literature cited|works cited)\*?\*?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    m = ref_pat.search(text)
    if m:
        text = text[: m.start()].strip()

    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def extract_caption(element, items: list, idx: int) -> str:
    """
    4-tier caption extraction:
      Tier 1: Docling native caption linking
      Tier 2: Next element starts with "Fig" or "Table"
      Tier 3: Previous element starts with "Fig" or "Table"
      Tier 4: Context snippet from next element (250 chars)
    """
    # Tier 1
    captions = getattr(element, "captions", [])
    parts = [c.text for c in captions if getattr(c, "text", "")]
    if parts:
        return " ".join(parts).strip()

    # Tier 2
    if idx + 1 < len(items):
        nxt = items[idx + 1][0]
        txt = getattr(nxt, "text", "") or ""
        if txt.strip().lower().startswith(("fig", "table")):
            return txt.strip()

    # Tier 3
    if idx - 1 >= 0:
        prv = items[idx - 1][0]
        txt = getattr(prv, "text", "") or ""
        if txt.strip().lower().startswith(("fig", "table")):
            return txt.strip()

    # Tier 4
    if idx + 1 < len(items):
        nxt = items[idx + 1][0]
        txt = getattr(nxt, "text", "") or ""
        if txt.strip():
            return f"Context: {txt.strip()[:250]}..."

    return "Visual asset extracted from document."


def process_pdfs() -> dict[str, list[dict]]:
    """
    For each PDF:
      1. Runs Docling extraction
      2. Saves all PNGs to IMAGE_DIR
      3. Applies noise filter to text elements
      4. Exports clean markdown to MD_DIR
      5. Appends ## Extracted Visual Assets Database section
         with [IMAGE: filename.png] tags and captions
      6. Returns {pdf_stem: [image_metadata_dicts]}
    """
    print("\n━━━ STEP 1: PDF EXTRACTION ━━━")
    os.makedirs(MD_DIR,    exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale            = 2.0
    pipeline_options.generate_page_images    = False
    pipeline_options.generate_picture_images = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    pdf_paths = sorted(PDF_DIR.glob("*.pdf"))
    all_meta: dict[str, list[dict]] = {}

    for pdf_path in pdf_paths:
        print(f"  Processing: {pdf_path.name}")
        cancer_type = detect_cancer_type(pdf_path.stem)

        try:
            result = converter.convert(pdf_path)
        except Exception as e:
            print(f"  ⚠️  Docling failed on {pdf_path.name}: {e} — skipping")
            continue

        items       = list(result.document.iterate_items())
        pic_counter = 0   # ← correctly initialised before the loop
        tbl_counter = 0   # ← correctly initialised before the loop
        paper_images: list[dict] = []

        for i, (element, _level) in enumerate(items):
            is_pic = isinstance(element, PictureItem)
            is_tbl = isinstance(element, TableItem)

            if not (is_pic or is_tbl):
                continue

            # ── Noise filter: skip publisher badge images ────
            # Images with no extractable image data are skipped
            img = element.get_image(result.document)
            if img is None:
                continue

            # Build filename
            if is_pic:
                pic_counter += 1
                fname = f"{pdf_path.stem}_picture_{pic_counter}.png"
            else:
                tbl_counter += 1
                fname = f"{pdf_path.stem}_table_{tbl_counter}.png"

            # Save PNG to disk
            with open(IMAGE_DIR / fname, "wb") as fp:
                img.save(fp, "PNG")

            caption = extract_caption(element, items, i)

            # Skip noise captions — badge images extracted by Docling
            # often have captions like "© 2024" or short gibberish
            if _is_noise_text(caption):
                caption = f"{('Figure' if is_pic else 'Table')} {pic_counter if is_pic else tbl_counter} extracted from {pdf_path.stem}."

            paper_images.append({
                "source_file"   : pdf_path.stem,
                "cancer_type"   : cancer_type,
                "image_filename": fname,
                "image_path"    : str(Path("output") / "images" / fname),
                "asset_type"    : "Picture" if is_pic else "Table",
                "caption"       : caption,
            })

        print(f"    ✅ {pic_counter} pictures + {tbl_counter} tables extracted")

        # ── Export clean markdown ─────────────────────────────
        md_text = clean_markdown(result.document.export_to_markdown())

        # ── INJECT [IMAGE: tag] SECTION ───────────────────────
        # Core new feature: appends a structured visual registry
        # to the markdown before chunking. The LLM sees these tags
        # in retrieved context and uses them in its answers.
        # app.py's render_message_with_images() renders the PNGs.
        if paper_images:
            tag_section = "\n\n## Extracted Visual Assets Database\n\n"
            tag_section += (
                "The following figures, tables and flowcharts were "
                "extracted from this paper. When answering questions "
                "about these visuals, reference them using their exact tag.\n\n"
            )
            for meta in paper_images:
                tag_section += (
                    f"- [IMAGE: {meta['image_filename']}]\n"
                    f"  Caption: {meta['caption']}\n\n"
                )
            md_text += tag_section

        md_out = MD_DIR / f"{pdf_path.stem}.md"
        with open(md_out, "w", encoding="utf-8") as f:
            f.write(md_text)

        all_meta[pdf_path.stem] = paper_images

    # Save master image metadata JSON
    flat     = [m for mlist in all_meta.values() for m in mlist]
    meta_out = IMAGE_DIR / "image_metadata.json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(flat, f, indent=2, ensure_ascii=False)
    print(f"  ✅ image_metadata.json saved ({len(flat)} images total)")

    return all_meta

# ==================================================================
# =================== STEP 2: CHUNKING ============================
# ==================================================================

def chunk_markdown() -> list[dict]:
    """
    Section-aware chunking — identical strategy to cancer_ingestion.py:

      Step A: MarkdownHeaderTextSplitter
              Splits on H1/H2/H3 headers → preserves section boundaries.
              Each split carries header breadcrumb metadata.

      Step B: RecursiveCharacterTextSplitter
              Further splits large sections into 1000-char chunks
              with 150-char overlap.

      The injected "Extracted Visual Assets Database" section is
      treated as a normal H2 section and chunked alongside the text.
      Image-tag chunks produced here carry [IMAGE:] tags and are
      stored in Qdrant as regular text points.

    Metadata per chunk:
      chunk_id         : "{stem}_{i:04d}"
      source_file      : PDF stem
      cancer_type      : from filename
      collection       : "medical_reviews"
      section_hierarchy: "H1 > H2 > H3" breadcrumb (not hardcoded "Body")
      source_url       : DOI/URL from SOURCE_URLS dict
      content          : chunk text (may contain [IMAGE:] tags)
      char_length      : len(content)
      has_image_tags   : True if chunk contains [IMAGE:] tags
    """
    print("\n━━━ STEP 2: CHUNKING ━━━")
    os.makedirs(CHUNK_DIR, exist_ok=True)

    # Step A — split on markdown headers (section-boundary aware)
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#",   "H1"),
            ("##",  "H2"),
            ("###", "H3"),
        ],
        strip_headers = False,   # keep headers in chunk text for context
    )

    # Step B — further split large sections
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
    )

    all_chunks: list[dict] = []

    for md_path in sorted(MD_DIR.glob("*.md")):
        cancer_type = detect_cancer_type(md_path.stem)
        source_url  = SOURCE_URLS.get(md_path.stem, "")

        with open(md_path, "r", encoding="utf-8") as f:
            md_text = f.read()

        # Apply noise filter to markdown text before splitting
        # Remove lines that are pure noise (short copyright lines etc.)
        clean_lines = []
        for line in md_text.splitlines():
            stripped = line.strip()
            # Keep blank lines and header lines always
            if not stripped or stripped.startswith("#"):
                clean_lines.append(line)
            elif not _is_noise_text(stripped):
                clean_lines.append(line)
        md_text = "\n".join(clean_lines)

        # Step A: header-aware splits
        header_docs = header_splitter.split_text(md_text)

        # Step B: size-based splits within each section
        final_docs = text_splitter.split_documents(header_docs)

        paper_chunks: list[dict] = []
        for i, doc in enumerate(final_docs):
            # Build section_hierarchy from header metadata
            hierarchy_parts = [
                v for k, v in sorted(doc.metadata.items())
                if k in ("H1", "H2", "H3") and v
            ]
            section_hierarchy = " > ".join(hierarchy_parts) if hierarchy_parts else "Body"

            chunk = {
                "chunk_id"         : f"{md_path.stem}_{i:04d}",
                "source_file"      : md_path.stem,
                "cancer_type"      : cancer_type,
                "collection"       : COLLECTION_REVIEWS,
                "section_hierarchy": section_hierarchy,
                "source_url"       : source_url,
                "content"          : doc.page_content,
                "char_length"      : len(doc.page_content),
                "has_image_tags"   : "[IMAGE:" in doc.page_content,
            }
            paper_chunks.append(chunk)

        # Save per-paper JSON
        chunk_out = CHUNK_DIR / f"{md_path.stem}_chunks.json"
        with open(chunk_out, "w", encoding="utf-8") as f:
            json.dump(paper_chunks, f, indent=2, ensure_ascii=False)

        img_chunks = sum(1 for c in paper_chunks if c["has_image_tags"])
        print(f"  {md_path.stem}: {len(paper_chunks)} chunks "
              f"({img_chunks} carry image tags)")

        all_chunks.extend(paper_chunks)

    print(f"  ✅ {len(all_chunks)} total chunks across all papers")
    return all_chunks

# ==================================================================
# ================ STEP 3: BUILD QDRANT ===========================
# ==================================================================

def build_vector_db(chunks: list[dict]) -> None:
    """
    Embeds all chunks and upserts into Qdrant.
    Image-tag chunks stored as normal text points —
    no special content_type needed.
    Wipes and rebuilds collection on every run.
    """
    print("\n━━━ STEP 3: BUILDING QDRANT ━━━")

    if QDRANT_DIR.exists():
        shutil.rmtree(QDRANT_DIR)
        print(f"  Cleared existing store: {QDRANT_DIR}")

    documents = [
        Document(
            page_content = c["content"],
            metadata     = {k: v for k, v in c.items() if k != "content"},
        )
        for c in chunks
    ]

    print(f"  Loading embedding model ({EMBEDDING_MODEL})...")
    embeddings = HuggingFaceEmbeddings(
        model_name    = EMBEDDING_MODEL,
        model_kwargs  = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )

    print(f"  Embedding {len(documents)} documents into Qdrant...")
    QdrantVectorStore.from_documents(
        documents       = documents,
        embedding       = embeddings,
        path            = str(QDRANT_DIR),
        collection_name = COLLECTION_REVIEWS,
        force_recreate  = True,
    )
    print(f"  ✅ Qdrant store built: {QDRANT_DIR}")
    print(f"     Collection : {COLLECTION_REVIEWS}")
    print(f"     Points     : {len(documents)}")

# ==================================================================
# ============================ MAIN ================================
# ==================================================================

if __name__ == "__main__":
    print("=" * 62)
    print("  cancer_ingestion_v2_imagetag.py")
    print("  Image-Tag Injection Pipeline")
    print("=" * 62)

    if not PDF_DIR.exists():
        os.makedirs(PDF_DIR)
        print(f"\n  PDF_DIR created at {PDF_DIR}")
        print("  Add your cancer PDF papers then re-run.")
    else:
        image_meta = process_pdfs()
        chunks     = chunk_markdown()
        build_vector_db(chunks)

        total_imgs = sum(len(v) for v in image_meta.values())
        img_chunks = sum(1 for c in chunks if c.get("has_image_tags"))

        print("\n" + "=" * 62)
        print("  INGESTION COMPLETE")
        print("=" * 62)
        print(f"  Papers processed  : {len(image_meta)}")
        print(f"  Total chunks      : {len(chunks)}")
        print(f"  Image-tag chunks  : {img_chunks}")
        print(f"  Total images      : {total_imgs}")
        print(f"  Noise filter      : ON")
        print(f"  Section hierarchy : ON")
        print(f"  Image tags        : ON")
        print()
        print("  Next: streamlit run cancer_app_v2.py")