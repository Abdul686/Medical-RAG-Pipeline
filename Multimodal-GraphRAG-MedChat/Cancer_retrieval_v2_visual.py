
# ==================================================================
# =================== cancer_retrieval_v4_ux.py ====================
#
# VERSION  : v4 — Tier 3 UX + Clinical Workflow
# BASE     : User's original working retrieval (cancer_retrieval.py)
#
# ── WHAT IS PRESERVED FROM THE ORIGINAL ───────────────────────────
#   Every line of original logic kept exactly as-is:
#   • K_DENSE=30, K_SPARSE=30, K_RRF_FINAL=30, K_MMR_FINAL=15
#   • MMR_LAMBDA=0.6, RRF_K=60, GROQ_MODEL, GROQ_TEMP=0.1
#   • get_embeddings()        — singleton, CPU device
#   • get_dense_retriever()   — Qdrant k=30
#   • get_bm25_retriever()    — BM25 from chunk JSONs, k=30
#   • reciprocal_rank_fusion()— RRF with k=60, top_n=30
#   • _cosine() + mmr_rerank()— MMR k=15, lambda=0.6
#   • HybridMMRRetriever      — dense+sparse→RRF→MMR
#   • build_context()         — numbered context string for LLM
#   • _rag_has_no_answer()    — no-answer phrase detector
#   • _duckduckgo_search()    — DuckDuckGo web search
#   • _web_search_fallback()  — Groq on web results
#   • generate_answer() prompt— identical [IMAGE:] instructions
#
# ── WHAT IS NEW (added on top, nothing removed) ───────────────────
#
#   [T3-1] CONVERSATION MEMORY
#     _build_retrieval_query(query, chat_history)
#       Prepends last user message to current query before Qdrant search.
#       Helps follow-up questions retrieve the right chunks.
#     _format_history_for_groq(chat_history, max_turns=4)
#       Converts session_state.messages → Groq messages array.
#       Strips [IMAGE:] tags & truncates long answers to save tokens.
#     generate_answer() — new param: chat_history: list[dict] = None
#       History shapes both retrieval query and Groq messages array.
#
#   [T3-2] SUGGESTED FOLLOW-UPS
#     generate_followups(answer, context, cancer_type) → list[str]
#       Separate fast Groq call (max_tokens=120, temp=0.4).
#       Returns 3 short follow-up questions. Returns [] on any error.
#     generate_answer() return changed:
#       WAS: (answer_str, sources_list)              ← 2-tuple
#       NOW: (answer_str, sources_list, followups)   ← 3-tuple
#
#   [T3-3] CANCER TYPE FILTER
#     get_dense_retriever(cancer_filter)
#       Adds Qdrant must-filter on cancer_type when filter is set.
#     reciprocal_rank_fusion(..., cancer_filter)
#       Post-filters BM25 results by cancer_type in Python.
#     generate_answer() — new param: cancer_filter: str = ""
#
#   [T3-4] STREAMING SUPPORT
#     generate_answer_stream(query, patient_report, chat_history, cancer_filter)
#       Generator → yields raw tokens from Groq stream=True.
#       After stream ends writes to session_state:
#         stream_buffer, stream_sources, stream_followups
#       App calls st.write_stream() then does post-render image pass.
#
# ── RETURN SIGNATURES ─────────────────────────────────────────────
#   generate_answer(...) → (answer_str, sources_list, followups_list)
#   generate_answer_stream(...) → Generator[str, None, None]
#
# ── HOW TO RUN ────────────────────────────────────────────────────
#   streamlit run cancer_app_v3_ux.py
# ==================================================================

from __future__ import annotations

import os
import re
import json
import math
from pathlib import Path
from typing import Any, Generator, List, Optional
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.retrievers import BM25Retriever  # BM25 sparse retrieval
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from groq import Groq

# [T3-3] Qdrant filter models for cancer_type filtering
# Graceful fallback if qdrant-client version doesn't have these
try:
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    _QDRANT_FILTER_AVAILABLE = True
except ImportError:
    _QDRANT_FILTER_AVAILABLE = False

try:
    from duckduckgo_search import DDGS
    _DDG_AVAILABLE = True
except ImportError:
    _DDG_AVAILABLE = False

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")   # kept from original

# ==================================================================
# ========================== CONFIG ================================
# ==================================================================
# ALL values preserved exactly from user's original pipeline.

BASE_DIR   = Path(__file__).parent
QDRANT_DIR = BASE_DIR / "vector_db" / "qdrantt_store"   # double-t — intentional
CHUNK_DIR  = BASE_DIR / "output" / "chunks"
IMAGE_DIR  = BASE_DIR / "output" / "images"

COLLECTION_REVIEWS = "medical_reviews"

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

K_DENSE     = 30   # ← original value, preserved
K_SPARSE    = 30   # ← original value, preserved
K_RRF_FINAL = 30   # ← original value, preserved
K_MMR_FINAL = 15   # ← original value, preserved
MMR_LAMBDA  = 0.6
RRF_K       = 60

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_TEMP  = 0.1

# [T3-1] Max conversation turns to keep in memory.
# 4 turns = up to 8 messages (user+assistant each) sent to Groq.
MEMORY_TURNS = 4

# [T3-2] Number of follow-up questions to generate per answer.
FOLLOWUP_COUNT = 3

# Phrases that trigger web search fallback — preserved from original.
_NO_ANSWER_PHRASES = [
    "do not have enough information",
    "not mentioned in",
    "not provided in",
    "not found in the context",
    "cannot find",
    "no information",
    "not in the context",
    "not recognized",
    "not described",
    "no mention of",
]

# ==================================================================
# ======================== EMBEDDINGS ==============================
# ==================================================================
# Unchanged from original — singleton, loads once per process.

_embed_model: Optional[HuggingFaceEmbeddings] = None

def get_embeddings() -> HuggingFaceEmbeddings:
    global _embed_model
    if _embed_model is None:
        print("   Loading embedding model (once)...")
        _embed_model = HuggingFaceEmbeddings(
            model_name    = EMBEDDING_MODEL,
            model_kwargs  = {"device": "cpu"},
            encode_kwargs = {"normalize_embeddings": True},
        )
    return _embed_model

# ==================================================================
# =================== STAGE 1A: DENSE =============================
# ==================================================================

def get_dense_retriever(cancer_filter: str = "") -> BaseRetriever:
    """
    Original: QdrantVectorStore, k=K_DENSE, no parameters.

    [T3-3] NEW param: cancer_filter
      When set (e.g. "breast"), adds a Qdrant must-filter on the
      cancer_type metadata field so only matching chunks are returned.
      When "" or "all" (default), behaves identically to original.
    """
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding       = get_embeddings(),
        path            = str(QDRANT_DIR),
        collection_name = COLLECTION_REVIEWS,
    )

    # Start with original search kwargs
    search_kwargs: dict = {"k": K_DENSE}

    # [T3-3] Append Qdrant filter only when a specific type is selected
    if cancer_filter and cancer_filter.lower() not in ("", "all"):
        if _QDRANT_FILTER_AVAILABLE:
            search_kwargs["filter"] = Filter(
                must=[
                    FieldCondition(
                        key   = "cancer_type",
                        match = MatchValue(value=cancer_filter.lower()),
                    )
                ]
            )
            print(f"   🔍 Dense filter active: cancer_type='{cancer_filter}'")
        else:
            # Older qdrant-client — skip filter, search all types
            print("   ⚠️  Qdrant filter models unavailable — cancer filter ignored")

    return vector_store.as_retriever(search_kwargs=search_kwargs)

# ==================================================================
# =================== STAGE 1B: BM25 ==============================
# ==================================================================
# Unchanged from original — cached singleton.

_bm25_retriever: Optional[BM25Retriever] = None

def get_bm25_retriever() -> BM25Retriever:
    global _bm25_retriever
    if _bm25_retriever is not None:
        return _bm25_retriever

    print("   Building BM25 index...")
    documents = []
    for json_path in sorted(CHUNK_DIR.glob("*_chunks.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            for chunk in json.load(f):
                documents.append(Document(
                    page_content = chunk.get("content", ""),
                    metadata     = chunk,
                ))

    if not documents:
        raise FileNotFoundError(
            f"No chunk files in {CHUNK_DIR}. "
            "Run cancer_ingestion.py first."
        )

    _bm25_retriever   = BM25Retriever.from_documents(documents)
    _bm25_retriever.k = K_SPARSE
    print(f"   BM25 ready: {len(documents)} chunks indexed")
    return _bm25_retriever

# ==================================================================
# =================== STAGE 1C: RRF MERGE =========================
# ==================================================================

def reciprocal_rank_fusion(
    dense_docs:    List[Document],
    sparse_docs:   List[Document],
    k:             int = RRF_K,
    top_n:         int = K_RRF_FINAL,
    cancer_filter: str = "",          # [T3-3] NEW — BM25 post-filter
) -> List[Document]:
    """
    RRF merge — unchanged core logic from original.

    [T3-3] cancer_filter: if set, BM25 results whose cancer_type
    metadata doesn't match are removed BEFORE scoring.
    Dense results are already filtered by Qdrant upstream.
    """
    scores:  dict[str, float]    = {}
    doc_map: dict[str, Document] = {}

    # Score dense results (already Qdrant-filtered if filter was set)
    for rank, doc in enumerate(dense_docs):
        did = doc.metadata.get("chunk_id", str(id(doc)))
        scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank + 1)
        doc_map[did] = doc

    # [T3-3] Post-filter BM25 results by cancer_type in Python
    # BM25Retriever has no native metadata filter — we do it here.
    filtered_sparse = sparse_docs
    if cancer_filter and cancer_filter.lower() not in ("", "all"):
        filtered_sparse = [
            doc for doc in sparse_docs
            if doc.metadata.get("cancer_type", "").lower() == cancer_filter.lower()
        ]

    for rank, doc in enumerate(filtered_sparse):
        did = doc.metadata.get("chunk_id", str(id(doc)))
        scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank + 1)
        doc_map[did] = doc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [doc_map[i] for i in sorted_ids[:top_n]]

# ==================================================================
# =================== STAGE 2: MMR ================================
# ==================================================================
# Unchanged from original.

def _cosine(v1: List[float], v2: List[float]) -> float:
    dot   = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return 0.0 if (norm1 == 0 or norm2 == 0) else dot / (norm1 * norm2)


def mmr_rerank(
    query:       str,
    candidates:  List[Document],
    embed_model: HuggingFaceEmbeddings,
    k:           int   = K_MMR_FINAL,
    lambda_mult: float = MMR_LAMBDA,
) -> List[Document]:
    """Unchanged from original."""
    if not candidates or len(candidates) <= k:
        return candidates

    query_vec = embed_model.embed_query(query)
    doc_vecs  = embed_model.embed_documents([d.page_content for d in candidates])
    relevance = [_cosine(v, query_vec) for v in doc_vecs]

    selected:  List[int] = []
    remaining: List[int] = list(range(len(candidates)))

    for _ in range(min(k, len(candidates))):
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            best, best_score = -1, float("-inf")
            for idx in remaining:
                max_sim = max(_cosine(doc_vecs[idx], doc_vecs[s]) for s in selected)
                score   = lambda_mult * relevance[idx] - (1 - lambda_mult) * max_sim
                if score > best_score:
                    best_score, best = score, idx
        selected.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected]

# ==================================================================
# ================= HYBRID + MMR RETRIEVER ========================
# ==================================================================

class HybridMMRRetriever(BaseRetriever):
    dense_ret:     Any = None
    sparse_ret:    Any = None
    embed_model:   Any = None
    cancer_filter: str = ""    # [T3-3] NEW — forwarded to RRF post-filter

    def _get_relevant_documents(self, query: str) -> List[Document]:
        dense_docs  = self.dense_ret.invoke(query)
        sparse_docs = self.sparse_ret.invoke(query)
        # [T3-3] cancer_filter passed to RRF for BM25 post-filtering
        rrf_results = reciprocal_rank_fusion(
            dense_docs,
            sparse_docs,
            cancer_filter = self.cancer_filter,
        )
        return mmr_rerank(query, rrf_results, self.embed_model)


def get_hybrid_mmr_retriever(cancer_filter: str = "") -> HybridMMRRetriever:
    """
    Original: no parameters.
    [T3-3] NEW: cancer_filter forwarded to dense retriever (Qdrant native
    filter) and through HybridMMRRetriever to RRF (BM25 post-filter).
    """
    return HybridMMRRetriever(
        dense_ret     = get_dense_retriever(cancer_filter),
        sparse_ret    = get_bm25_retriever(),
        embed_model   = get_embeddings(),
        cancer_filter = cancer_filter,    # [T3-3]
    )

# ==================================================================
# ========================= HELPERS ================================
# ==================================================================

def build_context(docs: List[Document]) -> str:
    """
    Unchanged from original.
    [IMAGE: tag] chunks included as-is — LLM sees them and uses them.
    """
    parts = []
    for i, doc in enumerate(docs, 1):
        sf = (
            doc.metadata.get("source_file")
            or doc.metadata.get("source")
            or doc.metadata.get("chunk_id", "").rsplit("_", 1)[0]
            or "unknown"
        )
        parts.append(
            f"[{i}] Source: {sf} | "
            f"Cancer: {doc.metadata.get('cancer_type', 'general')} | "
            f"Section: {doc.metadata.get('section_hierarchy', 'Body')}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)


def _rag_has_no_answer(answer: str) -> bool:
    """Unchanged from original."""
    lower = answer.lower()
    return any(p in lower for p in _NO_ANSWER_PHRASES)


def _extract_sources(retrieved: List[Document]) -> list[dict]:
    """
    Source extraction with the 'never show unknown' fix (from v3_imagetag).
    Strips _cap_NNNN and _NNNN suffixes from chunk_id to recover paper name.
    Skips blank sources entirely — 'unknown' never reaches the UI.
    """
    sources: list[dict] = []
    seen:    set        = set()
    for doc in retrieved:
        sf = doc.metadata.get("source_file", "").strip()

        # Derive clean paper name from chunk_id if source_file is blank
        if not sf:
            cid = doc.metadata.get("chunk_id", "")
            if cid:
                sf = re.sub(r'_cap_\d+$', '', cid)
                sf = re.sub(r'_\d{4}$',   '', sf)

        # Still blank after both attempts → skip, don't add "unknown"
        if not sf:
            continue

        url = doc.metadata.get("source_url", "")
        if sf not in seen:
            seen.add(sf)
            sources.append({"label": sf, "url": url})

    return sources

# ==================================================================
# [T3-1] RETRIEVAL QUERY BUILDER — memory-aware
# ==================================================================

def _build_retrieval_query(query: str, chat_history: list[dict]) -> str:
    """
    [T3-1] NEW — Builds a richer Qdrant search query using history.

    Problem: short follow-up questions like "what about stage 3?" embed
    poorly because the embedding model has no cancer-type context.

    Solution: prepend the most recent user message from history to the
    current query. This gives the embedding model enough context to
    retrieve the right chunks without changing what the LLM sees.

    Only uses the single most-recent user turn (not full history) to
    keep the combined query compact for the embedding model.

    Example:
      history[-2].content = "Tell me about lung cancer chemotherapy"
      query               = "what are the main side effects?"
      result              = "lung cancer chemotherapy — what are the main side effects?"
    """
    if not chat_history:
        return query

    # Walk backwards to find the most recent user message
    last_user_msg = ""
    for turn in reversed(chat_history):
        if turn.get("role") == "user":
            # Truncate to 120 chars — embedding models handle short queries better
            last_user_msg = turn.get("content", "")[:120].strip()
            break

    # Only prepend if it adds new context (not identical to current query)
    if last_user_msg and last_user_msg.lower() != query.lower():
        return f"{last_user_msg} — {query}"

    return query

# ==================================================================
# [T3-1] HISTORY FORMATTER — for Groq messages array
# ==================================================================

def _format_history_for_groq(
    chat_history: list[dict],
    max_turns:    int = MEMORY_TURNS,
) -> list[dict]:
    """
    [T3-1] NEW — Converts st.session_state.messages to Groq messages.

    Keeps last max_turns turns (each turn = user + assistant message).
    Applied transformations to make history token-efficient:
      1. Skip empty messages
      2. Skip auto-analysis trigger messages ("patient report loaded")
      3. Strip [IMAGE: filename.png] tags from assistant messages
         (model doesn't need to see its own image references as history)
      4. Truncate long assistant answers to 400 chars

    Input format (from session_state.messages):
      [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]

    Output format (for Groq API):
      [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    """
    if not chat_history:
        return []

    # Keep last max_turns * 2 messages (user + assistant per turn)
    recent = chat_history[-(max_turns * 2):]

    groq_messages = []
    for turn in recent:
        role    = turn.get("role", "")
        content = turn.get("content", "").strip()

        if not content:
            continue

        # Skip the auto-analysis trigger message — not useful as history context
        if "patient report loaded" in content.lower():
            continue

        if role == "assistant":
            # Strip [IMAGE: ...] tags — saves tokens, LLM doesn't need them in history
            content = re.sub(r'\[IMAGE:\s*[^\]]+\]', '[figure]', content)
            # Truncate very long assistant messages to save token budget
            if len(content) > 400:
                content = content[:400] + "…"

        if role in ("user", "assistant"):
            groq_messages.append({"role": role, "content": content})

    return groq_messages

# ==================================================================
# [T3-2] FOLLOW-UP QUESTION GENERATOR
# ==================================================================

def generate_followups(
    answer:      str,
    context:     str,
    cancer_type: str = "",
) -> list[str]:
    """
    [T3-2] NEW — Generates suggested follow-up questions.

    Makes a separate, small Groq call (max_tokens=120, temp=0.4)
    after the main answer. Returns FOLLOWUP_COUNT short questions.

    Completely isolated from generate_answer() — returns [] on any
    error so it never breaks the main pipeline. The app can also
    skip calling this entirely with no side effects.

    cancer_type hint helps generate more relevant follow-ups
    (e.g. "breast cancer" → follow-ups about breast-specific topics).
    """
    try:
        cancer_hint = f" about {cancer_type} cancer" if cancer_type else ""
        prompt = (
            f"Based on this medical answer{cancer_hint}, suggest exactly "
            f"{FOLLOWUP_COUNT} short follow-up questions a patient might ask next.\n\n"
            f"ANSWER:\n{answer[:600]}\n\n"
            f"CONTEXT SUMMARY:\n{context[:400]}\n\n"
            "Rules:\n"
            "- Each question must be under 12 words\n"
            "- Make questions specific and clinically useful\n"
            "- Output ONLY the questions, one per line, no numbering, no bullets\n"
            "- Do not repeat the original question\n"
        )

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        resp   = client.chat.completions.create(
            model       = GROQ_MODEL,
            temperature = 0.4,   # slightly higher than main answer for variety
            max_tokens  = 120,   # tight budget — just 3 short questions
            messages    = [{"role": "user", "content": prompt}],
        )
        raw = resp.choices[0].message.content or ""

        # Parse output — strip numbering/bullets, filter empty/short lines
        questions = []
        for line in raw.strip().splitlines():
            q = line.strip().lstrip("0123456789.-) ").strip()
            if q and len(q) > 5:
                questions.append(q)

        return questions[:FOLLOWUP_COUNT]

    except Exception as e:
        # Non-critical — log quietly and return empty list
        print(f"   ⚠️  Follow-up generation skipped (non-critical): {e}")
        return []

# ==================================================================
# =================== WEB SEARCH FALLBACK =========================
# ==================================================================
# Core logic unchanged. [T3-1] chat_history added. Return → 3-tuple.

def _duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
    """Unchanged from original."""
    if not _DDG_AVAILABLE:
        return []
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(
                f"{query} medical oncology",
                max_results = max_results,
            ):
                results.append({
                    "title":   r.get("title", ""),
                    "url":     r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
        return results
    except Exception as e:
        print(f"   ⚠️  DuckDuckGo search error: {e}")
        return []


def _web_search_fallback(
    rag_answer:     str,
    query:          str,
    patient_report: str,
    chat_history:   list[dict] = None,   # [T3-1] NEW
) -> tuple[str, list, list]:
    """
    Web search fallback — prompt logic unchanged from original.
    [T3-1] chat_history included so web fallback has memory too.
    Return changed to 3-tuple (answer, sources, []) to match
    generate_answer()'s new signature — followups empty for web fallback.
    """
    if chat_history is None:
        chat_history = []

    client      = Groq(api_key=os.getenv("GROQ_API_KEY"))
    web_results = _duckduckgo_search(query)
    web_sources = [{"label": r["url"], "url": r["url"]}
                   for r in web_results if r.get("url")]

    if web_results:
        web_context = "\n\n".join([
            f"[W{i+1}] {r['title']}\nURL: {r['url']}\n{r['snippet']}"
            for i, r in enumerate(web_results)
        ])
        # Prompt unchanged from original
        web_prompt = f"""You are a medical AI assistant.
The user asked a medical question not covered by local clinical literature.
Use the web search results below to provide an accurate answer.

PATIENT REPORT:
{patient_report if patient_report else "No patient report provided."}

WEB SEARCH RESULTS:
{web_context}

QUESTION: {query}

INSTRUCTIONS:
- Answer using the web search results above.
- Cite results using [W1], [W2] etc.
- Explain clearly — avoid heavy jargon.
- End with a disclaimer advising consultation with a qualified doctor.
"""
    else:
        # Prompt unchanged from original
        web_prompt = f"""You are a medical AI assistant.
Answer this medical question using your training knowledge.

PATIENT REPORT:
{patient_report if patient_report else "No patient report provided."}

QUESTION: {query}

INSTRUCTIONS:
- Provide a clear, accurate answer.
- End with a disclaimer advising consultation with a qualified doctor.
"""
        web_sources = [
            {"label": "https://www.cancer.gov",                "url": "https://www.cancer.gov"},
            {"label": "https://www.ncbi.nlm.nih.gov/pubmed/", "url": "https://www.ncbi.nlm.nih.gov/pubmed/"},
        ]

    web_answer = ""
    try:
        # [T3-1] Inject history so web-fallback answer has memory context
        groq_messages = _format_history_for_groq(chat_history)
        groq_messages.append({"role": "user", "content": web_prompt})

        resp = client.chat.completions.create(
            model       = GROQ_MODEL,
            messages    = groq_messages,
            temperature = GROQ_TEMP,
        )
        web_answer = resp.choices[0].message.content or ""
    except Exception as e:
        web_answer = f"Could not generate web answer: {e}"

    divider  = "\n\n---\n\n🌐 **Web Search Result:**\n\n"
    combined = rag_answer.strip() + divider + web_answer.strip()
    # 3-tuple — no follow-ups for web fallback
    return combined, web_sources, []

# ==================================================================
# ================== MAIN: generate_answer ========================
# ==================================================================

def generate_answer(
    query:          str,
    patient_report: str        = "",
    chat_history:   list[dict] = None,   # [T3-1] NEW
    cancer_filter:  str        = "",     # [T3-3] NEW
) -> tuple[str, list, list]:
    """
    Full pipeline: query → Hybrid+MMR → Groq LLM → answer + sources + followups.

    WHAT IS PRESERVED FROM ORIGINAL:
      • Retrieval stack: dense+BM25→RRF→MMR
      • LLM prompt with identical [IMAGE:] instructions and wording
      • Web fallback trigger on _NO_ANSWER_PHRASES
      • Error handling — returns ("Error: ...", [], []) on exception

    WHAT IS NEW:
      [T3-1] chat_history: used for richer retrieval query + Groq messages
      [T3-2] generate_followups() called after answer — 3rd return value
      [T3-3] cancer_filter: narrows both Qdrant and BM25 retrieval
      Return: 3-tuple (was 2-tuple)

    HOW IMAGES STILL WORK (unchanged):
      1. cancer_ingestion.py injected [IMAGE: filename.png] tags into markdown
      2. Those chunks are stored as normal text in Qdrant
      3. Hybrid+MMR retrieves them when relevant
      4. build_context() includes them in the LLM prompt as-is
      5. LLM prompt instructs: use [IMAGE: filename.png] for visuals
      6. LLM writes the tag in its answer
      7. app's render_message_with_images() calls st.image() for each tag
    """
    if chat_history is None:
        chat_history = []

    try:
        print(f"\n🔍 [v4] Query: {query[:70]}...")

        # [T3-1] Build memory-aware retrieval query
        # Richer query → better chunk retrieval for follow-up questions
        retrieval_query = _build_retrieval_query(query, chat_history)
        if retrieval_query != query:
            print(f"   🧠 Retrieval query enriched: {retrieval_query[:80]}...")

        # ── Hybrid + MMR — [T3-3] cancer_filter applied ──────────────
        retriever = get_hybrid_mmr_retriever(cancer_filter=cancer_filter)
        retrieved = retriever.invoke(retrieval_query)

        if not retrieved:
            empty_rag = (
                "According to the provided clinical context, "
                "no relevant information was found for this query."
            )
            return _web_search_fallback(
                empty_rag, query, patient_report, chat_history
            )

        # ── Build context (unchanged from original) ────────────────────
        context_text = build_context(retrieved)

        # ── Sources — with "unknown" fix ───────────────────────────────
        sources = _extract_sources(retrieved)

        # ── LLM prompt — preserved from original, split into system/user
        # Original was a single f-string. Here it is split into
        # system + user so history can be injected between them [T3-1].
        # The instruction text is word-for-word identical to original.
        system_message = (
            "You are an empathetic medical AI assistant helping "
            "cancer patients and clinicians understand medical information."
        )

        # Current user message = patient report + context + question
        # Exact same structure and [IMAGE:] instructions as original
        current_user_msg = f"""PATIENT REPORT:
{patient_report if patient_report else "No patient report provided."}

CLINICAL CONTEXT (from peer-reviewed medical literature):
{context_text}

QUESTION:
{query}

INSTRUCTIONS:
- Answer using ONLY the clinical context provided above.
- Explain clearly — avoid heavy jargon where possible.
- Cite source numbers [1], [2] etc. when referencing specific facts.
- IMPORTANT: If the clinical context contains a "Visual Assets Database"
  section with image references relevant to the question, you MUST
  include them in your answer using this EXACT format:
    [IMAGE: filename.png]
  For example: "As shown in [IMAGE: breast-cancer-review_picture_1.png], ..."
  Only reference images that are explicitly listed in the context.
  Never invent or guess image filenames.
- If the answer is not in the context, clearly state you do not have \
enough information in the clinical context.
- End with a disclaimer advising consultation with a qualified doctor.
"""

        # [T3-1] Build Groq messages:  system → history turns → current query
        # Without history: effectively [system, user] — same as original single message
        groq_messages: list[dict] = [{"role": "system", "content": system_message}]
        groq_messages.extend(_format_history_for_groq(chat_history))
        groq_messages.append({"role": "user", "content": current_user_msg})

        # ── Groq call (unchanged from original) ───────────────────────
        client   = Groq(api_key=os.getenv("GROQ_API_KEY"))
        response = client.chat.completions.create(
            model       = GROQ_MODEL,
            temperature = GROQ_TEMP,
            messages    = groq_messages,
        )
        answer = response.choices[0].message.content or ""

        # ── Web fallback if RAG was insufficient (unchanged) ──────────
        if _rag_has_no_answer(answer):
            print("   ⚠️  RAG insufficient → web search fallback...")
            return _web_search_fallback(answer, query, patient_report, chat_history)

        # [T3-2] Generate follow-up questions after main answer
        cancer_hint = cancer_filter if cancer_filter else ""
        followups   = generate_followups(answer, context_text, cancer_hint)

        return answer, sources, followups

    except Exception as e:
        return f"Error: {str(e)}", [], []

# ==================================================================
# [T3-4] STREAMING: generate_answer_stream
# ==================================================================

def generate_answer_stream(
    query:          str,
    patient_report: str        = "",
    chat_history:   list[dict] = None,   # [T3-1]
    cancer_filter:  str        = "",     # [T3-3]
) -> Generator[str, None, None]:
    """
    [T3-4] NEW — Streaming version of generate_answer.

    Yields raw text tokens from Groq (stream=True).
    The app calls st.write_stream() to render token-by-token output
    instead of waiting for the full response behind a spinner.

    HOW THE APP USES THIS:
      1. stream_gen = generate_answer_stream(query, ...)
      2. st.write_stream(stream_gen)      ← renders tokens live
      3. After streaming completes:
           full_answer = st.session_state["stream_buffer"]
           sources     = st.session_state["stream_sources"]
           followups   = st.session_state["stream_followups"]
      4. Call render_message_with_images(full_answer) to convert any
         [IMAGE: tag] text shown during streaming into actual images.

    WHY session_state FOR SOURCES/FOLLOWUPS:
      Generators yield one type only. Writing metadata to session_state
      after the stream ends is the idiomatic Streamlit approach.

    NOTE ON [IMAGE:] TAGS DURING STREAMING:
      Tags like [IMAGE: breast-cancer-review_picture_1.png] arrive
      split across multiple tokens. Do NOT intercept them mid-stream.
      Let st.write_stream() show the raw text. The post-render pass
      in the app replaces it with the actual image.

    Retrieval path is identical to generate_answer() — same retrievers,
    same context building, same prompt structure.
    """
    import streamlit as st   # local import keeps file usable without streamlit

    if chat_history is None:
        chat_history = []

    # Initialise session state buffers app reads after streaming
    st.session_state["stream_buffer"]    = ""
    st.session_state["stream_sources"]   = []
    st.session_state["stream_followups"] = []

    try:
        print(f"\n🔍 [v4-stream] Query: {query[:70]}...")

        # [T3-1] Memory-aware retrieval query (same as non-streaming)
        retrieval_query = _build_retrieval_query(query, chat_history)

        # ── Retrieval — identical to generate_answer() ────────────────
        retriever = get_hybrid_mmr_retriever(cancer_filter=cancer_filter)
        retrieved = retriever.invoke(retrieval_query)

        if not retrieved:
            msg = (
                "No relevant information found in the clinical literature. "
                "Please try rephrasing your question or consult a medical professional."
            )
            st.session_state["stream_buffer"] = msg
            yield msg
            return

        context_text = build_context(retrieved)
        st.session_state["stream_sources"] = _extract_sources(retrieved)

        # ── Groq messages — same structure as generate_answer() ───────
        system_message = (
            "You are an empathetic medical AI assistant helping "
            "cancer patients and clinicians understand medical information."
        )

        current_user_msg = f"""PATIENT REPORT:
{patient_report if patient_report else "No patient report provided."}

CLINICAL CONTEXT (from peer-reviewed medical literature):
{context_text}

QUESTION:
{query}

INSTRUCTIONS:
- Answer using ONLY the clinical context provided above.
- Explain clearly — avoid heavy jargon where possible.
- Cite source numbers [1], [2] etc. when referencing specific facts.
- IMPORTANT: If the clinical context contains a "Visual Assets Database"
  section with image references relevant to the question, you MUST
  include them in your answer using this EXACT format:
    [IMAGE: filename.png]
  For example: "As shown in [IMAGE: breast-cancer-review_picture_1.png], ..."
  Only reference images explicitly listed in the context.
  Never invent or guess image filenames.
- If the answer is not in the context, clearly state you do not have \
enough information in the clinical context.
- End with a disclaimer advising consultation with a qualified doctor.
"""

        groq_messages: list[dict] = [{"role": "system", "content": system_message}]
        groq_messages.extend(_format_history_for_groq(chat_history))
        groq_messages.append({"role": "user", "content": current_user_msg})

        # ── [T3-4] Groq streaming call ────────────────────────────────
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        stream = client.chat.completions.create(
            model       = GROQ_MODEL,
            temperature = GROQ_TEMP,
            messages    = groq_messages,
            stream      = True,   # ← the only difference from generate_answer()
        )

        full_answer = ""
        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                full_answer += token
                yield token   # ← st.write_stream() consumes each token

        # Store assembled answer for app's post-render image pass
        st.session_state["stream_buffer"] = full_answer

        # [T3-2] Generate follow-ups AFTER stream completes
        # (needs the full answer text — can't do mid-stream)
        cancer_hint = cancer_filter if cancer_filter else ""
        st.session_state["stream_followups"] = generate_followups(
            full_answer, context_text, cancer_hint
        )

    except Exception as e:
        err = f"Stream error: {str(e)}"
        st.session_state["stream_buffer"] = err
        yield err

# ==================================================================
# ============================ DEMO ================================
# ==================================================================

if __name__ == "__main__":
    print("=" * 62)
    print("  cancer_retrieval_v4_ux.py")
    print("  Original pipeline + Tier 3 UX additions")
    print("=" * 62)

    # Test 1: standard queries (no history, no filter)
    tests = [
        ("What topical drug delivery systems are used in breast cancer?", ""),
        ("What is the 5-year survival rate for osteosarcoma?",            "osteosarcoma"),
        ("What is Stage V melanoma survival rate?",                       ""),
    ]
    for q, cf in tests:
        print(f"\n{'─'*62}\n❓ {q}  [filter={cf or 'none'}]")
        answer, sources, followups = generate_answer(q, cancer_filter=cf)
        print(f"📝 {answer[:300]}...")
        print(f"🖼️  Image tags : {'YES ✅' if '[IMAGE:' in answer else 'NO ❌'}")
        print(f"📚 Sources    : {[s['label'] for s in sources]}")
        print(f"💬 Follow-ups : {followups}")

    # Test 2: conversation memory
    print(f"\n{'─'*62}")
    print("🧠 Memory test — follow-up without restating cancer type")
    history = [
        {"role": "user",      "content": "Tell me about breast cancer treatment."},
        {"role": "assistant", "content": "Breast cancer treatment options include surgery..."},
    ]
    answer, sources, followups = generate_answer(
        query        = "what about for HER2 positive patients specifically?",
        chat_history = history,
    )
    print(f"📝 {answer[:300]}...")
    print(f"💬 Follow-ups: {followups}")