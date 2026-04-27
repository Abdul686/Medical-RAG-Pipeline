# from __future__ import annotations

# import os
# import json
# import math
# from pathlib import Path
# from typing import Any, List, Optional
# from dotenv import load_dotenv

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_qdrant import QdrantVectorStore
# from langchain_community.retrievers import BM25Retriever
# from langchain_core.documents import Document
# from langchain_core.retrievers import BaseRetriever
# from groq import Groq

# try:
#     from duckduckgo_search import DDGS
#     _DDG_AVAILABLE = True
# except ImportError:
#     _DDG_AVAILABLE = False

# load_dotenv()
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# # ==================================================================
# # ========================== CONFIG ================================
# # ==================================================================

# BASE_DIR   = Path(__file__).parent
# QDRANT_DIR = BASE_DIR / "vector_db" / "qdrantt_store"   # double-t
# CHUNK_DIR  = BASE_DIR / "output" / "chunks"
# IMAGE_DIR  = BASE_DIR / "output" / "images"

# COLLECTION_REVIEWS = "medical_reviews"

# EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# K_DENSE     = 30
# K_SPARSE    = 30
# K_RRF_FINAL = 30
# K_MMR_FINAL = 15
# MMR_LAMBDA  = 0.6
# RRF_K       = 60

# GROQ_MODEL = "llama-3.3-70b-versatile"
# GROQ_TEMP  = 0.1

# _NO_ANSWER_PHRASES = [
#     "do not have enough information",
#     "not mentioned in",
#     "not provided in",
#     "not found in the context",
#     "cannot find",
#     "no information",
#     "not in the context",
#     "not recognized",
#     "not described",
#     "no mention of",
# ]

# # ==================================================================
# # ======================== EMBEDDINGS ==============================
# # ==================================================================

# _embed_model: Optional[HuggingFaceEmbeddings] = None

# def get_embeddings() -> HuggingFaceEmbeddings:
#     global _embed_model
#     if _embed_model is None:
#         print("   Loading embedding model (once)...")
#         _embed_model = HuggingFaceEmbeddings(
#             model_name    = EMBEDDING_MODEL,
#             model_kwargs  = {"device": "cpu"},
#             encode_kwargs = {"normalize_embeddings": True},
#         )
#     return _embed_model

# # ==================================================================
# # =================== STAGE 1A: DENSE =============================
# # ==================================================================

# def get_dense_retriever() -> BaseRetriever:
#     vector_store = QdrantVectorStore.from_existing_collection(
#         embedding       = get_embeddings(),
#         path            = str(QDRANT_DIR),
#         collection_name = COLLECTION_REVIEWS,
#     )
#     return vector_store.as_retriever(search_kwargs={"k": K_DENSE})

# # ==================================================================
# # =================== STAGE 1B: BM25 ==============================
# # ==================================================================

# _bm25_retriever: Optional[BM25Retriever] = None

# def get_bm25_retriever() -> BM25Retriever:
#     global _bm25_retriever
#     if _bm25_retriever is not None:
#         return _bm25_retriever

#     print("   Building BM25 index...")
#     documents = []
#     for json_path in sorted(CHUNK_DIR.glob("*_chunks.json")):
#         with open(json_path, "r", encoding="utf-8") as f:
#             for chunk in json.load(f):
#                 documents.append(Document(
#                     page_content = chunk.get("content", ""),
#                     metadata     = chunk,
#                 ))

#     if not documents:
#         raise FileNotFoundError(
#             f"No chunk files in {CHUNK_DIR}. "
#             "Run cancer_ingestion.py first."
#         )

#     _bm25_retriever   = BM25Retriever.from_documents(documents)
#     _bm25_retriever.k = K_SPARSE
#     print(f"   BM25 ready: {len(documents)} chunks indexed")
#     return _bm25_retriever

# # ==================================================================
# # =================== STAGE 1C: RRF MERGE =========================
# # ==================================================================

# def reciprocal_rank_fusion(
#     dense_docs:  List[Document],
#     sparse_docs: List[Document],
#     k:     int = RRF_K,
#     top_n: int = K_RRF_FINAL,
# ) -> List[Document]:
#     scores:  dict[str, float]    = {}
#     doc_map: dict[str, Document] = {}

#     for rank, doc in enumerate(dense_docs):
#         did = doc.metadata.get("chunk_id", str(id(doc)))
#         scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank + 1)
#         doc_map[did] = doc

#     for rank, doc in enumerate(sparse_docs):
#         did = doc.metadata.get("chunk_id", str(id(doc)))
#         scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank + 1)
#         doc_map[did] = doc

#     sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
#     return [doc_map[i] for i in sorted_ids[:top_n]]

# # ==================================================================
# # =================== STAGE 2: MMR ================================
# # ==================================================================

# def _cosine(v1: List[float], v2: List[float]) -> float:
#     dot   = sum(a * b for a, b in zip(v1, v2))
#     norm1 = math.sqrt(sum(a * a for a in v1))
#     norm2 = math.sqrt(sum(b * b for b in v2))
#     return 0.0 if (norm1 == 0 or norm2 == 0) else dot / (norm1 * norm2)


# def mmr_rerank(
#     query:       str,
#     candidates:  List[Document],
#     embed_model: HuggingFaceEmbeddings,
#     k:           int   = K_MMR_FINAL,
#     lambda_mult: float = MMR_LAMBDA,
# ) -> List[Document]:
#     if not candidates or len(candidates) <= k:
#         return candidates

#     query_vec = embed_model.embed_query(query)
#     doc_vecs  = embed_model.embed_documents([d.page_content for d in candidates])
#     relevance = [_cosine(v, query_vec) for v in doc_vecs]

#     selected:  List[int] = []
#     remaining: List[int] = list(range(len(candidates)))

#     for _ in range(min(k, len(candidates))):
#         if not selected:
#             best = max(remaining, key=lambda i: relevance[i])
#         else:
#             best, best_score = -1, float("-inf")
#             for idx in remaining:
#                 max_sim = max(_cosine(doc_vecs[idx], doc_vecs[s]) for s in selected)
#                 score   = lambda_mult * relevance[idx] - (1 - lambda_mult) * max_sim
#                 if score > best_score:
#                     best_score, best = score, idx
#         selected.append(best)
#         remaining.remove(best)

#     return [candidates[i] for i in selected]

# # ==================================================================
# # ================= HYBRID + MMR RETRIEVER ========================
# # ==================================================================

# class HybridMMRRetriever(BaseRetriever):
#     dense_ret:   Any = None
#     sparse_ret:  Any = None
#     embed_model: Any = None

#     def _get_relevant_documents(self, query: str) -> List[Document]:
#         dense_docs  = self.dense_ret.invoke(query)
#         sparse_docs = self.sparse_ret.invoke(query)
#         rrf_results = reciprocal_rank_fusion(dense_docs, sparse_docs)
#         return mmr_rerank(query, rrf_results, self.embed_model)


# def get_hybrid_mmr_retriever() -> HybridMMRRetriever:
#     return HybridMMRRetriever(
#         dense_ret   = get_dense_retriever(),
#         sparse_ret  = get_bm25_retriever(),
#         embed_model = get_embeddings(),
#     )

# # ==================================================================
# # ========================= HELPERS ================================
# # ==================================================================

# def build_context(docs: List[Document]) -> str:
#     """
#     Numbered context string for LLM prompt.
#     Chunks that contain [IMAGE: filename.png] tags are included as-is —
#     the LLM sees the tag and uses it in its answer.
#     """
#     parts = []
#     for i, doc in enumerate(docs, 1):
#         sf = (
#             doc.metadata.get("source_file")
#             or doc.metadata.get("source")
#             or doc.metadata.get("chunk_id", "").rsplit("_", 1)[0]
#             or "unknown"
#         )
#         parts.append(
#             f"[{i}] Source: {sf} | "
#             f"Cancer: {doc.metadata.get('cancer_type', 'general')} | "
#             f"Section: {doc.metadata.get('section_hierarchy', 'Body')}\n"
#             f"{doc.page_content}"
#         )
#     return "\n\n".join(parts)


# def _rag_has_no_answer(answer: str) -> bool:
#     lower = answer.lower()
#     return any(p in lower for p in _NO_ANSWER_PHRASES)

# # ==================================================================
# # =================== WEB SEARCH FALLBACK =========================
# # ==================================================================

# def _duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
#     if not _DDG_AVAILABLE:
#         return []
#     try:
#         results = []
#         with DDGS() as ddgs:
#             for r in ddgs.text(
#                 f"{query} medical oncology",
#                 max_results = max_results,
#             ):
#                 results.append({
#                     "title":   r.get("title", ""),
#                     "url":     r.get("href", ""),
#                     "snippet": r.get("body", ""),
#                 })
#         return results
#     except Exception as e:
#         print(f"   ⚠️  DuckDuckGo search error: {e}")
#         return []


# def _web_search_fallback(
#     rag_answer:     str,
#     query:          str,
#     patient_report: str,
# ) -> tuple[str, list]:
#     client      = Groq(api_key=os.getenv("GROQ_API_KEY"))
#     web_results = _duckduckgo_search(query)
#     web_sources = [{"label": r["url"], "url": r["url"]}
#                    for r in web_results if r.get("url")]

#     if web_results:
#         web_context = "\n\n".join([
#             f"[W{i+1}] {r['title']}\nURL: {r['url']}\n{r['snippet']}"
#             for i, r in enumerate(web_results)
#         ])
#         web_prompt = f"""You are a medical AI assistant.
# The user asked a medical question not covered by local clinical literature.
# Use the web search results below to provide an accurate answer.

# PATIENT REPORT:
# {patient_report if patient_report else "No patient report provided."}

# WEB SEARCH RESULTS:
# {web_context}

# QUESTION: {query}

# INSTRUCTIONS:
# - Answer using the web search results above.
# - Cite results using [W1], [W2] etc.
# - Explain clearly — avoid heavy jargon.
# - End with a disclaimer advising consultation with a qualified doctor.
# """
#     else:
#         web_prompt = f"""You are a medical AI assistant.
# Answer this medical question using your training knowledge.

# PATIENT REPORT:
# {patient_report if patient_report else "No patient report provided."}

# QUESTION: {query}

# INSTRUCTIONS:
# - Provide a clear, accurate answer.
# - End with a disclaimer advising consultation with a qualified doctor.
# """
#         web_sources = [
#             {"label": "https://www.cancer.gov",                  "url": "https://www.cancer.gov"},
#             {"label": "https://www.ncbi.nlm.nih.gov/pubmed/",   "url": "https://www.ncbi.nlm.nih.gov/pubmed/"},
#         ]

#     web_answer = ""
#     try:
#         resp       = client.chat.completions.create(
#             model       = GROQ_MODEL,
#             messages    = [{"role": "user", "content": web_prompt}],
#             temperature = GROQ_TEMP,
#         )
#         web_answer = resp.choices[0].message.content or ""
#     except Exception as e:
#         web_answer = f"Could not generate web answer: {e}"

#     divider  = "\n\n---\n\n🌐 **Web Search Result:**\n\n"
#     combined = rag_answer.strip() + divider + web_answer.strip()
#     return combined, web_sources

# # ==================================================================
# # ================== MAIN: generate_answer ========================
# # ==================================================================

# def generate_answer(
#     query:          str,
#     patient_report: str = "",
# ) -> tuple[str, list]:
#     """
#     Full v3 pipeline: query → Hybrid+MMR → Groq LLM → answer + sources.

#     RETURN SIGNATURE: (answer_str, sources_list)
#     TWO values — the figures list from v2 is removed.
#     Images now travel inline in the answer string as [IMAGE: tag] tokens.
#     app.py's render_message_with_images() handles rendering.

#     HOW IMAGES APPEAR:
#       1. cancer_ingestion.py injected this into markdown:
#            ## Extracted Visual Assets Database
#            - [IMAGE: breast-cancer-review_picture_1.png]
#              Caption: Figure 1. Different topical drug delivery...
#       2. That section was chunked and stored in Qdrant as normal text.
#       3. When a relevant query arrives, the image-tag chunk is retrieved
#          by Hybrid+MMR (BM25 matches "IMAGE", "picture", caption words).
#       4. build_context() includes the chunk in the LLM prompt as-is.
#       5. The LLM prompt instructs: use [IMAGE: filename.png] for visuals.
#       6. LLM writes [IMAGE: breast-cancer-review_picture_1.png] in answer.
#       7. render_message_with_images() in app.py calls st.image() on it.
#     """
#     try:
#         print(f"\n🔍 [v3] Query: {query[:70]}...")

#         # ── Hybrid + MMR ──────────────────────────────────────
#         retriever = get_hybrid_mmr_retriever()
#         retrieved = retriever.invoke(query)

#         if not retrieved:
#             empty_rag = (
#                 "According to the provided clinical context, "
#                 "no relevant information was found for this query."
#             )
#             return _web_search_fallback(empty_rag, query, patient_report)

#         # ── Build context — image-tag chunks included ─────────
#         context_text = build_context(retrieved)

#         # ── RAG sources ───────────────────────────────────────
#         sources: list[dict] = []
#         seen: set = set()
#         for doc in retrieved:
#             sf = (
#                 doc.metadata.get("source_file")
#                 or doc.metadata.get("source")
#                 or doc.metadata.get("chunk_id", "").rsplit("_", 1)[0]
#                 or "unknown"
#             )
#             url = doc.metadata.get("source_url", "")
#             if sf not in seen:
#                 seen.add(sf)
#                 sources.append({"label": sf, "url": url})

#         # ── LLM prompt ────────────────────────────────────────
#         # KEY INSTRUCTION: tell the LLM to use [IMAGE: tag] when
#         # the context contains a visual asset reference.
#         prompt = f"""You are an empathetic medical AI assistant helping \
# cancer patients and clinicians understand medical information.

# PATIENT REPORT:
# {patient_report if patient_report else "No patient report provided."}

# CLINICAL CONTEXT (from peer-reviewed medical literature):
# {context_text}

# QUESTION:
# {query}

# INSTRUCTIONS:
# - Answer using ONLY the clinical context provided above.
# - Explain clearly — avoid heavy jargon where possible.
# - Cite source numbers [1], [2] etc. when referencing specific facts.
# - IMPORTANT: If the clinical context contains a "Visual Assets Database"
#   section with image references relevant to the question, you MUST
#   include them in your answer using this EXACT format:
#     [IMAGE: filename.png]
#   For example: "As shown in [IMAGE: breast-cancer-review_picture_1.png], ..."
#   Only reference images that are explicitly listed in the context.
#   Never invent or guess image filenames.
# - If the answer is not in the context, clearly state you do not have \
# enough information in the clinical context.
# - End with a disclaimer advising consultation with a qualified doctor.
# """

#         # ── Groq LLM ─────────────────────────────────────────
#         client   = Groq(api_key=os.getenv("GROQ_API_KEY"))
#         response = client.chat.completions.create(
#             model       = GROQ_MODEL,
#             temperature = GROQ_TEMP,
#             messages    = [{"role": "user", "content": prompt}],
#         )
#         answer = response.choices[0].message.content or ""

#         # ── Web fallback if RAG was insufficient ──────────────
#         if _rag_has_no_answer(answer):
#             print("   ⚠️  RAG insufficient → web search fallback...")
#             return _web_search_fallback(answer, query, patient_report)

#         return answer, sources

#     except Exception as e:
#         return f"Error: {str(e)}", []


# if __name__ == "__main__":
#     print("=" * 62)
#     print("  cancer_retrieval_v3_imagetag.py")
#     print("  Hybrid + MMR + Image-Tag Strategy")
#     print("=" * 62)

#     tests = [
#         "What topical drug delivery systems are used in breast cancer?",
#         "What does the PRISMA flowchart show for systematic review?",
#         "What is the 5-year survival rate for osteosarcoma?",
#         "What is Stage V melanoma survival rate?",
#     ]

#     for q in tests:
#         print(f"\n{'─'*62}\n❓ {q}")
#         answer, sources = generate_answer(q)
#         print(f"📝 {answer[:300]}...")
#         has_images = "[IMAGE:" in answer
#         print(f"🖼️  Image tags in answer: {'YES ✅' if has_images else 'NO ❌'}")
#         print(f"📚 Sources: {[s['label'] for s in sources]}")


# Attempt :2


# ==================================================================
# =================== cancer_retrieval_v4_ux.py ====================
#
# VERSION  : v4 — Tier 3 UX + Clinical Workflow
# PREVIOUS : cancer_retrieval_v3_imagetag.py
# WORKS WITH:
#   cancer_ingestion.py   (v4 Image-Tag Pipeline)
#   cancer_app_v3_ux.py   (new app — use this, not cancer_app_v2.py)
#
# ── WHAT IS NEW vs v3 ─────────────────────────────────────────────
#
#   [T3-1] CONVERSATION MEMORY
#     generate_answer() now accepts chat_history: list[dict].
#     The last N turns are injected into the Groq messages array
#     so the LLM remembers what was said earlier in the session.
#     History ALSO shapes retrieval: a condensed "retrieval query"
#     is built from history + current question before hitting Qdrant,
#     so follow-ups like "what about stage 3?" retrieve the right chunks.
#
#   [T3-2] SUGGESTED FOLLOW-UPS
#     generate_followups(answer, context, cancer_type) calls Groq once
#     more (small, fast call) and returns 3 short follow-up questions.
#     The app renders them as clickable buttons.
#     This is a SEPARATE function so the app can skip it if needed.
#
#   [T3-3] CANCER TYPE FILTER
#     generate_answer() accepts cancer_filter: str (e.g. "breast").
#     When set, Qdrant dense search is narrowed with a must-filter on
#     the cancer_type metadata field.
#     BM25 results are post-filtered in Python (BM25 has no native filter).
#
#   [T3-4] STREAMING SUPPORT
#     generate_answer_stream() is a new generator function.
#     It yields raw text tokens from Groq stream=True.
#     The app uses st.write_stream() to consume it.
#     Because image tags arrive mid-stream, the app does a
#     post-render pass after streaming completes to resolve [IMAGE:] tags.
#     Sources and follow-ups are returned via session_state (not yielded)
#     so the app can render them after the stream finishes.
#
# ── WHAT IS KEPT FROM v3 ──────────────────────────────────────────
#   - Hybrid retrieval: Dense (Qdrant) + BM25 → RRF → MMR
#   - [IMAGE: tag] injection strategy (unchanged)
#   - Web search fallback via DuckDuckGo
#   - Source label fix (never shows "unknown")
#   - All config constants (GROQ_MODEL, K_DENSE, etc.)
#
# ── RETURN SIGNATURES ─────────────────────────────────────────────
#   generate_answer(query, patient_report, chat_history, cancer_filter)
#     → (answer_str, sources_list, followups_list)
#     THREE values now (added followups_list).
#
#   generate_answer_stream(query, patient_report, chat_history, cancer_filter)
#     → Generator[str, None, None]  (yields text tokens)
#     Sources and follow-ups written to st.session_state by the generator.
#
# ── HOW TO RUN ────────────────────────────────────────────────────
#   streamlit run cancer_app_v3_ux.py
# ==================================================================

# from __future__ import annotations

# import os
# import re
# import json
# import math
# from pathlib import Path
# from typing import Any, Generator, List, Optional
# from dotenv import load_dotenv

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_qdrant import QdrantVectorStore
# from langchain_qdrant import QdrantVectorStore
# from langchain_community.retrievers import BM25Retriever
# from langchain_core.documents import Document
# from langchain_core.retrievers import BaseRetriever
# from groq import Groq

# # [T3-3] Qdrant filter imports for cancer_type filtering
# try:
#     from qdrant_client.models import Filter, FieldCondition, MatchValue
#     _QDRANT_FILTER_AVAILABLE = True
# except ImportError:
#     _QDRANT_FILTER_AVAILABLE = False

# try:
#     from duckduckgo_search import DDGS
#     _DDG_AVAILABLE = True
# except ImportError:
#     _DDG_AVAILABLE = False

# load_dotenv()

# # ==================================================================
# # ========================== CONFIG ================================
# # ==================================================================

# BASE_DIR   = Path(__file__).parent
# QDRANT_DIR = BASE_DIR / "vector_db" / "qdrantt_store"   # double-t — do not fix
# CHUNK_DIR  = BASE_DIR / "output" / "chunks"
# IMAGE_DIR  = BASE_DIR / "output" / "images"

# COLLECTION_REVIEWS = "medical_reviews"
# EMBEDDING_MODEL    = "BAAI/bge-base-en-v1.5"

# K_DENSE     = 20
# K_SPARSE    = 20
# K_RRF_FINAL = 20
# K_MMR_FINAL = 8
# MMR_LAMBDA  = 0.6
# RRF_K       = 60

# GROQ_MODEL = "llama-3.3-70b-versatile"
# GROQ_TEMP  = 0.1

# # [T3-1] How many past conversation turns to include in the LLM prompt.
# # Each "turn" = 1 user message + 1 assistant message.
# # Keep this low (3-5) to avoid bloating the context window.
# MEMORY_TURNS = 4

# # [T3-2] Number of follow-up questions to generate after each answer.
# FOLLOWUP_COUNT = 3

# # Phrases that indicate the RAG answer has no usable content.
# # When detected, the pipeline falls back to web search.
# _NO_ANSWER_PHRASES = [
#     "do not have enough information",
#     "not mentioned in",
#     "not provided in",
#     "not found in the context",
#     "cannot find",
#     "no information",
#     "not in the context",
#     "not recognized",
#     "not described",
#     "no mention of",
# ]

# # ==================================================================
# # ======================== EMBEDDINGS ==============================
# # ==================================================================

# _embed_model: Optional[HuggingFaceEmbeddings] = None

# def get_embeddings() -> HuggingFaceEmbeddings:
#     """Singleton — model loaded once, reused for all queries."""
#     global _embed_model
#     if _embed_model is None:
#         print("   Loading embedding model (once)...")
#         _embed_model = HuggingFaceEmbeddings(
#             model_name    = EMBEDDING_MODEL,
#             model_kwargs  = {"device": "cpu"},
#             encode_kwargs = {"normalize_embeddings": True},
#         )
#     return _embed_model

# # ==================================================================
# # =================== STAGE 1A: DENSE RETRIEVAL ===================
# # ==================================================================

# def get_dense_retriever(cancer_filter: str = "") -> BaseRetriever:
#     """
#     Returns a Qdrant dense retriever.

#     [T3-3] CANCER TYPE FILTER:
#     If cancer_filter is set (e.g. "breast"), adds a Qdrant must-filter
#     on the cancer_type metadata field so only chunks from that cancer
#     type are retrieved. If cancer_filter is empty or "all", no filter
#     is applied and all cancer types are searched.
#     """
#     vector_store = QdrantVectorStore.from_existing_collection(
#         embedding       = get_embeddings(),
#         path            = str(QDRANT_DIR),
#         collection_name = COLLECTION_REVIEWS,
#     )

#     # [T3-3] Build Qdrant filter only when a specific cancer type is selected
#     search_kwargs: dict = {"k": K_DENSE}
#     if cancer_filter and cancer_filter.lower() not in ("", "all"):
#         if _QDRANT_FILTER_AVAILABLE:
#             search_kwargs["filter"] = Filter(
#                 must=[
#                     FieldCondition(
#                         key   = "cancer_type",
#                         match = MatchValue(value=cancer_filter.lower()),
#                     )
#                 ]
#             )
#             print(f"   🔍 Dense filter: cancer_type = '{cancer_filter}'")
#         else:
#             # Qdrant models not importable — fall back to unfiltered search
#             print("   ⚠️  Qdrant filter models not available — ignoring cancer filter")

#     return vector_store.as_retriever(search_kwargs=search_kwargs)


# # ==================================================================
# # =================== STAGE 1B: BM25 RETRIEVAL ====================
# # ==================================================================

# _bm25_retriever: Optional[BM25Retriever] = None

# def get_bm25_retriever() -> BM25Retriever:
#     """
#     Builds BM25 index from saved chunk JSON files (once, then cached).
#     BM25 does not support metadata filters natively.
#     [T3-3] Cancer type filtering for BM25 is done as a post-filter
#     step inside reciprocal_rank_fusion().
#     """
#     global _bm25_retriever
#     if _bm25_retriever is not None:
#         return _bm25_retriever

#     print("   Building BM25 index...")
#     documents = []
#     for json_path in sorted(CHUNK_DIR.glob("*_chunks.json")):
#         with open(json_path, "r", encoding="utf-8") as f:
#             for chunk in json.load(f):
#                 documents.append(Document(
#                     page_content = chunk.get("content", ""),
#                     metadata     = chunk,
#                 ))

#     if not documents:
#         raise FileNotFoundError(
#             f"No chunk files found in {CHUNK_DIR}. "
#             "Run cancer_ingestion.py first."
#         )

#     _bm25_retriever   = BM25Retriever.from_documents(documents)
#     _bm25_retriever.k = K_SPARSE
#     print(f"   BM25 ready: {len(documents)} chunks indexed")
#     return _bm25_retriever


# # ==================================================================
# # =================== STAGE 1C: RRF MERGE =========================
# # ==================================================================

# def reciprocal_rank_fusion(
#     dense_docs:    List[Document],
#     sparse_docs:   List[Document],
#     k:             int = RRF_K,
#     top_n:         int = K_RRF_FINAL,
#     cancer_filter: str = "",        # [T3-3] post-filter for BM25 results
# ) -> List[Document]:
#     """
#     Merges dense and sparse results using Reciprocal Rank Fusion.

#     [T3-3] cancer_filter: if set, BM25 results whose cancer_type metadata
#     does not match are excluded BEFORE scoring. Dense results are already
#     filtered by Qdrant upstream. This keeps both lists on equal footing.
#     """
#     scores:  dict[str, float]    = {}
#     doc_map: dict[str, Document] = {}

#     # Score dense results (already filtered by Qdrant if filter was set)
#     for rank, doc in enumerate(dense_docs):
#         did = doc.metadata.get("chunk_id", str(id(doc)))
#         scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank + 1)
#         doc_map[did] = doc

#     # [T3-3] Post-filter BM25 results by cancer_type before scoring
#     filtered_sparse = sparse_docs
#     if cancer_filter and cancer_filter.lower() not in ("", "all"):
#         filtered_sparse = [
#             doc for doc in sparse_docs
#             if doc.metadata.get("cancer_type", "").lower() == cancer_filter.lower()
#         ]

#     for rank, doc in enumerate(filtered_sparse):
#         did = doc.metadata.get("chunk_id", str(id(doc)))
#         scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank + 1)
#         doc_map[did] = doc

#     sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
#     return [doc_map[i] for i in sorted_ids[:top_n]]


# # ==================================================================
# # =================== STAGE 2: MMR ================================
# # ==================================================================

# def _cosine(v1: List[float], v2: List[float]) -> float:
#     dot   = sum(a * b for a, b in zip(v1, v2))
#     norm1 = math.sqrt(sum(a * a for a in v1))
#     norm2 = math.sqrt(sum(b * b for b in v2))
#     return 0.0 if (norm1 == 0 or norm2 == 0) else dot / (norm1 * norm2)


# def mmr_rerank(
#     query:       str,
#     candidates:  List[Document],
#     embed_model: HuggingFaceEmbeddings,
#     k:           int   = K_MMR_FINAL,
#     lambda_mult: float = MMR_LAMBDA,
# ) -> List[Document]:
#     """Maximal Marginal Relevance — balances relevance vs diversity."""
#     if not candidates or len(candidates) <= k:
#         return candidates

#     query_vec = embed_model.embed_query(query)
#     doc_vecs  = embed_model.embed_documents([d.page_content for d in candidates])
#     relevance = [_cosine(v, query_vec) for v in doc_vecs]

#     selected:  List[int] = []
#     remaining: List[int] = list(range(len(candidates)))

#     for _ in range(min(k, len(candidates))):
#         if not selected:
#             best = max(remaining, key=lambda i: relevance[i])
#         else:
#             best, best_score = -1, float("-inf")
#             for idx in remaining:
#                 max_sim = max(_cosine(doc_vecs[idx], doc_vecs[s]) for s in selected)
#                 score   = lambda_mult * relevance[idx] - (1 - lambda_mult) * max_sim
#                 if score > best_score:
#                     best_score, best = score, idx
#         selected.append(best)
#         remaining.remove(best)

#     return [candidates[i] for i in selected]


# # ==================================================================
# # ================= HYBRID + MMR RETRIEVER ========================
# # ==================================================================

# class HybridMMRRetriever(BaseRetriever):
#     """
#     Custom LangChain retriever combining Dense + BM25 → RRF → MMR.
#     [T3-3] cancer_filter passed through to dense retriever and RRF.
#     """
#     dense_ret:     Any = None
#     sparse_ret:    Any = None
#     embed_model:   Any = None
#     cancer_filter: str = ""    # [T3-3]

#     def _get_relevant_documents(self, query: str) -> List[Document]:
#         dense_docs  = self.dense_ret.invoke(query)
#         sparse_docs = self.sparse_ret.invoke(query)
#         rrf_results = reciprocal_rank_fusion(
#             dense_docs,
#             sparse_docs,
#             cancer_filter = self.cancer_filter,   # [T3-3]
#         )
#         return mmr_rerank(query, rrf_results, self.embed_model)


# def get_hybrid_mmr_retriever(cancer_filter: str = "") -> HybridMMRRetriever:
#     """
#     [T3-3] cancer_filter is forwarded to both the dense retriever
#     (Qdrant native filter) and RRF (BM25 post-filter).
#     """
#     return HybridMMRRetriever(
#         dense_ret     = get_dense_retriever(cancer_filter),
#         sparse_ret    = get_bm25_retriever(),
#         embed_model   = get_embeddings(),
#         cancer_filter = cancer_filter,    # [T3-3]
#     )


# # ==================================================================
# # ========================= HELPERS ================================
# # ==================================================================

# def build_context(docs: List[Document]) -> str:
#     """
#     Numbered context string for LLM prompt.
#     [IMAGE: tag] chunks are included as-is — the LLM sees the tag
#     and uses it in its answer (v4 image-tag strategy, unchanged).
#     """
#     parts = []
#     for i, doc in enumerate(docs, 1):
#         sf = (
#             doc.metadata.get("source_file")
#             or doc.metadata.get("source")
#             or doc.metadata.get("chunk_id", "").rsplit("_", 1)[0]
#             or "unknown"
#         )
#         parts.append(
#             f"[{i}] Source: {sf} | "
#             f"Cancer: {doc.metadata.get('cancer_type', 'general')} | "
#             f"Section: {doc.metadata.get('section_hierarchy', 'Body')}\n"
#             f"{doc.page_content}"
#         )
#     return "\n\n".join(parts)


# def _extract_sources(retrieved: List[Document]) -> list[dict]:
#     """
#     Builds the sources list from retrieved chunks.
#     Strips _cap_NNNN and _NNNN suffixes to get clean paper names.
#     Never adds 'unknown' entries (skips blank sources entirely).
#     Unchanged from v3.
#     """
#     sources: list[dict] = []
#     seen:    set        = set()
#     for doc in retrieved:
#         sf = doc.metadata.get("source_file", "").strip()

#         # Derive from chunk_id if source_file is missing or blank
#         if not sf:
#             cid = doc.metadata.get("chunk_id", "")
#             if cid:
#                 sf = re.sub(r'_cap_\d+$', '', cid)
#                 sf = re.sub(r'_\d{4}$',   '', sf)

#         # Still blank → skip entirely (don't add "unknown")
#         if not sf:
#             continue

#         url = doc.metadata.get("source_url", "")
#         if sf not in seen:
#             seen.add(sf)
#             sources.append({"label": sf, "url": url})

#     return sources


# def _rag_has_no_answer(answer: str) -> bool:
#     """Returns True if the LLM's answer signals it couldn't find info."""
#     lower = answer.lower()
#     return any(p in lower for p in _NO_ANSWER_PHRASES)


# # ==================================================================
# # [T3-1] RETRIEVAL QUERY BUILDER — memory-aware
# # ==================================================================

# def _build_retrieval_query(
#     query:        str,
#     chat_history: list[dict],
# ) -> str:
#     """
#     [T3-1] CONVERSATION MEMORY — retrieval side.

#     Constructs a richer retrieval query by prepending the last user
#     message from history. This means follow-up questions like
#     "what about stage 3?" retrieve relevant chunks even though the
#     current query alone has no cancer-type context.

#     We only look at the last user turn (not the full history) to
#     keep the query short and avoid confusing the embedding model.

#     Example:
#       history[-2] = {"role": "user", "content": "Tell me about breast cancer treatment"}
#       query       = "what about for HER2 positive patients?"
#       result      = "breast cancer treatment — what about for HER2 positive patients?"
#     """
#     if not chat_history:
#         return query

#     # Find the most recent user message in history
#     last_user_msg = ""
#     for turn in reversed(chat_history):
#         if turn.get("role") == "user":
#             # Truncate to 120 chars to keep the combined query compact
#             last_user_msg = turn.get("content", "")[:120].strip()
#             break

#     if last_user_msg and last_user_msg.lower() != query.lower():
#         return f"{last_user_msg} — {query}"

#     return query


# # ==================================================================
# # [T3-1] HISTORY FORMATTER — for Groq messages array
# # ==================================================================

# def _format_history_for_groq(
#     chat_history: list[dict],
#     max_turns:    int = MEMORY_TURNS,
# ) -> list[dict]:
#     """
#     [T3-1] CONVERSATION MEMORY — LLM side.

#     Converts st.session_state.messages format to Groq messages format,
#     keeping only the last max_turns turns.

#     Input format (from session_state):
#       [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]

#     Output format (for Groq):
#       [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]

#     We strip [IMAGE: ...] tags from assistant messages before sending
#     to the LLM — the model does not need to see its own image tags
#     as history, and they consume tokens unnecessarily.

#     We also truncate long assistant answers to 400 chars in history
#     to keep token usage manageable.
#     """
#     if not chat_history:
#         return []

#     # Keep only the last max_turns * 2 messages (each turn = user + assistant)
#     recent = chat_history[-(max_turns * 2):]

#     groq_messages = []
#     for turn in recent:
#         role    = turn.get("role", "")
#         content = turn.get("content", "").strip()

#         # Skip empty turns and system-level auto-analysis prompts
#         if not content:
#             continue
#         if "patient report loaded" in content.lower():
#             continue

#         # Strip [IMAGE: ...] tags from assistant history (saves tokens)
#         if role == "assistant":
#             content = re.sub(r'\[IMAGE:\s*[^\]]+\]', '[figure]', content)
#             # Truncate very long assistant answers in history
#             if len(content) > 400:
#                 content = content[:400] + "…"

#         if role in ("user", "assistant"):
#             groq_messages.append({"role": role, "content": content})

#     return groq_messages


# # ==================================================================
# # [T3-2] FOLLOW-UP QUESTION GENERATOR
# # ==================================================================

# def generate_followups(
#     answer:      str,
#     context:     str,
#     cancer_type: str = "",
# ) -> list[str]:
#     """
#     [T3-2] SUGGESTED FOLLOW-UPS.

#     Makes a small, fast Groq call to generate FOLLOWUP_COUNT
#     follow-up questions based on the answer and retrieved context.

#     Returns a list of strings (the questions).
#     Returns [] on any error — follow-ups are non-critical.

#     Design decisions:
#     - Uses a separate Groq call (not the main answer call) so it
#       can be disabled or skipped without touching the main pipeline.
#     - Temperature 0.4 (slightly higher than main answer) for variety.
#     - Asks for short, patient-friendly questions.
#     - Cancer type hint helps generate more relevant follow-ups.
#     """
#     try:
#         cancer_hint = f" about {cancer_type} cancer" if cancer_type else ""
#         prompt = (
#             f"Based on this medical answer{cancer_hint}, suggest exactly "
#             f"{FOLLOWUP_COUNT} short follow-up questions a patient might ask next.\n\n"
#             f"ANSWER:\n{answer[:600]}\n\n"
#             f"CONTEXT SUMMARY:\n{context[:400]}\n\n"
#             "Rules:\n"
#             "- Each question must be under 12 words\n"
#             "- Make questions specific and clinically useful\n"
#             "- Output ONLY the questions, one per line, no numbering, no bullets\n"
#             "- Do not repeat the original question\n"
#         )

#         client   = Groq(api_key=os.getenv("GROQ_API_KEY"))
#         response = client.chat.completions.create(
#             model       = GROQ_MODEL,
#             temperature = 0.4,   # slightly higher for variety
#             max_tokens  = 120,   # keep it tight — just 3 short questions
#             messages    = [{"role": "user", "content": prompt}],
#         )
#         raw = response.choices[0].message.content or ""

#         # Parse into a clean list — strip empty lines and any leading symbols
#         questions = []
#         for line in raw.strip().splitlines():
#             q = line.strip().lstrip("0123456789.-) ").strip()
#             if q and len(q) > 5:
#                 questions.append(q)

#         return questions[:FOLLOWUP_COUNT]   # cap at FOLLOWUP_COUNT

#     except Exception as e:
#         print(f"   ⚠️  Follow-up generation error (non-critical): {e}")
#         return []


# # ==================================================================
# # =================== WEB SEARCH FALLBACK =========================
# # ==================================================================

# def _duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
#     """DuckDuckGo web search. Returns [] if unavailable or on error."""
#     if not _DDG_AVAILABLE:
#         return []
#     try:
#         results = []
#         with DDGS() as ddgs:
#             for r in ddgs.text(
#                 f"{query} medical oncology",
#                 max_results = max_results,
#             ):
#                 results.append({
#                     "title":   r.get("title", ""),
#                     "url":     r.get("href", ""),
#                     "snippet": r.get("body", ""),
#                 })
#         return results
#     except Exception as e:
#         print(f"   ⚠️  DuckDuckGo search error: {e}")
#         return []


# def _web_search_fallback(
#     rag_answer:     str,
#     query:          str,
#     patient_report: str,
#     chat_history:   list[dict],  # [T3-1] history passed through to web fallback too
# ) -> tuple[str, list, list]:
#     """
#     Falls back to DuckDuckGo + Groq when RAG has no answer.
#     [T3-1] chat_history included for context continuity.
#     Returns (answer, sources, followups) — 3-tuple like generate_answer.
#     """
#     client      = Groq(api_key=os.getenv("GROQ_API_KEY"))
#     web_results = _duckduckgo_search(query)
#     web_sources = [{"label": r["url"], "url": r["url"]}
#                    for r in web_results if r.get("url")]

#     if web_results:
#         web_context = "\n\n".join([
#             f"[W{i+1}] {r['title']}\nURL: {r['url']}\n{r['snippet']}"
#             for i, r in enumerate(web_results)
#         ])
#         web_prompt = f"""You are a medical AI assistant.
# The user asked a medical question not covered by local clinical literature.
# Use the web search results below to provide an accurate answer.

# PATIENT REPORT:
# {patient_report if patient_report else "No patient report provided."}

# WEB SEARCH RESULTS:
# {web_context}

# QUESTION: {query}

# INSTRUCTIONS:
# - Answer using the web search results above.
# - Cite results using [W1], [W2] etc.
# - Explain clearly — avoid heavy jargon.
# - End with a disclaimer advising consultation with a qualified doctor.
# """
#     else:
#         web_prompt = f"""You are a medical AI assistant.
# Answer this medical question using your training knowledge.

# PATIENT REPORT:
# {patient_report if patient_report else "No patient report provided."}

# QUESTION: {query}

# INSTRUCTIONS:
# - Provide a clear, accurate answer.
# - End with a disclaimer advising consultation with a qualified doctor.
# """
#         web_sources = [
#             {"label": "https://www.cancer.gov",                "url": "https://www.cancer.gov"},
#             {"label": "https://www.ncbi.nlm.nih.gov/pubmed/", "url": "https://www.ncbi.nlm.nih.gov/pubmed/"},
#         ]

#     web_answer = ""
#     try:
#         # [T3-1] Include history in web fallback too so context is maintained
#         groq_messages = _format_history_for_groq(chat_history)
#         groq_messages.append({"role": "user", "content": web_prompt})

#         resp       = client.chat.completions.create(
#             model       = GROQ_MODEL,
#             messages    = groq_messages,
#             temperature = GROQ_TEMP,
#         )
#         web_answer = resp.choices[0].message.content or ""
#     except Exception as e:
#         web_answer = f"Could not generate web answer: {e}"

#     divider  = "\n\n---\n\n🌐 **Web Search Result:**\n\n"
#     combined = rag_answer.strip() + divider + web_answer.strip()
#     return combined, web_sources, []   # no follow-ups for web fallback


# # ==================================================================
# # ================== MAIN: generate_answer ========================
# # ==================================================================

# def generate_answer(
#     query:          str,
#     patient_report: str       = "",
#     chat_history:   list[dict] = None,    # [T3-1] NEW — conversation memory
#     cancer_filter:  str       = "",       # [T3-3] NEW — cancer type filter
# ) -> tuple[str, list, list]:
#     """
#     Full v4 pipeline:
#       query → memory-aware retrieval → Hybrid+MMR → Groq LLM
#       → answer + sources + follow-up questions

#     RETURN SIGNATURE: (answer_str, sources_list, followups_list)
#     THREE values — added followups_list vs v3's two-tuple.

#     [T3-1] chat_history: list of {"role": "user"/"assistant", "content": "..."}
#       dicts from st.session_state.messages. Used both to build a
#       richer retrieval query and to fill the Groq messages array.

#     [T3-3] cancer_filter: e.g. "breast", "lung". Empty string = no filter.
#       Passed to Qdrant dense retriever and BM25 post-filter.
#     """
#     if chat_history is None:
#         chat_history = []

#     try:
#         print(f"\n🔍 [v4] Query: {query[:70]}...")

#         # [T3-1] Build memory-aware retrieval query
#         # Combines last user turn + current query for better chunk retrieval
#         retrieval_query = _build_retrieval_query(query, chat_history)
#         if retrieval_query != query:
#             print(f"   🧠 Memory query: {retrieval_query[:80]}...")

#         # ── Hybrid + MMR — [T3-3] cancer_filter applied here ──────────
#         retriever = get_hybrid_mmr_retriever(cancer_filter=cancer_filter)
#         retrieved = retriever.invoke(retrieval_query)

#         if not retrieved:
#             empty_rag = (
#                 "According to the provided clinical context, "
#                 "no relevant information was found for this query."
#             )
#             return _web_search_fallback(empty_rag, query, patient_report, chat_history)

#         # ── Build context — image-tag chunks included as-is ────────────
#         context_text = build_context(retrieved)

#         # ── Extract sources — never shows "unknown" ────────────────────
#         sources = _extract_sources(retrieved)

#         # ── LLM prompt ─────────────────────────────────────────────────
#         # The system message sets the persona and key instructions.
#         # The user messages array includes formatted history [T3-1]
#         # followed by the current query with context injected.
#         system_message = (
#             "You are an empathetic medical AI assistant helping cancer patients "
#             "and clinicians understand medical information. "
#             "Answer using ONLY the clinical context provided. "
#             "Explain clearly — avoid heavy jargon where possible. "
#             "Cite source numbers [1], [2] etc. when referencing specific facts. "
#             "If the clinical context contains a 'Visual Assets Database' section "
#             "with image references relevant to the question, you MUST include them "
#             "using this EXACT format: [IMAGE: filename.png]. "
#             "Only reference images explicitly listed in the context. "
#             "Never invent or guess image filenames. "
#             "If the answer is not in the context, clearly state you do not have "
#             "enough information. "
#             "End with a disclaimer advising consultation with a qualified doctor."
#         )

#         # The current turn's user message includes the full context
#         current_user_message = (
#             f"PATIENT REPORT:\n"
#             f"{patient_report if patient_report else 'No patient report provided.'}\n\n"
#             f"CLINICAL CONTEXT (from peer-reviewed medical literature):\n"
#             f"{context_text}\n\n"
#             f"QUESTION:\n{query}"
#         )

#         # [T3-1] Build full Groq messages array:
#         #   [system] + [history turns] + [current user message]
#         groq_messages: list[dict] = [{"role": "system", "content": system_message}]
#         groq_messages.extend(_format_history_for_groq(chat_history))
#         groq_messages.append({"role": "user", "content": current_user_message})

#         # ── Groq LLM call ──────────────────────────────────────────────
#         client   = Groq(api_key=os.getenv("GROQ_API_KEY"))
#         response = client.chat.completions.create(
#             model       = GROQ_MODEL,
#             temperature = GROQ_TEMP,
#             messages    = groq_messages,
#         )
#         answer = response.choices[0].message.content or ""

#         # ── Web fallback if RAG was insufficient ───────────────────────
#         if _rag_has_no_answer(answer):
#             print("   ⚠️  RAG insufficient → web search fallback...")
#             return _web_search_fallback(answer, query, patient_report, chat_history)

#         # [T3-2] Generate follow-up questions after the main answer
#         cancer_hint = cancer_filter if cancer_filter else ""
#         followups   = generate_followups(answer, context_text, cancer_hint)

#         return answer, sources, followups

#     except Exception as e:
#         return f"Error: {str(e)}", [], []


# # ==================================================================
# # [T3-4] STREAMING: generate_answer_stream
# # ==================================================================

# def generate_answer_stream(
#     query:          str,
#     patient_report: str        = "",
#     chat_history:   list[dict] = None,   # [T3-1]
#     cancer_filter:  str        = "",     # [T3-3]
# ) -> Generator[str, None, None]:
#     """
#     [T3-4] STREAMING version of generate_answer.

#     Yields text tokens from Groq stream=True so the app can call
#     st.write_stream() and show tokens as they arrive instead of
#     waiting for the full response.

#     IMPORTANT — how the app uses this:
#       1. Call generate_answer_stream() to get a generator.
#       2. Pass it to st.write_stream() — this renders tokens live.
#       3. After streaming, the full answer is in st.session_state["stream_buffer"].
#       4. Call render_message_with_images(st.session_state["stream_buffer"])
#          to resolve any [IMAGE: ...] tags into actual images.
#       5. Sources are in st.session_state["stream_sources"].
#       6. Follow-ups are in st.session_state["stream_followups"].

#     Why session_state for sources/followups?
#       Generators can only yield one type. We need to return both
#       the stream (many tokens) and metadata (sources, followups).
#       Writing to session_state is the clean Streamlit-idiomatic approach.

#     Note: [IMAGE: ...] tags arrive mid-stream split across tokens.
#     Do NOT try to intercept them during streaming. Let st.write_stream()
#     show the raw tag as text temporarily — the post-render pass in the
#     app will replace it with the actual image.
#     """
#     import streamlit as st   # imported here to keep retrieval file importable without streamlit

#     if chat_history is None:
#         chat_history = []

#     # Initialise session state buffers the app will read after streaming
#     st.session_state["stream_buffer"]   = ""
#     st.session_state["stream_sources"]  = []
#     st.session_state["stream_followups"] = []

#     try:
#         print(f"\n🔍 [v4-stream] Query: {query[:70]}...")

#         # [T3-1] Memory-aware retrieval query (same as non-streaming path)
#         retrieval_query = _build_retrieval_query(query, chat_history)

#         # ── Hybrid + MMR ───────────────────────────────────────────────
#         retriever = get_hybrid_mmr_retriever(cancer_filter=cancer_filter)
#         retrieved = retriever.invoke(retrieval_query)

#         if not retrieved:
#             # No results — yield a short message, store empty sources
#             msg = "No relevant information found in the clinical literature for this query."
#             st.session_state["stream_buffer"]  = msg
#             st.session_state["stream_sources"] = []
#             yield msg
#             return

#         context_text = build_context(retrieved)
#         sources      = _extract_sources(retrieved)

#         # Store sources now — app can render them after streaming finishes
#         st.session_state["stream_sources"] = sources

#         # ── Build Groq messages (same as non-streaming) ────────────────
#         system_message = (
#             "You are an empathetic medical AI assistant helping cancer patients "
#             "and clinicians understand medical information. "
#             "Answer using ONLY the clinical context provided. "
#             "Explain clearly — avoid heavy jargon where possible. "
#             "Cite source numbers [1], [2] etc. when referencing specific facts. "
#             "If the clinical context contains a 'Visual Assets Database' section "
#             "with image references relevant to the question, include them as: "
#             "[IMAGE: filename.png]. Only use filenames explicitly listed. "
#             "If the answer is not in the context, clearly state you do not have "
#             "enough information. "
#             "End with a disclaimer advising consultation with a qualified doctor."
#         )

#         current_user_message = (
#             f"PATIENT REPORT:\n"
#             f"{patient_report if patient_report else 'No patient report provided.'}\n\n"
#             f"CLINICAL CONTEXT (from peer-reviewed medical literature):\n"
#             f"{context_text}\n\n"
#             f"QUESTION:\n{query}"
#         )

#         groq_messages: list[dict] = [{"role": "system", "content": system_message}]
#         groq_messages.extend(_format_history_for_groq(chat_history))
#         groq_messages.append({"role": "user", "content": current_user_message})

#         # ── [T3-4] Groq streaming call ─────────────────────────────────
#         client = Groq(api_key=os.getenv("GROQ_API_KEY"))
#         stream = client.chat.completions.create(
#             model       = GROQ_MODEL,
#             temperature = GROQ_TEMP,
#             messages    = groq_messages,
#             stream      = True,   # ← KEY: stream=True
#         )

#         full_answer = ""
#         for chunk in stream:
#             # Each chunk may have a delta with content
#             token = chunk.choices[0].delta.content or ""
#             if token:
#                 full_answer += token
#                 yield token   # ← st.write_stream() consumes this

#         # Store full assembled answer for post-render image pass
#         st.session_state["stream_buffer"] = full_answer

#         # [T3-2] Generate follow-ups AFTER streaming completes
#         # (can't do this during streaming — we need the full answer)
#         cancer_hint = cancer_filter if cancer_filter else ""
#         followups   = generate_followups(full_answer, context_text, cancer_hint)
#         st.session_state["stream_followups"] = followups

#     except Exception as e:
#         err = f"Stream error: {str(e)}"
#         st.session_state["stream_buffer"] = err
#         yield err


# # ==================================================================
# # ============================ DEMO ================================
# # ==================================================================

# if __name__ == "__main__":
#     print("=" * 62)
#     print("  cancer_retrieval_v4_ux.py")
#     print("  Hybrid + MMR + Image-Tag + Tier-3 UX")
#     print("=" * 62)

#     # Test 1: standard call (no history, no filter)
#     tests = [
#         ("What topical drug delivery systems are used in breast cancer?", "", ""),
#         ("What is the 5-year survival rate for osteosarcoma?",             "", "osteosarcoma"),
#         ("What is Stage V melanoma survival rate?",                        "", "melanoma"),
#     ]

#     for q, _, cancer_filter in tests:
#         print(f"\n{'─'*62}\n❓ {q} [filter={cancer_filter or 'none'}]")
#         answer, sources, followups = generate_answer(
#             query          = q,
#             cancer_filter  = cancer_filter,
#         )
#         print(f"📝 {answer[:300]}...")
#         print(f"🖼️  Image tags : {'YES ✅' if '[IMAGE:' in answer else 'NO ❌'}")
#         print(f"📚 Sources    : {[s['label'] for s in sources]}")
#         print(f"💬 Follow-ups : {followups}")

#     # Test 2: conversation memory
#     print(f"\n{'─'*62}")
#     print("🧠 Testing conversation memory...")
#     history = [
#         {"role": "user",      "content": "Tell me about breast cancer treatment options."},
#         {"role": "assistant", "content": "Breast cancer treatment includes surgery, chemotherapy..."},
#     ]
#     answer, sources, followups = generate_answer(
#         query        = "what about for HER2 positive patients specifically?",
#         chat_history = history,
#     )
#     print(f"📝 {answer[:300]}...")
#     print(f"💬 Follow-ups: {followups}")