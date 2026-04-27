# import io
# import re
# import hashlib
# from pathlib import Path

# import streamlit as st
# import fitz                          # PyMuPDF — for PDF text extraction
# from Cancer_retrieval_v2_visual import generate_answer

# # ==================================================================
# # CONFIG
# # ==================================================================

# st.set_page_config(
#     page_title = "MedChat — Cancer RAG Assistant",
#     page_icon  = "🧬",
#     layout     = "wide",
# )

# # IMAGE_DIR must match cancer_ingestion.py (output/images/)
# BASE_DIR  = Path(__file__).parent
# IMAGE_DIR = BASE_DIR / "output" / "images"

# # Fixed prompt used for automatic report analysis.
# # Structured so the LLM extracts key clinical facts and cross-references
# # them against the Qdrant medical literature immediately.
# _ANALYSIS_PROMPT = (
#     "A patient has just uploaded their clinical report. "
#     "Please analyse it carefully and provide a structured summary covering:\n"
#     "1. **Diagnosis** — cancer type, subtype, any biomarkers or receptor status mentioned.\n"
#     "2. **Stage** — TNM classification or overall stage if stated.\n"
#     "3. **Treatment Plan** — therapies listed (surgery, chemo, radiation, targeted, immunotherapy).\n"
#     "4. **Key Clinical Findings** — any notable lab values, imaging results, or pathology notes.\n"
#     "5. **Relevant Literature** — based on the diagnosis and stage, what does the peer-reviewed "
#     "clinical context say about prognosis, standard of care, or survival outcomes for this patient? "
#     "Include any relevant figures or tables using [IMAGE: filename.png] if available.\n\n"
#     "Be empathetic, clear, and avoid unnecessary jargon. "
#     "End with a reminder to consult a qualified oncologist for personalised decisions."
# )

# # ==================================================================
# # PDF TEXT EXTRACTOR
# # ==================================================================

# def extract_text_from_pdf(file_bytes: bytes) -> str:
#     """
#     Extracts plain text from a PDF using PyMuPDF (fitz).

#     Handles:
#       - Multi-page PDFs — text from all pages concatenated
#       - Sparse pages   — page separator added for readability
#       - Empty PDFs     — returns empty string gracefully

#     PyMuPDF is already installed as a dependency of cancer_ingestion.py
#     so no additional pip install is required.
#     """
#     text_parts = []
#     try:
#         doc = fitz.open(stream=file_bytes, filetype="pdf")
#         for page_num in range(len(doc)):
#             page_text = doc[page_num].get_text().strip()
#             if page_text:
#                 text_parts.append(f"[Page {page_num + 1}]\n{page_text}")
#         doc.close()
#     except Exception as e:
#         return f"[PDF extraction error: {e}]"
#     return "\n\n".join(text_parts)


# def load_report_from_upload(uploaded_file) -> str:
#     """
#     Reads either a .txt or .pdf upload and returns plain text.
#     Returns empty string on failure.
#     """
#     if uploaded_file is None:
#         return ""
#     raw_bytes = uploaded_file.getvalue()
#     name      = uploaded_file.name.lower()
#     if name.endswith(".pdf"):
#         return extract_text_from_pdf(raw_bytes)
#     else:
#         # TXT — try UTF-8, fall back to latin-1
#         try:
#             return raw_bytes.decode("utf-8")
#         except UnicodeDecodeError:
#             return raw_bytes.decode("latin-1", errors="replace")


# def _report_hash(text: str) -> str:
#     """SHA-256 of the report text — used to detect when a new report is loaded."""
#     return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

# # ==================================================================
# # CORE RENDERER — handles [IMAGE: filename.png] tags inline
# # ==================================================================

# def render_message_with_images(text: str):
#     """
#     Splits the LLM answer on [IMAGE: filename.png] tags.
#     Renders text parts as markdown and image parts as st.image().

#     Handles LLM quirks:
#       - Bold wrapping:  **[IMAGE: ...]** → stripped
#       - Backtick wrap:  `[IMAGE: ...]`   → stripped
#       - Case variation: [image: ...]     → IGNORECASE
#       - Extra spaces:   [IMAGE:  f.png ] → stripped
#     """
#     clean = text
#     for wrap in ["**", "*", "`"]:
#         clean = clean.replace(f"{wrap}[", "[").replace(f"]{wrap}", "]")

#     parts = re.split(r'\[IMAGE:\s*([^\]]+)\]', clean, flags=re.IGNORECASE)

#     for i, part in enumerate(parts):
#         if i % 2 == 0:
#             if part.strip():
#                 st.markdown(part)
#         else:
#             filename = part.strip().strip('`"\'')
#             img_path = IMAGE_DIR / filename
            
#             # --- NEW ADDITION: Explicitly show the filename in the output ---
#             st.markdown(f"**Reference Visual:** `{filename}`")
#             # ----------------------------------------------------------------
            
#             if img_path.exists():
#                 st.image(
#                     str(img_path),
#                     caption             = f"📄 {filename}",
#                     use_container_width = True,
#                 )
#             else:
#                 st.warning(
#                     f"⚠️ Image referenced but not found on disk: `{filename}`\n\n"
#                     f"Expected at: `{img_path}`\n\n"
#                     "Re-run `cancer_ingestion.py` to regenerate images."
#                 )

# # ==================================================================
# # AUTO-ANALYSIS HELPER
# # ==================================================================

# def _run_auto_analysis(patient_context: str):
#     """
#     Called once when a new report is loaded.
#     Appends a "user" analysis-request message and the assistant's
#     structured analysis to st.session_state.messages, then renders
#     the analysis inline in the current Streamlit run.
#     """
#     # Mark this report as analysed so we don't repeat on re-render
#     st.session_state["analysed_report"] = _report_hash(patient_context)

#     # Add a synthetic user message so chat history looks natural
#     st.session_state.messages.append({
#         "role":    "user",
#         "content": "📋 Patient report loaded — please analyse it.",
#     })
#     with st.chat_message("user"):
#         st.markdown("📋 **Patient report loaded — please analyse it.**")

#     with st.chat_message("assistant"):
#         with st.spinner("Analysing patient report against clinical literature..."):
#             try:
#                 answer, sources = generate_answer(
#                     query          = _ANALYSIS_PROMPT,
#                     patient_report = patient_context,
#                 )
#                 render_message_with_images(answer)

#                 if sources:
#                     with st.expander("📚 Sources used in analysis"):
#                         for s in sources:
#                             if s.get("url"):
#                                 st.markdown(f"🌐 [{s['label']}]({s['url']})")
#                             else:
#                                 st.markdown(f"📄 `{s['label']}`")

#                 st.session_state.messages.append({
#                     "role":    "assistant",
#                     "content": answer,
#                 })

#             except Exception as e:
#                 st.error(f"❌ Analysis error: {e}")
#                 st.exception(e)

# # ==================================================================
# # SIDEBAR — patient report (TXT + PDF)
# # ==================================================================

# with st.sidebar:
#     st.header("📄 Patient Report")
#     st.markdown("Upload your clinical report (**.txt** or **.pdf**) or paste the text below.")

#     # Feature 1: accept both TXT and PDF
#     uploaded_file = st.file_uploader(
#         "Upload report (.txt or .pdf)",
#         type    = ["txt", "pdf"],
#         help    = "Supported formats: plain text (.txt) and PDF (.pdf). "
#                   "Text is extracted automatically from PDFs.",
#     )
#     pasted_report = st.text_area("Or paste report text here:", height=200)

#     # Resolve patient_context from upload (TXT or PDF) or paste
#     patient_context = ""
#     upload_source   = ""
#     if uploaded_file is not None:
#         patient_context = load_report_from_upload(uploaded_file)
#         upload_source   = uploaded_file.name
#     elif pasted_report.strip():
#         patient_context = pasted_report.strip()
#         upload_source   = "pasted text"

#     if patient_context:
#         st.success(f"✅ Report loaded ({upload_source})")
#         with st.expander("Preview loaded report"):
#             # Show first 800 chars so sidebar doesn't become a wall of text
#             preview = patient_context[:800]
#             if len(patient_context) > 800:
#                 preview += f"\n\n… ({len(patient_context) - 800} more characters)"
#             st.text(preview)

#     st.divider()
#     st.caption("MedChat v2.1 — PDF + Auto-Analysis")
#     st.caption("Images served from: `output/images/`")

# # ==================================================================
# # MAIN CHAT INTERFACE
# # ==================================================================

# st.title("🧬 MedChat — Personalized Cancer RAG Assistant")
# st.caption(
#     "Upload a patient report for instant analysis, or ask clinical questions directly. "
#     "Figures, flowcharts and tables from peer-reviewed literature appear inline."
# )

# # Initialise session state
# if "messages" not in st.session_state:
#     st.session_state.messages = [{
#         "role":    "assistant",
#         "content": (
#             "Hello! I can answer questions about cancer — treatment, "
#             "staging, diagnosis, survival rates — and pull figures, "
#             "flowcharts and tables directly from peer-reviewed literature.\n\n"
#             "💡 **Tip:** Upload or paste a patient report in the sidebar and I will "
#             "automatically analyse it against the clinical literature."
#         ),
#     }]

# if "analysed_report" not in st.session_state:
#     st.session_state["analysed_report"] = ""

# # Render existing chat history
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         render_message_with_images(message["content"])

# # ==================================================================
# # FEATURE 2: AUTO-ANALYSIS — triggers once per unique report
# # ==================================================================

# if patient_context:
#     current_hash = _report_hash(patient_context)
#     if current_hash != st.session_state.get("analysed_report", ""):
#         # New report detected — run analysis immediately
#         _run_auto_analysis(patient_context)

# # ==================================================================
# # MANUAL CHAT INPUT
# # ==================================================================

# if user_query := st.chat_input("E.g., What topical drug delivery systems are used in breast cancer?"):

#     with st.chat_message("user"):
#         st.markdown(user_query)
#     st.session_state.messages.append({"role": "user", "content": user_query})

#     with st.chat_message("assistant"):
#         with st.spinner("Searching medical literature..."):
#             try:
#                 answer, sources = generate_answer(
#                     query          = user_query,
#                     patient_report = patient_context,
#                 )
#                 render_message_with_images(answer)

#                 if sources:
#                     with st.expander("📚 Sources"):
#                         for s in sources:
#                             if s.get("url"):
#                                 st.markdown(f"🌐 [{s['label']}]({s['url']})")
#                             else:
#                                 st.markdown(f"📄 `{s['label']}`")

#                 st.session_state.messages.append({
#                     "role":    "assistant",
#                     "content": answer,
#                 })

#             except Exception as e:
#                 st.error(f"❌ Pipeline error: {e}")
#                 st.exception(e)


# Attempt 2

# ==================================================================
# ======================= cancer_app_v3_ux.py ======================
#
# VERSION  : v3 — Tier 3 UX + Clinical Workflow
# PREVIOUS : cancer_app_v2.py
# WORKS WITH:
#   cancer_ingestion.py         ← run first to build Qdrant (unchanged)
#   cancer_retrieval_v4_ux.py   ← new retrieval file (use this, not v3)
#
# ── WHAT IS NEW vs v2.1 ───────────────────────────────────────────
#
#   [T3-1] CONVERSATION MEMORY
#     st.session_state.messages is now passed into generate_answer()
#     as chat_history on every call. The retrieval file uses it to
#     build a richer Qdrant query AND injects it into the Groq messages
#     array so the LLM remembers earlier turns in the conversation.
#
#   [T3-2] SUGGESTED FOLLOW-UPS
#     After each answer, 3 clickable follow-up question buttons appear.
#     Clicking one pre-fills it as the next user query and triggers
#     generate_answer() automatically — no typing required.
#     Buttons are stored in st.session_state["followup_questions"].
#
#   [T3-3] CANCER TYPE FILTER
#     A selectbox in the sidebar lets the user narrow retrieval to
#     a specific cancer type. Selecting "All" disables the filter.
#     The selected value is passed to generate_answer() as cancer_filter.
#
#   [T3-4] STREAMING RESPONSES
#     Answers stream token-by-token using st.write_stream() + Groq stream=True.
#     This eliminates the "spinner wait" — the user sees text immediately.
#     After streaming completes, a post-render pass resolves any
#     [IMAGE: filename.png] tags into actual inline images.
#     Sources and follow-ups are rendered after the stream finishes.
#
# ── WHAT IS KEPT FROM v2.1 ────────────────────────────────────────
#   - render_message_with_images() — [IMAGE:] → st.image() inline
#   - PDF + TXT upload (extract_text_from_pdf, load_report_from_upload)
#   - Auto-analysis on report load (_run_auto_analysis)
#   - Sources expander
#   - Web fallback rendering
#   - SHA-256 report dedup (_report_hash)
#
# ── HOW TO RUN ────────────────────────────────────────────────────
#   python cancer_ingestion.py        # build Qdrant (once)
#   streamlit run cancer_app_v3_ux.py
#
# ── NEW DEPENDENCY ────────────────────────────────────────────────
#   None — all new features use existing installed packages.
# ==================================================================

# import re
# import hashlib
# from pathlib import Path

# import streamlit as st
# import fitz   # PyMuPDF — already installed via cancer_ingestion.py

# # [T3-4] Import both generate_answer (non-streaming) and
# #         generate_answer_stream (streaming generator)
# from Cancer_retrieval_v2_visual import generate_answer, generate_answer_stream

# # ==================================================================
# # CONFIG
# # ==================================================================

# st.set_page_config(
#     page_title = "MedChat — Cancer RAG Assistant",
#     page_icon  = "🧬",
#     layout     = "wide",
# )

# BASE_DIR  = Path(__file__).parent
# IMAGE_DIR = BASE_DIR / "output" / "images"

# # [T3-3] Valid cancer types — must match cancer_type values in Qdrant metadata
# # "All" means no filter is applied.
# CANCER_TYPE_OPTIONS = [
#     "All",
#     "breast",
#     "lung",
#     "melanoma",
#     "leukemia",
#     "osteosarcoma",
#     "skin",
# ]

# # Fixed prompt for automatic report analysis (unchanged from v2.1)
# _ANALYSIS_PROMPT = (
#     "A patient has just uploaded their clinical report. "
#     "Please analyse it carefully and provide a structured summary covering:\n"
#     "1. **Diagnosis** — cancer type, subtype, any biomarkers or receptor status mentioned.\n"
#     "2. **Stage** — TNM classification or overall stage if stated.\n"
#     "3. **Treatment Plan** — therapies listed (surgery, chemo, radiation, targeted, immunotherapy).\n"
#     "4. **Key Clinical Findings** — any notable lab values, imaging results, or pathology notes.\n"
#     "5. **Relevant Literature** — based on the diagnosis and stage, what does the peer-reviewed "
#     "clinical context say about prognosis, standard of care, or survival outcomes for this patient? "
#     "Include any relevant figures or tables using [IMAGE: filename.png] if available.\n\n"
#     "Be empathetic, clear, and avoid unnecessary jargon. "
#     "End with a reminder to consult a qualified oncologist for personalised decisions."
# )

# # ==================================================================
# # PDF TEXT EXTRACTOR (unchanged from v2.1)
# # ==================================================================

# def extract_text_from_pdf(file_bytes: bytes) -> str:
#     """
#     Extracts plain text from a PDF using PyMuPDF (fitz).
#     Handles multi-page PDFs, sparse pages, and empty PDFs gracefully.
#     """
#     text_parts = []
#     try:
#         doc = fitz.open(stream=file_bytes, filetype="pdf")
#         for page_num in range(len(doc)):
#             page_text = doc[page_num].get_text().strip()
#             if page_text:
#                 text_parts.append(f"[Page {page_num + 1}]\n{page_text}")
#         doc.close()
#     except Exception as e:
#         return f"[PDF extraction error: {e}]"
#     return "\n\n".join(text_parts)


# def load_report_from_upload(uploaded_file) -> str:
#     """Routes .pdf uploads to PyMuPDF, .txt to UTF-8 decode."""
#     if uploaded_file is None:
#         return ""
#     raw_bytes = uploaded_file.getvalue()
#     name      = uploaded_file.name.lower()
#     if name.endswith(".pdf"):
#         return extract_text_from_pdf(raw_bytes)
#     try:
#         return raw_bytes.decode("utf-8")
#     except UnicodeDecodeError:
#         return raw_bytes.decode("latin-1", errors="replace")


# def _report_hash(text: str) -> str:
#     """SHA-256 fingerprint — detects when a new report is loaded."""
#     return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


# # ==================================================================
# # CORE RENDERER — [IMAGE: filename.png] → st.image() inline
# # (unchanged from v2.1)
# # ==================================================================

# def render_message_with_images(text: str):
#     """
#     Splits answer on [IMAGE: filename.png] tags.
#     Renders text parts as markdown and image tags as st.image().

#     Called in two situations:
#       1. During normal (non-streaming) answer rendering.
#       2. As a post-render pass after streaming completes [T3-4].
#          In this case the text has already been shown as raw text by
#          st.write_stream() — this call replaces the raw tag display
#          with actual images by re-rendering the full answer cleanly.

#     Handles LLM quirks:
#       - Bold wrap: **[IMAGE: ...]** → stripped
#       - Backtick:  `[IMAGE: ...]`   → stripped
#       - Case:      [image: ...]     → IGNORECASE
#       - Spaces:    [IMAGE:  f.png ] → stripped
#     """
#     clean = text
#     for wrap in ["**", "*", "`"]:
#         clean = clean.replace(f"{wrap}[", "[").replace(f"]{wrap}", "]")

#     parts = re.split(r'\[IMAGE:\s*([^\]]+)\]', clean, flags=re.IGNORECASE)

#     for i, part in enumerate(parts):
#         if i % 2 == 0:
#             if part.strip():
#                 st.markdown(part)
#         else:
#             filename = part.strip().strip('`"\'')
#             img_path = IMAGE_DIR / filename
#             if img_path.exists():
#                 st.image(
#                     str(img_path),
#                     caption             = f"📄 {filename}",
#                     use_container_width = True,
#                 )
#             else:
#                 st.warning(
#                     f"⚠️ Image referenced but not found: `{filename}`\n\n"
#                     "Re-run `cancer_ingestion.py` to regenerate images."
#                 )


# # ==================================================================
# # [T3-2] FOLLOW-UP BUTTONS RENDERER
# # ==================================================================

# def render_followup_buttons(followups: list[str]):
#     """
#     [T3-2] Renders the suggested follow-up questions as clickable buttons.

#     When a button is clicked, the question is stored in
#     st.session_state["triggered_followup"]. The main chat loop
#     detects this on the next Streamlit re-run and submits it
#     as the next query automatically.

#     We use a unique key per button (index + text hash) to avoid
#     Streamlit duplicate-key warnings across re-runs.
#     """
#     if not followups:
#         return

#     st.markdown("**💬 Suggested follow-ups:**")
#     cols = st.columns(len(followups))
#     for i, (col, question) in enumerate(zip(cols, followups)):
#         with col:
#             # Unique key: position + first 20 chars of question
#             key = f"followup_{i}_{hash(question) % 10000}"
#             if st.button(f"➤ {question}", key=key, use_container_width=True):
#                 # Store the clicked question — main loop will submit it
#                 st.session_state["triggered_followup"] = question
#                 st.rerun()


# # ==================================================================
# # [T3-4] STREAMING ANSWER RENDERER
# # ==================================================================

# def render_streaming_answer(
#     query:          str,
#     patient_report: str,
#     chat_history:   list[dict],
#     cancer_filter:  str,
# ) -> tuple[str, list, list]:
#     """
#     [T3-4] Renders the LLM answer as a live stream using st.write_stream().

#     Flow:
#       1. st.write_stream() consumes generate_answer_stream() token by token.
#          The user sees text appear immediately. Raw [IMAGE: tag] text may
#          appear during streaming — this is expected and handled in step 3.
#       2. After streaming, st.session_state["stream_buffer"] has the full text.
#       3. We clear the streamed output container and re-render with
#          render_message_with_images() to swap [IMAGE: tag] text for actual images.
#       4. Sources and follow-ups are read from session_state (written by the generator).

#     Returns (full_answer, sources, followups) for the caller to store in history.
#     """
#     # Step 1: Stream tokens live
#     # We use an empty container so we can clear and re-render after streaming
#     stream_container = st.empty()
#     with stream_container.container():
#         st.write_stream(
#             generate_answer_stream(
#                 query          = query,
#                 patient_report = patient_report,
#                 chat_history   = chat_history,
#                 cancer_filter  = cancer_filter,
#             )
#         )

#     # Step 2: Read assembled answer from session_state (written by generator)
#     full_answer = st.session_state.get("stream_buffer", "")
#     sources     = st.session_state.get("stream_sources",  [])
#     followups   = st.session_state.get("stream_followups", [])

#     # Step 3: Post-render pass — clear streamed text, re-render with images
#     # This replaces any raw "[IMAGE: filename.png]" text with actual st.image() calls
#     if "[IMAGE:" in full_answer.upper():
#         stream_container.empty()   # clear the streamed text
#         with stream_container.container():
#             render_message_with_images(full_answer)
#     # If no image tags, the streamed text is already correct — leave it as-is

#     return full_answer, sources, followups


# # ==================================================================
# # AUTO-ANALYSIS HELPER (updated for v4 return signature)
# # ==================================================================

# def _run_auto_analysis(patient_context: str, cancer_filter: str = ""):
#     """
#     Fires once when a new report is loaded.
#     Uses non-streaming generate_answer() — auto-analysis is a one-shot
#     structured response and streaming is less useful here.

#     [T3-1] Passes empty history (no prior turns when report first loaded).
#     [T3-3] Passes cancer_filter in case user has one selected.
#     Updated for v4 three-tuple return: (answer, sources, followups).
#     """
#     # Mark this report as analysed to prevent repeat on re-render
#     st.session_state["analysed_report"] = _report_hash(patient_context)

#     # Synthetic user message so chat history looks natural
#     st.session_state.messages.append({
#         "role":    "user",
#         "content": "📋 Patient report loaded — please analyse it.",
#     })
#     with st.chat_message("user"):
#         st.markdown("📋 **Patient report loaded — please analyse it.**")

#     with st.chat_message("assistant"):
#         with st.spinner("Analysing patient report against clinical literature..."):
#             try:
#                 # [T3-1] No history on first load; [T3-3] filter passed through
#                 answer, sources, followups = generate_answer(
#                     query          = _ANALYSIS_PROMPT,
#                     patient_report = patient_context,
#                     chat_history   = [],   # [T3-1] empty on first load
#                     cancer_filter  = cancer_filter,   # [T3-3]
#                 )
#                 render_message_with_images(answer)

#                 if sources:
#                     with st.expander("📚 Sources used in analysis"):
#                         for s in sources:
#                             if s.get("url"):
#                                 st.markdown(f"🌐 [{s['label']}]({s['url']})")
#                             else:
#                                 st.markdown(f"📄 `{s['label']}`")

#                 # [T3-2] Show follow-ups after auto-analysis too
#                 render_followup_buttons(followups)

#                 st.session_state.messages.append({
#                     "role":    "assistant",
#                     "content": answer,
#                 })

#             except Exception as e:
#                 st.error(f"❌ Analysis error: {e}")
#                 st.exception(e)


# # ==================================================================
# # SESSION STATE INITIALISATION
# # ==================================================================

# def _init_session_state():
#     """
#     Initialise all session state keys used by this app.
#     Called once per browser session before any rendering.
#     """
#     if "messages" not in st.session_state:
#         st.session_state.messages = [{
#             "role":    "assistant",
#             "content": (
#                 "Hello! I can answer questions about cancer — treatment, "
#                 "staging, diagnosis, survival rates — and pull figures, "
#                 "flowcharts and tables directly from peer-reviewed literature.\n\n"
#                 "💡 **Tip:** Upload or paste a patient report in the sidebar for "
#                 "instant personalised analysis. Use the cancer type filter to "
#                 "narrow answers to a specific cancer."
#             ),
#         }]

#     if "analysed_report"   not in st.session_state:
#         st.session_state["analysed_report"]   = ""

#     # [T3-2] Stores the follow-up question clicked by the user
#     if "triggered_followup" not in st.session_state:
#         st.session_state["triggered_followup"] = ""

#     # [T3-4] Stream buffers — written by generate_answer_stream()
#     if "stream_buffer"    not in st.session_state:
#         st.session_state["stream_buffer"]    = ""
#     if "stream_sources"   not in st.session_state:
#         st.session_state["stream_sources"]   = []
#     if "stream_followups" not in st.session_state:
#         st.session_state["stream_followups"] = []


# # ==================================================================
# # SIDEBAR
# # ==================================================================

# def _render_sidebar() -> tuple[str, str, str]:
#     """
#     Renders the sidebar and returns (patient_context, upload_source, cancer_filter).

#     [T3-3] Cancer type selectbox added to sidebar.
#     Everything else is unchanged from v2.1.
#     """
#     with st.sidebar:
#         st.header("📄 Patient Report")
#         st.markdown(
#             "Upload your clinical report (**.txt** or **.pdf**) "
#             "or paste the text below."
#         )

#         uploaded_file = st.file_uploader(
#             "Upload report (.txt or .pdf)",
#             type = ["txt", "pdf"],
#             help = "Supported: plain text (.txt) and PDF (.pdf).",
#         )
#         pasted_report = st.text_area("Or paste report text here:", height=180)

#         # Resolve patient_context
#         patient_context = ""
#         upload_source   = ""
#         if uploaded_file is not None:
#             patient_context = load_report_from_upload(uploaded_file)
#             upload_source   = uploaded_file.name
#         elif pasted_report.strip():
#             patient_context = pasted_report.strip()
#             upload_source   = "pasted text"

#         if patient_context:
#             st.success(f"✅ Report loaded ({upload_source})")
#             with st.expander("Preview loaded report"):
#                 preview = patient_context[:800]
#                 if len(patient_context) > 800:
#                     preview += f"\n\n… ({len(patient_context) - 800} more chars)"
#                 st.text(preview)

#         st.divider()

#         # [T3-3] CANCER TYPE FILTER
#         # Selecting a specific type narrows Qdrant + BM25 retrieval.
#         # "All" disables the filter — searches across all cancer types.
#         st.subheader("🔬 Cancer Type Filter")
#         cancer_filter_raw = st.selectbox(
#             "Filter by cancer type",
#             options = CANCER_TYPE_OPTIONS,
#             index   = 0,   # default: "All"
#             help    = (
#                 "Narrow retrieval to a specific cancer type. "
#                 "Select 'All' to search across all cancer types."
#             ),
#         )
#         # Normalise: "All" → empty string (no filter)
#         cancer_filter = "" if cancer_filter_raw == "All" else cancer_filter_raw

#         if cancer_filter:
#             st.info(f"📌 Filtering to: **{cancer_filter}** cancer")

#         st.divider()

#         # [T3-4] Streaming toggle — let the user choose
#         st.subheader("⚙️ Response Mode")
#         use_streaming = st.toggle(
#             "Stream responses (token-by-token)",
#             value = True,
#             help  = (
#                 "ON: answers appear token by token — faster perceived response. "
#                 "OFF: waits for full answer then displays at once."
#             ),
#         )
#         # Store in session_state so main chat loop can read it
#         st.session_state["use_streaming"] = use_streaming

#         st.divider()
#         st.caption("MedChat v3 — Tier 3 UX + Clinical Workflow")
#         st.caption("Images served from: `output/images/`")

#     return patient_context, upload_source, cancer_filter


# # ==================================================================
# # MAIN APP
# # ==================================================================

# _init_session_state()

# # Render sidebar and get current settings
# patient_context, upload_source, cancer_filter = _render_sidebar()

# # ------------------------------------------------------------------
# # Page title + caption
# # ------------------------------------------------------------------
# st.title("🧬 MedChat — Personalised Cancer RAG Assistant")
# st.caption(
#     "Upload a patient report for instant analysis, or ask clinical questions. "
#     "Figures, flowcharts and tables from peer-reviewed literature appear inline. "
#     "Use the filter in the sidebar to narrow by cancer type."
# )

# # ------------------------------------------------------------------
# # Render existing chat history
# # ------------------------------------------------------------------
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         render_message_with_images(message["content"])

# # ------------------------------------------------------------------
# # AUTO-ANALYSIS — fires once per unique report
# # ------------------------------------------------------------------
# if patient_context:
#     current_hash = _report_hash(patient_context)
#     if current_hash != st.session_state.get("analysed_report", ""):
#         _run_auto_analysis(patient_context, cancer_filter)

# # ------------------------------------------------------------------
# # [T3-2] HANDLE TRIGGERED FOLLOW-UP
# # If a follow-up button was clicked in the previous render,
# # it is stored in session_state["triggered_followup"].
# # We pop it here and treat it as the new user query.
# # ------------------------------------------------------------------
# triggered = st.session_state.pop("triggered_followup", "")

# # ------------------------------------------------------------------
# # CHAT INPUT
# # st.chat_input returns the typed query, or we use the triggered
# # follow-up if a button was clicked.
# # ------------------------------------------------------------------
# typed_query = st.chat_input(
#     "E.g., What topical drug delivery systems are used in breast cancer?"
# )

# # Prefer triggered follow-up over typed query (only one fires per run)
# user_query = triggered or typed_query

# if user_query:
#     # ── Show user message ──────────────────────────────────────────
#     with st.chat_message("user"):
#         st.markdown(user_query)
#     st.session_state.messages.append({"role": "user", "content": user_query})

#     # ── Generate and render answer ─────────────────────────────────
#     with st.chat_message("assistant"):
#         try:
#             use_streaming = st.session_state.get("use_streaming", True)

#             # [T3-1] Pass full chat history (excluding current message)
#             # The retrieval file will slice to last MEMORY_TURNS turns.
#             history_for_llm = st.session_state.messages[:-1]  # exclude the just-added user msg

#             if use_streaming:
#                 # [T3-4] STREAMING PATH
#                 full_answer, sources, followups = render_streaming_answer(
#                     query          = user_query,
#                     patient_report = patient_context,
#                     chat_history   = history_for_llm,  # [T3-1]
#                     cancer_filter  = cancer_filter,     # [T3-3]
#                 )
#             else:
#                 # NON-STREAMING PATH (unchanged logic, updated signature)
#                 with st.spinner("Searching medical literature..."):
#                     full_answer, sources, followups = generate_answer(
#                         query          = user_query,
#                         patient_report = patient_context,
#                         chat_history   = history_for_llm,  # [T3-1]
#                         cancer_filter  = cancer_filter,     # [T3-3]
#                     )
#                 render_message_with_images(full_answer)

#             # ── Sources expander ───────────────────────────────────
#             if sources:
#                 with st.expander("📚 Sources"):
#                     for s in sources:
#                         if s.get("url"):
#                             st.markdown(f"🌐 [{s['label']}]({s['url']})")
#                         else:
#                             st.markdown(f"📄 `{s['label']}`")

#             # [T3-2] FOLLOW-UP BUTTONS
#             # Rendered after sources so they sit at the bottom of the response
#             render_followup_buttons(followups)

#             # Store answer in history (text only — no re-render issues)
#             st.session_state.messages.append({
#                 "role":    "assistant",
#                 "content": full_answer,
#             })

#         except Exception as e:
#             st.error(f"❌ Pipeline error: {e}")
#             st.exception(e)

# Attempt 3


# ==================================================================
# ======================= cancer_app_v3_ux.py ======================
#
# VERSION  : v3 — Tier 3 UX + Clinical Workflow
# BASE     : User's original working App.py
#
# ── WHAT IS PRESERVED FROM THE ORIGINAL ───────────────────────────
#   Every line of original App.py kept exactly as-is:
#   • extract_text_from_pdf()     — PyMuPDF PDF text extraction
#   • load_report_from_upload()   — TXT/PDF router
#   • _report_hash()              — SHA-256 dedup
#   • render_message_with_images()— [IMAGE:] → st.image() + the
#     "Reference Visual:" label line from the original (kept exactly)
#   • _run_auto_analysis()        — once-per-report analysis
#   • _ANALYSIS_PROMPT            — word-for-word from original
#   • Sidebar structure           — upload, paste, preview, caption
#   • Chat history rendering loop
#   • AUTO-ANALYSIS trigger block
#   • Manual chat input + generate_answer() call site
#   • Page config, BASE_DIR, IMAGE_DIR
#
# ── WHAT IS NEW (added on top, nothing removed) ───────────────────
#
#   [T3-1] CONVERSATION MEMORY
#     Every generate_answer() call now passes:
#       chat_history = st.session_state.messages[:-1]
#     The retrieval file uses this to build a richer Qdrant query
#     AND injects the last 4 turns into the Groq messages array.
#     No changes to how chat history is stored — same session_state.
#
#   [T3-2] SUGGESTED FOLLOW-UPS
#     render_followup_buttons(followups) — new function.
#     Renders 3 short questions as st.button() columns.
#     Click stores question in session_state["triggered_followup"].
#     Main loop detects and submits it as the next query automatically.
#     Follow-ups rendered after sources expander in every answer block.
#
#   [T3-3] CANCER TYPE FILTER
#     New st.selectbox() in sidebar: "All" → no filter, or pick a type.
#     Selected value passed as cancer_filter= to every generate_answer().
#     Filter info shown in sidebar when active.
#
#   [T3-4] STREAMING RESPONSES
#     New st.toggle() in sidebar: ON (default) = stream, OFF = spinner.
#     render_streaming_answer() handles the full streaming flow:
#       st.write_stream() → read stream_buffer → post-render image pass
#     Sources and follow-ups are rendered after the stream finishes.
#     Non-streaming path is the original logic, just updated for 3-tuple.
#
# ── RETURN SIGNATURE CHANGE ───────────────────────────────────────
#   Original: answer, sources       = generate_answer(...)  ← 2-tuple
#   Now:      answer, sources, fups = generate_answer(...)  ← 3-tuple
#   All three call sites updated (_run_auto_analysis, manual chat,
#   streaming path). Original logic at each site is unchanged.
#
# ── IMPORT CHANGE ─────────────────────────────────────────────────
#   Original: from Cancer_retrieval_v2_visual import generate_answer
#   Now:      from cancer_retrieval_v4_ux import generate_answer,
#                                               generate_answer_stream
#
# ── HOW TO RUN ────────────────────────────────────────────────────
#   python cancer_ingestion.py        # build Qdrant once
#   streamlit run cancer_app_v3_ux.py
# ==================================================================

# import re
# import hashlib
# from pathlib import Path

# import streamlit as st
# import fitz                              # PyMuPDF — already installed

# # [IMPORT CHANGE] was: from Cancer_retrieval_v2_visual import generate_answer
# # Now imports v4 which has T3 features but identical core pipeline
# from Cancer_retrieval_v2_visual import generate_answer, generate_answer_stream  # [T3-4]

# # ==================================================================
# # CONFIG
# # (Identical to original — page_title, icon, layout, IMAGE_DIR)
# # ==================================================================

# st.set_page_config(
#     page_title = "MedChat — Cancer RAG Assistant",
#     page_icon  = "🧬",
#     layout     = "wide",
# )

# # IMAGE_DIR must match cancer_ingestion.py (output/images/)
# BASE_DIR  = Path(__file__).parent
# IMAGE_DIR = BASE_DIR / "output" / "images"

# # [T3-3] Valid cancer type values — must match cancer_type metadata in Qdrant.
# # These come from _detect_cancer_type() in cancer_ingestion.py.
# # "All" means no filter is applied (same behaviour as original).
# CANCER_TYPE_OPTIONS = [
#     "All",
#     "breast",
#     "lung",
#     "melanoma",
#     "leukemia",
#     "osteosarcoma",
#     "skin",
# ]

# # Fixed prompt used for automatic report analysis.
# # PRESERVED EXACTLY from original — word for word.
# _ANALYSIS_PROMPT = (
#     "A patient has just uploaded their clinical report. "
#     "Please analyse it carefully and provide a structured summary covering:\n"
#     "1. **Diagnosis** — cancer type, subtype, any biomarkers or receptor status mentioned.\n"
#     "2. **Stage** — TNM classification or overall stage if stated.\n"
#     "3. **Treatment Plan** — therapies listed (surgery, chemo, radiation, targeted, immunotherapy).\n"
#     "4. **Key Clinical Findings** — any notable lab values, imaging results, or pathology notes.\n"
#     "5. **Relevant Literature** — based on the diagnosis and stage, what does the peer-reviewed "
#     "clinical context say about prognosis, standard of care, or survival outcomes for this patient? "
#     "Include any relevant figures or tables using [IMAGE: filename.png] if available.\n\n"
#     "Be empathetic, clear, and avoid unnecessary jargon. "
#     "End with a reminder to consult a qualified oncologist for personalised decisions."
# )

# # ==================================================================
# # PDF TEXT EXTRACTOR
# # PRESERVED EXACTLY from original — no changes.
# # ==================================================================

# def extract_text_from_pdf(file_bytes: bytes) -> str:
#     """
#     Extracts plain text from a PDF using PyMuPDF (fitz).

#     Handles:
#       - Multi-page PDFs — text from all pages concatenated
#       - Sparse pages   — page separator added for readability
#       - Empty PDFs     — returns empty string gracefully

#     PyMuPDF is already installed as a dependency of cancer_ingestion.py
#     so no additional pip install is required.
#     """
#     text_parts = []
#     try:
#         doc = fitz.open(stream=file_bytes, filetype="pdf")
#         for page_num in range(len(doc)):
#             page_text = doc[page_num].get_text().strip()
#             if page_text:
#                 text_parts.append(f"[Page {page_num + 1}]\n{page_text}")
#         doc.close()
#     except Exception as e:
#         return f"[PDF extraction error: {e}]"
#     return "\n\n".join(text_parts)


# def load_report_from_upload(uploaded_file) -> str:
#     """
#     Reads either a .txt or .pdf upload and returns plain text.
#     Returns empty string on failure.
#     PRESERVED EXACTLY from original.
#     """
#     if uploaded_file is None:
#         return ""
#     raw_bytes = uploaded_file.getvalue()
#     name      = uploaded_file.name.lower()
#     if name.endswith(".pdf"):
#         return extract_text_from_pdf(raw_bytes)
#     else:
#         # TXT — try UTF-8, fall back to latin-1
#         try:
#             return raw_bytes.decode("utf-8")
#         except UnicodeDecodeError:
#             return raw_bytes.decode("latin-1", errors="replace")


# def _report_hash(text: str) -> str:
#     """SHA-256 of the report text — used to detect when a new report is loaded.
#     PRESERVED EXACTLY from original."""
#     return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

# # ==================================================================
# # CORE RENDERER — handles [IMAGE: filename.png] tags inline
# # PRESERVED EXACTLY from original — including the "Reference Visual:"
# # label line that was added in the original App.py.
# # ==================================================================

# def render_message_with_images(text: str):
#     """
#     Splits the LLM answer on [IMAGE: filename.png] tags.
#     Renders text parts as markdown and image parts as st.image().

#     Handles LLM quirks:
#       - Bold wrapping:  **[IMAGE: ...]** → stripped
#       - Backtick wrap:  `[IMAGE: ...]`   → stripped
#       - Case variation: [image: ...]     → IGNORECASE
#       - Extra spaces:   [IMAGE:  f.png ] → stripped

#     PRESERVED EXACTLY from original including the Reference Visual label.
#     Also used as the post-render pass after streaming [T3-4]:
#       st.write_stream() shows raw [IMAGE: tag] text during streaming.
#       After streaming, this function is called on the full assembled
#       answer to replace the raw tag text with actual st.image() calls.
#     """
#     clean = text
#     for wrap in ["**", "*", "`"]:
#         clean = clean.replace(f"{wrap}[", "[").replace(f"]{wrap}", "]")

#     parts = re.split(r'\[IMAGE:\s*([^\]]+)\]', clean, flags=re.IGNORECASE)

#     for i, part in enumerate(parts):
#         if i % 2 == 0:
#             if part.strip():
#                 st.markdown(part)
#         else:
#             filename = part.strip().strip('`"\'')
#             img_path = IMAGE_DIR / filename

#             # --- PRESERVED from original: show filename label before image ---
#             st.markdown(f"**Reference Visual:** `{filename}`")
#             # ------------------------------------------------------------------

#             if img_path.exists():
#                 st.image(
#                     str(img_path),
#                     caption             = f"📄 {filename}",
#                     use_container_width = True,
#                 )
#             else:
#                 st.warning(
#                     f"⚠️ Image referenced but not found on disk: `{filename}`\n\n"
#                     f"Expected at: `{img_path}`\n\n"
#                     "Re-run `cancer_ingestion.py` to regenerate images."
#                 )

# # ==================================================================
# # [T3-2] FOLLOW-UP BUTTONS — NEW
# # ==================================================================

# def render_followup_buttons(followups: list[str]):
#     """
#     [T3-2] NEW — Renders suggested follow-up questions as clickable buttons.

#     Buttons appear in a row of columns after each answer.
#     Clicking a button stores the question in session_state["triggered_followup"].
#     The main chat loop detects this on the next Streamlit re-run and
#     submits it automatically as the next user query.

#     Uses a unique key per button (index + hash) to avoid Streamlit
#     duplicate-key warnings across re-runs.
#     """
#     if not followups:
#         return

#     st.markdown("**💬 Suggested follow-ups:**")
#     cols = st.columns(len(followups))
#     for i, (col, question) in enumerate(zip(cols, followups)):
#         with col:
#             key = f"followup_{i}_{hash(question) % 99999}"
#             if st.button(f"➤ {question}", key=key, use_container_width=True):
#                 # Store clicked question — main loop submits it next run
#                 st.session_state["triggered_followup"] = question
#                 st.rerun()

# # ==================================================================
# # [T3-4] STREAMING ANSWER RENDERER — NEW
# # ==================================================================

# def render_streaming_answer(
#     query:          str,
#     patient_report: str,
#     chat_history:   list[dict],
#     cancer_filter:  str,
# ) -> tuple[str, list, list]:
#     """
#     [T3-4] NEW — Renders answer as a live token stream.

#     Flow:
#       1. st.write_stream() consumes generate_answer_stream() token by token.
#          The user sees text appearing immediately — no spinner wait.
#          Raw [IMAGE: tag] text may appear during streaming — handled in step 3.
#       2. After streaming, full answer is in session_state["stream_buffer"].
#       3. If the answer contains [IMAGE:] tags, we clear the streamed text
#          and re-render with render_message_with_images() to show actual images.
#          If no image tags, the streamed text is already correct — leave it.
#       4. Sources and follow-ups are read from session_state (written by
#          the generator in cancer_retrieval_v4_ux.py after stream ends).

#     Returns (full_answer, sources, followups) for the caller to store.
#     """
#     # Render tokens live into a container so we can optionally clear it
#     stream_container = st.empty()
#     with stream_container.container():
#         st.write_stream(
#             generate_answer_stream(
#                 query          = query,
#                 patient_report = patient_report,
#                 chat_history   = chat_history,
#                 cancer_filter  = cancer_filter,
#             )
#         )

#     # Read assembled answer + metadata from session_state
#     full_answer = st.session_state.get("stream_buffer",    "")
#     sources     = st.session_state.get("stream_sources",   [])
#     followups   = st.session_state.get("stream_followups", [])

#     # Post-render pass: replace raw [IMAGE: tag] text with actual images
#     # (st.write_stream showed the tag as plain text during streaming)
#     if "[IMAGE:" in full_answer.upper():
#         stream_container.empty()                      # clear streamed text
#         with stream_container.container():
#             render_message_with_images(full_answer)   # re-render with images

#     return full_answer, sources, followups

# # ==================================================================
# # AUTO-ANALYSIS HELPER
# # Core logic PRESERVED EXACTLY from original.
# # [T3-1] chat_history=[] passed (no history on first load).
# # [T3-3] cancer_filter passed through.
# # [T3-2] follow-up buttons rendered after analysis.
# # Return unpacking updated: 2-tuple → 3-tuple.
# # ==================================================================

# def _run_auto_analysis(patient_context: str, cancer_filter: str = ""):
#     """
#     Called once when a new report is loaded.
#     Appends a "user" analysis-request message and the assistant's
#     structured analysis to st.session_state.messages, then renders
#     the analysis inline in the current Streamlit run.

#     Core logic PRESERVED from original.
#     Changes vs original:
#       [T3-1] chat_history=[] added (no prior turns on first load)
#       [T3-3] cancer_filter=cancer_filter added
#       [RETURN] answer, sources, followups (was answer, sources)
#       [T3-2] render_followup_buttons(followups) called after sources
#     """
#     # Mark this report as analysed so we don't repeat on re-render
#     st.session_state["analysed_report"] = _report_hash(patient_context)

#     # Add a synthetic user message so chat history looks natural
#     # PRESERVED from original
#     st.session_state.messages.append({
#         "role":    "user",
#         "content": "📋 Patient report loaded — please analyse it.",
#     })
#     with st.chat_message("user"):
#         st.markdown("📋 **Patient report loaded — please analyse it.**")

#     with st.chat_message("assistant"):
#         with st.spinner("Analysing patient report against clinical literature..."):
#             try:
#                 # [RETURN CHANGE] was: answer, sources = generate_answer(...)
#                 # [T3-1] chat_history=[] — no prior turns on first load
#                 # [T3-3] cancer_filter passed through from sidebar
#                 answer, sources, followups = generate_answer(
#                     query          = _ANALYSIS_PROMPT,
#                     patient_report = patient_context,
#                     chat_history   = [],           # [T3-1] empty on first load
#                     cancer_filter  = cancer_filter,# [T3-3]
#                 )
#                 render_message_with_images(answer)

#                 # Sources expander — PRESERVED from original
#                 if sources:
#                     with st.expander("📚 Sources used in analysis"):
#                         for s in sources:
#                             if s.get("url"):
#                                 st.markdown(f"🌐 [{s['label']}]({s['url']})")
#                             else:
#                                 st.markdown(f"📄 `{s['label']}`")

#                 # [T3-2] NEW — show follow-up buttons after analysis
#                 render_followup_buttons(followups)

#                 st.session_state.messages.append({
#                     "role":    "assistant",
#                     "content": answer,
#                 })

#             except Exception as e:
#                 st.error(f"❌ Analysis error: {e}")
#                 st.exception(e)

# # ==================================================================
# # SESSION STATE INITIALISATION — NEW helper (keeps main body clean)
# # ==================================================================

# def _init_session_state():
#     """
#     Initialise all session state keys used by this app.
#     Original keys preserved exactly. New T3 keys added.
#     """
#     # Original session state keys
#     if "messages" not in st.session_state:
#         st.session_state.messages = [{
#             "role":    "assistant",
#             "content": (
#                 "Hello! I can answer questions about cancer — treatment, "
#                 "staging, diagnosis, survival rates — and pull figures, "
#                 "flowcharts and tables directly from peer-reviewed literature.\n\n"
#                 "💡 **Tip:** Upload or paste a patient report in the sidebar and I will "
#                 "automatically analyse it against the clinical literature."
#             ),
#         }]

#     if "analysed_report" not in st.session_state:
#         st.session_state["analysed_report"] = ""

#     # [T3-2] NEW — stores the follow-up question clicked by the user
#     if "triggered_followup" not in st.session_state:
#         st.session_state["triggered_followup"] = ""

#     # [T3-4] NEW — stream buffers written by generate_answer_stream()
#     if "stream_buffer"    not in st.session_state:
#         st.session_state["stream_buffer"]    = ""
#     if "stream_sources"   not in st.session_state:
#         st.session_state["stream_sources"]   = []
#     if "stream_followups" not in st.session_state:
#         st.session_state["stream_followups"] = []

#     # [T3-4] NEW — streaming toggle default
#     if "use_streaming" not in st.session_state:
#         st.session_state["use_streaming"] = True

# # ==================================================================
# # INITIALISE SESSION STATE
# # ==================================================================

# _init_session_state()

# # ==================================================================
# # SIDEBAR — patient report (TXT + PDF)
# # Structure PRESERVED from original.
# # [T3-3] Cancer type selectbox added AFTER the existing report section.
# # [T3-4] Streaming toggle added after cancer filter.
# # ==================================================================

# with st.sidebar:
#     # ── Patient Report section — PRESERVED from original ──────────
#     st.header("📄 Patient Report")
#     st.markdown("Upload your clinical report (**.txt** or **.pdf**) or paste the text below.")

#     # Feature 1: accept both TXT and PDF — PRESERVED from original
#     uploaded_file = st.file_uploader(
#         "Upload report (.txt or .pdf)",
#         type    = ["txt", "pdf"],
#         help    = "Supported formats: plain text (.txt) and PDF (.pdf). "
#                   "Text is extracted automatically from PDFs.",
#     )
#     pasted_report = st.text_area("Or paste report text here:", height=200)

#     # Resolve patient_context — PRESERVED from original
#     patient_context = ""
#     upload_source   = ""
#     if uploaded_file is not None:
#         patient_context = load_report_from_upload(uploaded_file)
#         upload_source   = uploaded_file.name
#     elif pasted_report.strip():
#         patient_context = pasted_report.strip()
#         upload_source   = "pasted text"

#     if patient_context:
#         st.success(f"✅ Report loaded ({upload_source})")
#         with st.expander("Preview loaded report"):
#             # Show first 800 chars so sidebar doesn't become a wall of text
#             # PRESERVED from original
#             preview = patient_context[:800]
#             if len(patient_context) > 800:
#                 preview += f"\n\n... ({len(patient_context) - 800} more characters)"
#             st.text(preview)

#     st.divider()

#     # ── [T3-3] NEW — Cancer Type Filter ───────────────────────────
#     # Added after the existing report section, before the caption.
#     # Selecting a type narrows Qdrant dense search + BM25 post-filter.
#     # "All" = no filter = identical to original behaviour.
#     st.subheader("🔬 Cancer Type Filter")
#     cancer_filter_raw = st.selectbox(
#         "Filter by cancer type",
#         options = CANCER_TYPE_OPTIONS,
#         index   = 0,   # default: "All" — same as original unfiltered behaviour
#         help    = (
#             "Narrow retrieval to one cancer type. "
#             "'All' searches across all types (default)."
#         ),
#     )
#     # Normalise: "All" → empty string so retrieval file treats it as no filter
#     cancer_filter = "" if cancer_filter_raw == "All" else cancer_filter_raw

#     if cancer_filter:
#         st.info(f"📌 Active filter: **{cancer_filter}** cancer")

#     st.divider()

#     # ── [T3-4] NEW — Response Mode toggle ─────────────────────────
#     st.subheader("⚙️ Response Mode")
#     use_streaming = st.toggle(
#         "Stream responses",
#         value = True,
#         help  = (
#             "ON: tokens appear as they arrive — faster perceived response.\n"
#             "OFF: waits for full answer then displays at once (original behaviour)."
#         ),
#     )
#     st.session_state["use_streaming"] = use_streaming

#     st.divider()
#     # Caption — updated version number, rest preserved
#     st.caption("MedChat v3 — Tier 3 UX + Clinical Workflow")
#     st.caption("Images served from: `output/images/`")

# # ==================================================================
# # MAIN CHAT INTERFACE
# # Title + caption PRESERVED from original.
# # ==================================================================

# st.title("🧬 MedChat — Personalized Cancer RAG Assistant")
# st.caption(
#     "Upload a patient report for instant analysis, or ask clinical questions directly. "
#     "Figures, flowcharts and tables from peer-reviewed literature appear inline."
# )

# # ==================================================================
# # Render existing chat history
# # PRESERVED from original — same loop, same render function.
# # ==================================================================

# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         render_message_with_images(message["content"])

# # ==================================================================
# # AUTO-ANALYSIS — triggers once per unique report
# # PRESERVED from original — same hash check, same trigger condition.
# # [T3-3] cancer_filter passed to _run_auto_analysis.
# # ==================================================================

# if patient_context:
#     current_hash = _report_hash(patient_context)
#     if current_hash != st.session_state.get("analysed_report", ""):
#         # New report detected — run analysis immediately
#         # PRESERVED from original; cancer_filter added [T3-3]
#         _run_auto_analysis(patient_context, cancer_filter)

# # ==================================================================
# # [T3-2] FOLLOW-UP TRIGGER — NEW
# # If a follow-up button was clicked in the previous render,
# # session_state["triggered_followup"] holds the question.
# # We pop it here so it fires exactly once.
# # ==================================================================

# triggered_followup = st.session_state.pop("triggered_followup", "")

# # ==================================================================
# # MANUAL CHAT INPUT
# # PRESERVED from original — same st.chat_input(), same walrus operator.
# # [T3-2] triggered_followup takes priority over typed query.
# # [T3-1] chat_history passed to generate_answer.
# # [T3-3] cancer_filter passed to generate_answer.
# # [T3-4] Streaming vs non-streaming path selected by toggle.
# # ==================================================================

# typed_query = st.chat_input(
#     "E.g., What topical drug delivery systems are used in breast cancer?"
# )

# # [T3-2] Prefer triggered follow-up over typed query (one fires per run)
# user_query = triggered_followup or typed_query

# if user_query:

#     # Show user message — PRESERVED from original
#     with st.chat_message("user"):
#         st.markdown(user_query)
#     st.session_state.messages.append({"role": "user", "content": user_query})

#     with st.chat_message("assistant"):
#         try:
#             # [T3-1] Pass full chat history excluding the just-added user message.
#             # Retrieval file slices to last MEMORY_TURNS turns internally.
#             history_for_llm = st.session_state.messages[:-1]

#             if st.session_state.get("use_streaming", True):
#                 # ── [T3-4] STREAMING PATH ──────────────────────────────
#                 # Tokens appear live. Post-render pass resolves [IMAGE:] tags.
#                 full_answer, sources, followups = render_streaming_answer(
#                     query          = user_query,
#                     patient_report = patient_context,
#                     chat_history   = history_for_llm,   # [T3-1]
#                     cancer_filter  = cancer_filter,      # [T3-3]
#                 )

#             else:
#                 # ── NON-STREAMING PATH — PRESERVED from original ───────
#                 # Same spinner, same generate_answer() call, same render.
#                 # Only changes: chat_history, cancer_filter, 3-tuple unpack.
#                 with st.spinner("Searching medical literature..."):
#                     # [RETURN CHANGE] was: answer, sources = generate_answer(...)
#                     full_answer, sources, followups = generate_answer(
#                         query          = user_query,
#                         patient_report = patient_context,
#                         chat_history   = history_for_llm,   # [T3-1]
#                         cancer_filter  = cancer_filter,      # [T3-3]
#                     )
#                 render_message_with_images(full_answer)

#             # Sources expander — PRESERVED from original
#             if sources:
#                 with st.expander("📚 Sources"):
#                     for s in sources:
#                         if s.get("url"):
#                             st.markdown(f"🌐 [{s['label']}]({s['url']})")
#                         else:
#                             st.markdown(f"📄 `{s['label']}`")

#             # [T3-2] NEW — follow-up buttons after sources
#             render_followup_buttons(followups)

#             # Store answer in history — PRESERVED from original
#             st.session_state.messages.append({
#                 "role":    "assistant",
#                 "content": full_answer,
#             })

#         except Exception as e:
#             st.error(f"❌ Pipeline error: {e}")
#             st.exception(e)
