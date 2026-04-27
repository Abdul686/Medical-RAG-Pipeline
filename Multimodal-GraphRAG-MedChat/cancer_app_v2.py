
# ==================================================================
# ======================= cancer_app_v3_ux.py ======================
#
# VERSION  : v3 — Tier 3 UX + Clinical Workflow
# BASE     : User's original working App.py
#
# ── WHAT IS PRESERVED FROM THE ORIGINAL ───────────────────────────
#   • extract_text_from_pdf(), load_report_from_upload(), _report_hash()
#   • render_message_with_images() — including "Reference Visual:" line
#   • _run_auto_analysis(), _ANALYSIS_PROMPT
#   • Sidebar: upload, paste, preview, caption
#   • Chat history loop, auto-analysis trigger, manual chat input
#   • Page config, BASE_DIR, IMAGE_DIR
#
# ── TIER 3 FEATURES ───────────────────────────────────────────────
#   [T3-1] CONVERSATION MEMORY — chat_history passed to generate_answer
#   [T3-2] SUGGESTED FOLLOW-UPS — buttons rendered right after answer
#   [T3-3] CANCER TYPE FILTER — selectbox in sidebar
#   [T3-4] STREAMING — st.write_stream() with post-render image pass
#
# ── [T3-2] FOLLOW-UP BUTTON DESIGN (final working approach) ───────
#
#   PROBLEM HISTORY:
#     Attempt 1 — buttons inside st.chat_message() block + st.rerun()
#       → st.rerun() fired before session_state write was committed
#       → question disappeared, no new answer generated
#
#     Attempt 2 — buttons at top level after history loop
#       → buttons rendered BEFORE the answer was generated in the
#         same render cycle, so session_state["followups"] was always
#         empty on the first render after an answer
#       → buttons never appeared
#
#   FINAL FIX:
#     • Buttons rendered IMMEDIATELY after the assistant message block,
#       still inside the `if user_query:` block, but OUTSIDE the
#       `with st.chat_message("assistant"):` block.
#     • This means they render in the SAME cycle as the answer — no
#       extra rerun needed for them to appear.
#     • For HISTORY renders (re-displaying old turns), buttons are
#       shown after the history loop at top level, keyed by turn index.
#     • Button click sets session_state["triggered_followup"] = question.
#       NO st.rerun() — Streamlit's natural button-click rerun submits it.
#     • triggered_followup is read at the very top of the script, before
#       any widgets render, so it is always picked up correctly.
#
# ── HOW TO RUN ────────────────────────────────────────────────────
#   python cancer_ingestion.py        # build Qdrant once
#   streamlit run cancer_app_v3_ux.py
# ==================================================================

import re
import hashlib
from pathlib import Path

import streamlit as st
import fitz                              # PyMuPDF — already installed

from Cancer_retrieval_v2_visual import generate_answer, generate_answer_stream

# ==================================================================
# CONFIG — identical to original
# ==================================================================

st.set_page_config(
    page_title = "MedChat — Cancer RAG Assistant",
    page_icon  = "🧬",
    layout     = "wide",
)

BASE_DIR  = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "output" / "images"

# [T3-3] Cancer type values — must match cancer_type metadata in Qdrant
CANCER_TYPE_OPTIONS = [
    "All",
    "breast",
    "lung",
    "melanoma",
    "leukemia",
    "osteosarcoma",
    "skin",
]

# Preserved exactly from original — word for word
_ANALYSIS_PROMPT = (
    "A patient has just uploaded their clinical report. "
    "Please analyse it carefully and provide a structured summary covering:\n"
    "1. **Diagnosis** — cancer type, subtype, any biomarkers or receptor status mentioned.\n"
    "2. **Stage** — TNM classification or overall stage if stated.\n"
    "3. **Treatment Plan** — therapies listed (surgery, chemo, radiation, targeted, immunotherapy).\n"
    "4. **Key Clinical Findings** — any notable lab values, imaging results, or pathology notes.\n"
    "5. **Relevant Literature** — based on the diagnosis and stage, what does the peer-reviewed "
    "clinical context say about prognosis, standard of care, or survival outcomes for this patient? "
    "Include any relevant figures or tables using [IMAGE: filename.png] if available.\n\n"
    "Be empathetic, clear, and avoid unnecessary jargon. "
    "End with a reminder to consult a qualified oncologist for personalised decisions."
)

# ==================================================================
# PDF TEXT EXTRACTOR — preserved exactly from original
# ==================================================================

def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_parts = []
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page_num in range(len(doc)):
            page_text = doc[page_num].get_text().strip()
            if page_text:
                text_parts.append(f"[Page {page_num + 1}]\n{page_text}")
        doc.close()
    except Exception as e:
        return f"[PDF extraction error: {e}]"
    return "\n\n".join(text_parts)


def load_report_from_upload(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    raw_bytes = uploaded_file.getvalue()
    name      = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(raw_bytes)
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1", errors="replace")


def _report_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

# ==================================================================
# CORE RENDERER — preserved exactly from original
# Includes the "Reference Visual:" label line from original App.py
# ==================================================================

def render_message_with_images(text: str):
    clean = text
    for wrap in ["**", "*", "`"]:
        clean = clean.replace(f"{wrap}[", "[").replace(f"]{wrap}", "]")

    parts = re.split(r'\[IMAGE:\s*([^\]]+)\]', clean, flags=re.IGNORECASE)

    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                st.markdown(part)
        else:
            filename = part.strip().strip('`"\'')
            img_path = IMAGE_DIR / filename

            # --- PRESERVED from original App.py ---
            st.markdown(f"**Reference Visual:** `{filename}`")
            # --------------------------------------

            if img_path.exists():
                st.image(
                    str(img_path),
                    caption             = f"📄 {filename}",
                    use_container_width = True,
                )
            else:
                st.warning(
                    f"⚠️ Image referenced but not found on disk: `{filename}`\n\n"
                    f"Expected at: `{img_path}`\n\n"
                    "Re-run `cancer_ingestion.py` to regenerate images."
                )

# ==================================================================
# [T3-2] FOLLOW-UP BUTTONS
#
# Called in TWO places:
#   1. Right after a fresh answer (same render cycle) — inside the
#      `if user_query:` block but OUTSIDE `st.chat_message()`.
#   2. After the history loop (for previously generated follow-ups
#      when the page rerenders without a new query).
#
# In both cases the function is at the TOP LEVEL of the script —
# never nested inside a st.chat_message() block.
#
# Button click: sets session_state["triggered_followup"] = question
# NO st.rerun() — Streamlit's natural button rerun handles submission.
# ==================================================================

def render_followup_buttons(followups: list[str], turn_key: str):
    """
    Renders follow-up questions as clickable buttons.

    turn_key: unique identifier per answer turn, used in button keys
    to prevent key collisions across rerenders.
    """
    if not followups:
        return

    st.markdown("**💬 Suggested follow-ups:**")
    cols = st.columns(len(followups))
    for i, (col, question) in enumerate(zip(cols, followups)):
        with col:
            key = f"fup_{turn_key}_{i}_{abs(hash(question)) % 999983}"
            if st.button(f"➤ {question}", key=key, use_container_width=True):
                # Set session_state — NO st.rerun() needed.
                # Streamlit's natural button-click rerun picks this up
                # at the top of the next render cycle.
                st.session_state["triggered_followup"] = question

# ==================================================================
# [T3-4] STREAMING ANSWER RENDERER
# ==================================================================

def render_streaming_answer(
    query:          str,
    patient_report: str,
    chat_history:   list[dict],
    cancer_filter:  str,
) -> tuple[str, list, list]:
    """
    Renders answer as live token stream via st.write_stream().
    Post-render pass converts [IMAGE:] tags to actual images.
    Sources and follow-ups read from session_state after stream ends.
    """
    stream_container = st.empty()
    with stream_container.container():
        st.write_stream(
            generate_answer_stream(
                query          = query,
                patient_report = patient_report,
                chat_history   = chat_history,
                cancer_filter  = cancer_filter,
            )
        )

    full_answer = st.session_state.get("stream_buffer",    "")
    sources     = st.session_state.get("stream_sources",   [])
    followups   = st.session_state.get("stream_followups", [])

    # Post-render pass: swap raw [IMAGE: tag] text for actual images
    if "[IMAGE:" in full_answer.upper():
        stream_container.empty()
        with stream_container.container():
            render_message_with_images(full_answer)

    return full_answer, sources, followups

# ==================================================================
# AUTO-ANALYSIS — core logic preserved from original
# [T3-1] chat_history=[] on first load; [T3-3] cancer_filter passed
# ==================================================================

def _run_auto_analysis(patient_context: str, cancer_filter: str = ""):
    st.session_state["analysed_report"] = _report_hash(patient_context)

    st.session_state.messages.append({
        "role":    "user",
        "content": "📋 Patient report loaded — please analyse it.",
    })
    with st.chat_message("user"):
        st.markdown("📋 **Patient report loaded — please analyse it.**")

    with st.chat_message("assistant"):
        with st.spinner("Analysing patient report against clinical literature..."):
            try:
                answer, sources, followups = generate_answer(
                    query          = _ANALYSIS_PROMPT,
                    patient_report = patient_context,
                    chat_history   = [],
                    cancer_filter  = cancer_filter,
                )
                render_message_with_images(answer)

                if sources:
                    with st.expander("📚 Sources used in analysis"):
                        for s in sources:
                            if s.get("url"):
                                st.markdown(f"🌐 [{s['label']}]({s['url']})")
                            else:
                                st.markdown(f"📄 `{s['label']}`")

                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": answer,
                })

                # Save followups keyed by turn index
                turn_idx = len(st.session_state.messages) - 1
                st.session_state["followups"][turn_idx] = followups

            except Exception as e:
                st.error(f"❌ Analysis error: {e}")
                st.exception(e)

    # [T3-2] Render follow-up buttons immediately after the assistant block.
    # This is outside st.chat_message() so buttons render reliably.
    turn_idx = len(st.session_state.messages) - 1
    saved_fups = st.session_state["followups"].get(turn_idx, [])
    render_followup_buttons(saved_fups, turn_key=f"analysis_{turn_idx}")

# ==================================================================
# SESSION STATE INITIALISATION
# ==================================================================

def _init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role":    "assistant",
            "content": (
                "Hello! I can answer questions about cancer — treatment, "
                "staging, diagnosis, survival rates — and pull figures, "
                "flowcharts and tables directly from peer-reviewed literature.\n\n"
                "💡 **Tip:** Upload or paste a patient report in the sidebar and I will "
                "automatically analyse it against the clinical literature."
            ),
        }]

    if "analysed_report" not in st.session_state:
        st.session_state["analysed_report"] = ""

    # [T3-2] followups stored as dict: {turn_index: [q1, q2, q3]}
    if "followups" not in st.session_state:
        st.session_state["followups"] = {}

    # [T3-2] The question clicked — read at very top of render cycle
    if "triggered_followup" not in st.session_state:
        st.session_state["triggered_followup"] = ""

    # [T3-4] Stream buffers written by generate_answer_stream()
    if "stream_buffer"    not in st.session_state:
        st.session_state["stream_buffer"]    = ""
    if "stream_sources"   not in st.session_state:
        st.session_state["stream_sources"]   = []
    if "stream_followups" not in st.session_state:
        st.session_state["stream_followups"] = []

    if "use_streaming" not in st.session_state:
        st.session_state["use_streaming"] = True

# ==================================================================
# INITIALISE
# ==================================================================

_init_session_state()

# ==================================================================
# SIDEBAR — preserved from original + T3 additions
# ==================================================================

with st.sidebar:
    st.header("📄 Patient Report")
    st.markdown("Upload your clinical report (**.txt** or **.pdf**) or paste the text below.")

    uploaded_file = st.file_uploader(
        "Upload report (.txt or .pdf)",
        type    = ["txt", "pdf"],
        help    = "Supported formats: plain text (.txt) and PDF (.pdf). "
                  "Text is extracted automatically from PDFs.",
    )
    pasted_report = st.text_area("Or paste report text here:", height=200)

    patient_context = ""
    upload_source   = ""
    if uploaded_file is not None:
        patient_context = load_report_from_upload(uploaded_file)
        upload_source   = uploaded_file.name
    elif pasted_report.strip():
        patient_context = pasted_report.strip()
        upload_source   = "pasted text"

    if patient_context:
        st.success(f"✅ Report loaded ({upload_source})")
        with st.expander("Preview loaded report"):
            preview = patient_context[:800]
            if len(patient_context) > 800:
                preview += f"\n\n... ({len(patient_context) - 800} more characters)"
            st.text(preview)

    st.divider()

    # [T3-3] Cancer type filter
    st.subheader("🔬 Cancer Type Filter")
    cancer_filter_raw = st.selectbox(
        "Filter by cancer type",
        options = CANCER_TYPE_OPTIONS,
        index   = 0,
        help    = "Narrow retrieval to one cancer type. 'All' searches across all types.",
    )
    cancer_filter = "" if cancer_filter_raw == "All" else cancer_filter_raw

    if cancer_filter:
        st.info(f"📌 Active filter: **{cancer_filter}** cancer")

    st.divider()

    # [T3-4] Streaming toggle
    st.subheader("⚙️ Response Mode")
    use_streaming = st.toggle(
        "Stream responses",
        value = True,
        help  = "ON: tokens appear live. OFF: waits for full answer.",
    )
    st.session_state["use_streaming"] = use_streaming

    st.divider()
    st.caption("MedChat v3 — Tier 3 UX + Clinical Workflow")
    st.caption("Images served from: `output/images/`")

# ==================================================================
# MAIN CHAT INTERFACE — title preserved from original
# ==================================================================

st.title("🧬 MedChat — Personalized Cancer RAG Assistant")
st.caption(
    "Upload a patient report for instant analysis, or ask clinical questions directly. "
    "Figures, flowcharts and tables from peer-reviewed literature appear inline."
)

# ==================================================================
# [T3-2] READ TRIGGERED FOLLOW-UP — at very top, before all widgets
#
# Must happen here, before the history loop and chat_input render.
# We read and immediately clear so it fires exactly once.
# ==================================================================

triggered_followup = st.session_state.get("triggered_followup", "")
if triggered_followup:
    st.session_state["triggered_followup"] = ""   # clear for next cycle

# ==================================================================
# RENDER EXISTING CHAT HISTORY — preserved from original
# ==================================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        render_message_with_images(message["content"])

# ==================================================================
# [T3-2] SHOW FOLLOW-UP BUTTONS FOR THE LAST TURN (history renders)
#
# When the page rerenders without a new query (e.g. sidebar change,
# or returning to the tab), we re-show the follow-up buttons for the
# most recent assistant turn so the user can still click them.
#
# We only show if there is NO active user_query being processed
# (checked below). The `if not user_query` guard prevents double-
# rendering when a fresh answer is being generated.
# ==================================================================

last_turn_idx   = len(st.session_state.messages) - 1
last_followups  = st.session_state["followups"].get(last_turn_idx, [])

# ==================================================================
# AUTO-ANALYSIS — preserved from original
# ==================================================================

if patient_context:
    current_hash = _report_hash(patient_context)
    if current_hash != st.session_state.get("analysed_report", ""):
        _run_auto_analysis(patient_context, cancer_filter)

# ==================================================================
# MANUAL CHAT INPUT — preserved from original
# [T3-2] triggered_followup takes priority over typed query
# ==================================================================

typed_query = st.chat_input(
    "E.g., What topical drug delivery systems are used in breast cancer?"
)

user_query = triggered_followup or typed_query

# ==================================================================
# [T3-2] RENDER FOLLOW-UP BUTTONS
#
# Two cases handled here:
#
#   CASE A — No new query (user is just viewing the page):
#     Show follow-ups from the last answer so they are always visible.
#
#   CASE B — New answer just generated (handled further below):
#     Buttons rendered immediately after the assistant block, in the
#     same render cycle as the answer. last_followups will be the
#     NEW followups after we update session_state.
#
# We render here only for CASE A (no active query).
# ==================================================================

if not user_query and last_followups:
    render_followup_buttons(last_followups, turn_key=str(last_turn_idx))

# ==================================================================
# GENERATE AND RENDER NEW ANSWER
# ==================================================================

if user_query:

    # Show user message — preserved from original
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    with st.chat_message("assistant"):
        try:
            history_for_llm = st.session_state.messages[:-1]  # [T3-1]

            if st.session_state.get("use_streaming", True):
                # [T3-4] STREAMING PATH
                full_answer, sources, followups = render_streaming_answer(
                    query          = user_query,
                    patient_report = patient_context,
                    chat_history   = history_for_llm,
                    cancer_filter  = cancer_filter,
                )
            else:
                # NON-STREAMING PATH — preserved from original
                with st.spinner("Searching medical literature..."):
                    full_answer, sources, followups = generate_answer(
                        query          = user_query,
                        patient_report = patient_context,
                        chat_history   = history_for_llm,
                        cancer_filter  = cancer_filter,
                    )
                render_message_with_images(full_answer)

            # Sources expander — preserved from original
            if sources:
                with st.expander("📚 Sources"):
                    for s in sources:
                        if s.get("url"):
                            st.markdown(f"🌐 [{s['label']}]({s['url']})")
                        else:
                            st.markdown(f"📄 `{s['label']}`")

            # Store answer in history — preserved from original
            st.session_state.messages.append({
                "role":    "assistant",
                "content": full_answer,
            })

            # Save followups keyed by this turn's index
            new_turn_idx = len(st.session_state.messages) - 1
            st.session_state["followups"][new_turn_idx] = followups

            # Trim to last 10 turns
            if len(st.session_state["followups"]) > 10:
                oldest = min(st.session_state["followups"].keys())
                del st.session_state["followups"][oldest]

        except Exception as e:
            st.error(f"❌ Pipeline error: {e}")
            st.exception(e)
            followups    = []
            new_turn_idx = len(st.session_state.messages) - 1

    # [T3-2] Render follow-up buttons HERE — outside st.chat_message()
    # but in the SAME render cycle as the answer.
    # This is CASE B: buttons appear immediately with the answer,
    # no extra rerun needed.
    render_followup_buttons(
        st.session_state["followups"].get(new_turn_idx, []),
        turn_key = str(new_turn_idx),
    )