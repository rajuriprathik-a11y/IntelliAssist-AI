"""IntelliAssist AI — Complete Streamlit Web Interface (Phases 1–5)."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st

from src.config import CONFIG
from src.ingestion import DocumentIngestionError
from src.llm_client import LLMClientError, create_gemini_llm
from src.rag import answer_question
from src.schemas import ChatMessage, Citation, QueryAnalysis, SummaryFormat, SummaryResult
from src.summarizer import SUMMARY_FORMATS, summarize_documents
from src.vector_store import VectorStoreManager, load_embedding_model

st.set_page_config(
    page_title=CONFIG.app_title,
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading all-MiniLM-L6-v2 embedding model...")
def get_cached_embeddings():
    """Cache the Sentence Transformer model across Streamlit reruns."""
    return load_embedding_model(CONFIG.embedding_model_name)


def get_vector_store() -> VectorStoreManager:
    """Return the session-scoped VectorStoreManager."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStoreManager(
            embedding_model=get_cached_embeddings()
        )
    return st.session_state.vector_store


def get_chat_history() -> list[ChatMessage]:
    """Return the session-scoped conversation history."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    return st.session_state.chat_history


def get_active_api_key() -> str:
    """Resolve Gemini API key from session override or environment/secrets config."""
    session_key = str(st.session_state.get("session_gemini_api_key", "")).strip()
    return session_key or CONFIG.get_gemini_api_key()


def render_sidebar(store: VectorStoreManager) -> tuple[int, float]:
    """Render API status, document upload, registry management, and retrieval settings."""
    with st.sidebar:
        st.header("Document Workspace")

        configured_key = CONFIG.get_gemini_api_key()
        if configured_key:
            st.success(f"Gemini API key configured (`{CONFIG.gemini_model_name}`)")
        else:
            st.info(
                "No `GEMINI_API_KEY` found in `.env` or `st.secrets`. "
                "Upload & Semantic Search work locally; add a key below or in `.env` for Chat & Summarise."
            )
            st.text_input(
                "Session Gemini API Key (optional)",
                type="password",
                key="session_gemini_api_key",
                help="Stored only in this browser session memory; never saved to disk.",
            )

        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX files",
            type=list(CONFIG.supported_extensions),
            accept_multiple_files=True,
            help=f"Maximum {CONFIG.max_file_size_mb} MB per file.",
        )

        if uploaded_files and st.button(
            "Process Uploaded Files", type="primary", use_container_width=True
        ):
            for uploaded in uploaded_files:
                file_bytes = uploaded.getvalue()
                try:
                    with st.spinner(f"Indexing {uploaded.name}..."):
                        record, is_duplicate = store.ingest_file(uploaded.name, file_bytes)
                    if is_duplicate:
                        st.warning(
                            f"Skipped duplicate: `{uploaded.name}` matches already indexed `{record.filename}`."
                        )
                    else:
                        st.success(
                            f"Indexed `{record.filename}` ({record.chunk_count} chunks, "
                            f"{record.segment_count} segments)."
                        )
                except DocumentIngestionError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected error processing `{uploaded.name}`: {exc}")

        st.divider()
        st.subheader(f"Indexed Documents ({len(store.documents)})")
        if not store.documents:
            st.caption("No documents indexed yet.")
        else:
            st.caption(f"Total indexed chunks: {store.total_chunks}")
            for doc in store.documents:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(
                        f"**{doc.filename}**  \n"
                        f"`{doc.file_type.upper()}` · {doc.chunk_count} chunks · {doc.char_count:,} chars"
                    )
                with col2:
                    if st.button("✕", key=f"del_{doc.doc_id}", help=f"Remove {doc.filename}"):
                        store.remove_document(doc.doc_id)
                        st.session_state.pop("latest_summary", None)
                        st.rerun()

            if st.button("Clear All Documents", use_container_width=True):
                store.clear()
                st.session_state.pop("latest_summary", None)
                st.rerun()

        st.divider()
        st.subheader("Retrieval Settings")
        top_k = st.slider("Top-K passages", min_value=1, max_value=15, value=CONFIG.default_top_k)
        min_score = st.slider(
            "Minimum relevance score",
            min_value=0.0,
            max_value=0.9,
            value=CONFIG.min_relevance_score,
            step=0.05,
        )

    return top_k, min_score


def render_query_analysis(analysis: QueryAnalysis | None) -> None:
    """Render compact Sentiment and Intent badges with short explanations."""
    if analysis is None:
        return

    col_sent, col_intent = st.columns(2)
    with col_sent:
        st.caption(f"**Sentiment:** `{analysis.sentiment}` — {analysis.sentiment_reason}")
    with col_intent:
        st.caption(f"**Intent:** `{analysis.intent}` — {analysis.intent_reason}")


def render_citations(citations: list[Citation]) -> None:
    """Render expandable validated source citation cards for an assistant message."""
    if not citations:
        return

    with st.expander(f"Source Citations ({len(citations)})", expanded=False):
        for cit in citations:
            with st.container(border=True):
                st.markdown(
                    f"**[Source {cit.source_number}] {cit.filename}** — "
                    f"`{cit.location_label}` · Relevance: `{cit.score:.4f}` · "
                    f"Chunk: `{cit.chunk_id}`"
                )
                st.caption(cit.excerpt)


def render_chat_tab(store: VectorStoreManager, top_k: int, min_score: float) -> None:
    """Render the grounded RAG Chat interface with citations, analysis, and history."""
    header_col, action_col = st.columns([5, 1])
    with header_col:
        st.subheader("RAG Document Chatbot")
        st.caption(
            f"Answers are grounded strictly in your uploaded documents via FAISS + `{CONFIG.gemini_model_name}`."
        )
    with action_col:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    history = get_chat_history()

    if not store.documents:
        st.info("Upload and process at least one PDF, TXT, or DOCX document in the sidebar to start chatting.")
    elif not get_active_api_key():
        st.warning(
            "Gemini API key is not configured. Add `GEMINI_API_KEY` to `.env` (or enter a session key "
            "in the sidebar) to generate RAG answers."
        )

    selected_doc_ids: list[str] = []
    if store.documents:
        doc_options = {doc.doc_id: doc.filename for doc in store.documents}
        selected_doc_ids = st.multiselect(
            "Limit chat context to specific documents (leave empty to search all)",
            options=list(doc_options.keys()),
            format_func=lambda did: doc_options[did],
            key="chat_doc_filter",
        )

    for msg in history:
        with st.chat_message(msg.role):
            if msg.status == "error":
                st.error(msg.content)
            else:
                st.markdown(msg.content)
            if msg.role == "assistant":
                render_query_analysis(msg.analysis)
                if msg.citations:
                    render_citations(msg.citations)

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if not prompt:
        return

    user_msg = ChatMessage(role="user", content=prompt)
    history.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving evidence and generating grounded answer..."):
                llm = (
                    create_gemini_llm(api_key=get_active_api_key())
                    if store.total_chunks > 0 and store.documents
                    else None
                )
                rag_result = answer_question(
                    question=prompt,
                    store=store,
                    llm=llm,
                    chat_history=history[:-1],
                    top_k=top_k,
                    min_score=min_score,
                    doc_ids=selected_doc_ids or None,
                )

            user_msg.analysis = rag_result.analysis
            st.markdown(rag_result.answer)
            render_query_analysis(rag_result.analysis)
            if rag_result.citations:
                render_citations(rag_result.citations)

            history.append(
                ChatMessage(
                    role="assistant",
                    content=rag_result.answer,
                    citations=rag_result.citations,
                    used_query=rag_result.used_query,
                    status=rag_result.status,
                    analysis=rag_result.analysis,
                )
            )
        except LLMClientError as exc:
            err_text = str(exc)
            st.error(err_text)
            history.append(ChatMessage(role="assistant", content=err_text, status="error"))
        except Exception as exc:
            err_text = f"Unexpected error during RAG response: {exc}"
            st.error(err_text)
            history.append(ChatMessage(role="assistant", content=err_text, status="error"))


def render_semantic_search_tab(store: VectorStoreManager, top_k: int, min_score: float) -> None:
    """Render the interactive Semantic Search interface."""
    st.subheader("Semantic Search (FAISS + all-MiniLM-L6-v2)")
    st.caption(
        "Search across uploaded documents by meaning rather than exact keywords, "
        "with similarity scores and source metadata."
    )

    if not store.documents:
        st.info("Upload and process at least one PDF, TXT, or DOCX document in the sidebar to begin.")
        return

    doc_options = {doc.doc_id: doc.filename for doc in store.documents}
    selected_doc_ids = st.multiselect(
        "Filter by document (leave empty to search all)",
        options=list(doc_options.keys()),
        format_func=lambda did: doc_options[did],
        key="search_doc_filter",
    )

    with st.form("semantic_search_form"):
        query = st.text_input(
            "Enter a semantic search query",
            placeholder="e.g., What are the main system architecture components?",
        )
        submitted = st.form_submit_button("Search", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Please enter a search query.")
            return

        results = store.search(
            query=query,
            top_k=top_k,
            min_score=min_score,
            doc_ids=selected_doc_ids or None,
        )
        if not results:
            st.warning("No matching passages met your similarity threshold.")
            return

        st.write(f"Showing **{len(results)}** matching passage(s):")
        for rank, hit in enumerate(results, start=1):
            with st.container(border=True):
                st.markdown(
                    f"**#{rank} · {hit.filename}** — `{hit.location_label}` · "
                    f"Similarity: `{hit.score:.4f}` · Chunk: `{hit.chunk_id}`"
                )
                st.write(hit.content)


def render_summarise_tab(store: VectorStoreManager) -> None:
    """Render the Document Summarisation tab for single or all uploaded documents."""
    st.subheader("Document Summarisation")
    st.caption(
        "Generate grounded summaries covering key topics and conclusions for a single document or all uploaded files."
    )

    if not store.documents:
        st.info("Upload and process at least one PDF, TXT, or DOCX document in the sidebar to generate a summary.")
        return

    if not get_active_api_key():
        st.warning(
            "Gemini API key is not configured. Add `GEMINI_API_KEY` to `.env` (or enter a session key "
            "in the sidebar) to generate document summaries."
        )

    target_options = ["__ALL__"] + [doc.doc_id for doc in store.documents]
    doc_labels = {"__ALL__": f"All Uploaded Documents ({len(store.documents)})"}
    for doc in store.documents:
        doc_labels[doc.doc_id] = f"{doc.filename} ({doc.file_type.upper()}, {doc.chunk_count} chunks)"

    col_target, col_format = st.columns(2)
    with col_target:
        selected_target = st.selectbox(
            "Select document(s) to summarise",
            options=target_options,
            format_func=lambda key: doc_labels[key],
            key="summary_target_select",
        )
    with col_format:
        selected_format: SummaryFormat = st.selectbox(
            "Summary format",
            options=list(SUMMARY_FORMATS),
            key="summary_format_select",
        )

    if st.button("Generate Summary", type="primary", key="generate_summary_btn"):
        target_doc_ids = None if selected_target == "__ALL__" else [selected_target]
        try:
            with st.spinner("Generating grounded summary from document chunks..."):
                llm = create_gemini_llm(api_key=get_active_api_key(), temperature=0.2)
                result = summarize_documents(
                    store=store,
                    llm=llm,
                    doc_ids=target_doc_ids,
                    summary_format=selected_format,
                )
            st.session_state.latest_summary = result
        except LLMClientError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not generate summary: {exc}")

    latest: SummaryResult | None = st.session_state.get("latest_summary")
    if latest is not None:
        included_str = ", ".join(latest.included_documents)
        synthesis_note = (
            "Chunked multi-part synthesis" if latest.used_chunked_synthesis else "Single-pass synthesis"
        )
        with st.container(border=True):
            st.markdown(f"**{latest.summary_format}**")
            st.caption(
                f"Included documents: {included_str} · "
                f"Chunks processed: {latest.total_chunks_used} · {synthesis_note}"
            )
            st.markdown(latest.summary)


def render_insights_tab(store: VectorStoreManager) -> None:
    """Render live workspace, document, sentiment, and intent analytics."""
    st.subheader("Workspace Insights & Analytics")
    st.caption(
        "Live metrics calculated directly from your indexed documents and session conversation history."
    )

    docs = store.documents
    history = get_chat_history()
    user_messages = [msg for msg in history if msg.role == "user"]
    analyzed_list = [msg.analysis for msg in user_messages if msg.analysis is not None]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Uploaded Documents", len(docs))
    m2.metric("Indexed Chunks", store.total_chunks)
    m3.metric("Conversation Messages", len(history))
    m4.metric("Analyzed User Queries", len(analyzed_list))

    st.divider()
    st.markdown("#### Document Statistics")
    if not docs:
        st.info("No documents uploaded yet. Upload PDF, TXT, or DOCX files in the sidebar to see document analytics.")
    else:
        total_chars = sum(d.char_count for d in docs)
        total_kb = sum(d.size_bytes for d in docs) / 1024.0
        avg_chunks = store.total_chunks / len(docs)
        st.caption(
            f"Total characters: {total_chars:,} · Total size: {total_kb:.1f} KB · "
            f"Average chunks per document: {avg_chunks:.1f}"
        )

        doc_df = pd.DataFrame(
            [
                {
                    "Filename": d.filename,
                    "Type": d.file_type.upper(),
                    "Segments": d.segment_count,
                    "Chunks": d.chunk_count,
                    "Characters": d.char_count,
                    "Size (KB)": round(d.size_bytes / 1024.0, 2),
                }
                for d in docs
            ]
        )
        st.dataframe(doc_df, use_container_width=True, hide_index=True)

        col_type_chart, col_chunk_chart = st.columns(2)
        with col_type_chart:
            st.caption("Documents by File Type")
            type_counts = Counter(d.file_type.upper() for d in docs)
            st.bar_chart(pd.Series(type_counts, name="Documents"))
        with col_chunk_chart:
            st.caption("Indexed Chunks per Document")
            chunk_series = pd.Series(
                {d.filename: d.chunk_count for d in docs},
                name="Chunks",
            )
            st.bar_chart(chunk_series)

    st.divider()
    st.markdown("#### Conversation, Sentiment & Intent Distribution")
    if not history:
        st.info("No conversation messages yet. Ask questions in the Chat tab to populate sentiment and intent insights.")
    else:
        assistant_count = sum(1 for msg in history if msg.role == "assistant")
        st.caption(
            f"User messages: {len(user_messages)} · Assistant responses: {assistant_count} · "
            f"Analyzed queries: {len(analyzed_list)}"
        )

        if not analyzed_list:
            st.info("No analyzed user queries recorded yet in this session.")
        else:
            sentiment_order = ["Positive", "Neutral", "Negative", "Urgent"]
            intent_order = ["Question", "Summarisation", "Comparison", "Clarification", "Out-of-Scope"]

            sent_counts = Counter(a.sentiment for a in analyzed_list)
            intent_counts = Counter(a.intent for a in analyzed_list)

            col_sent_chart, col_intent_chart = st.columns(2)
            with col_sent_chart:
                st.caption("User Query Sentiment Distribution")
                sent_df = pd.DataFrame(
                    {
                        "Sentiment": sentiment_order,
                        "Count": [sent_counts.get(label, 0) for label in sentiment_order],
                    }
                ).set_index("Sentiment")
                st.bar_chart(sent_df)

            with col_intent_chart:
                st.caption("User Query Intent Distribution")
                intent_df = pd.DataFrame(
                    {
                        "Intent": intent_order,
                        "Count": [intent_counts.get(label, 0) for label in intent_order],
                    }
                ).set_index("Intent")
                st.bar_chart(intent_df)


def main() -> None:
    """Main Streamlit entry point."""
    st.title("IntelliAssist AI")
    st.caption(
        "Smart Document AI Assistant · RAG Chatbot, Semantic Search, Summarisation & Insights"
    )

    store = get_vector_store()
    top_k, min_score = render_sidebar(store)

    tab_chat, tab_search, tab_summary, tab_insights = st.tabs(
        ["Chat", "Semantic Search", "Summarise", "Insights"]
    )

    with tab_chat:
        render_chat_tab(store, top_k=top_k, min_score=min_score)

    with tab_search:
        render_semantic_search_tab(store, top_k=top_k, min_score=min_score)

    with tab_summary:
        render_summarise_tab(store)

    with tab_insights:
        render_insights_tab(store)


if __name__ == "__main__":
    main()
